"""A whole training step on one OpenCL device (v1).

Input: a training IR from autodiff.backward() (forward + backward nodes, outputs
[loss, grad...]), fused by fuse(). One call of step():

    upload ids / targets / weights (and the embedding-gradient index lists)
    -> forward kernels -> backward kernels (gradients land in one flat buffer)
    -> global grad-norm (2 kernels) -> fused clip + AdamW (1 kernel)

Nothing is read back: loss and grad norm go to a ring on the device (losses()).
Inputs go up through pinned staging buffers with device-side copies (see
_step_block: on this driver every copy from a host pointer waits for the queue).

Planning (once, at build):
  views      reshape and transpose cost nothing: a value is "base buffer +
             index function". GEMM operands and elementwise inputs read
             through the index function, so split/merge heads, k^T, and the
             swapaxes of the matmul backward never run as copy kernels.
             Other consumers get a copy kernel ("materialize").
  GEMM       C[bt] = A[bt] @ B[bt] with A/B read through index functions, so
             matmul, matmul_nt (g @ b^T) and matmul_tn (a^T @ g) are the same
             kernel. unbroadcast(matmul_tn(x, g)) (a weight gradient summed
             over the batch) is one GEMM whose reduction runs over batch*rows.
             Two tilings: 64x64 per work-group with 4x4 outputs per work-item,
             or 16x16 with one output each; split-K when there are too few
             work-groups (the d logits @ E GEMM: M=512, N=128, K=5715).
             An elementwise chain that only uses the product runs in the
             epilogue (forward: scale + causal mask, SwiGLU; backward: the
             gradient accumulation adds).
  rows       layer_norm (also writes mean/rstd per row for its backward),
             softmax, their backward, cross_entropy forward and backward
             (one work-group per row of 5715 logits).
  scatter    embedding_grad: the host sorts the token positions (stable,
             as np.add.at adds them) and each output element sums its rows.
  AdamW      params, grads, m, v are each ONE buffer (each param a sub-buffer
             at an aligned offset), so the norm and the update are one launch
             each over all 1.1M weights, whatever the number of params.

Numerics: the forward and backward follow the same rules as device.py
(FP_CONTRACT OFF, correctly rounded / and sqrt; GEMM sums in a different order
than OpenBLAS, so results agree with numpy-grad to float32 rounding, not bits).
The AdamW kernel is numpy-grad's AdamW.step expression for expression with
the same float32 constants: given the same gradient it gives the same bits.
"""

from __future__ import annotations

import math

import numpy as np

from .autodiff import with_consts
from .fuse import ELEMENTWISE
from .opencl import BUILD_OPTIONS, PREAMBLE, _cname, float_literal, op_expr
from .device import pairwise_sum

WG = 256          # work-group size of the row / reduction kernels


def _round_up(n, m):
    return (n + m - 1) // m * m


def _f(v):
    return float_literal(v)


# ------------------------------------------------------------------ index functions
def strides(shape):
    return [math.prod(shape[d + 1:]) for d in range(len(shape))]


def split_linear(var, shape):
    """Per-dim index expressions of linear index `var` into a contiguous shape."""
    st = strides(shape)
    out = []
    for d, (n, s) in enumerate(zip(shape, st)):
        if n == 1:
            out.append("0")
            continue
        e = var if s == 1 else f"({var}) / {s}"
        if d > 0:
            e = f"({e}) % {n}"
        out.append(f"({e})")
    return out


def linear(idx, shape):
    terms = [f"({i}) * {s}" if s != 1 else f"({i})"
             for i, n, s in zip(idx, shape, strides(shape)) if n != 1 and i != "0"]
    return " + ".join(terms) or "0"


class View:
    """How to read a value: buffer `base` + index function idx-exprs -> linear expr."""

    def __init__(self, base, shape, fn=None):
        self.base, self.shape = base, list(shape)
        self.fn = fn or (lambda idx, sh=list(shape): linear(idx, sh))
        self.contiguous = fn is None

    def at(self, idx):
        return self.fn(list(idx))

    def num(self, idx):
        """The linear index as a number (to look at strides)."""
        return eval(self.at([str(i) for i in idx]).replace("/", "//"))

    def transposed(self, axes, out_shape):
        def fn(idx, parent=self, axes=list(axes)):
            pidx = ["0"] * len(axes)
            for j, a in enumerate(axes):
                pidx[a] = idx[j]
            return parent.at(pidx)
        return View(self.base, out_shape, fn)

    def reshaped(self, shape):
        if self.contiguous:
            return View(self.base, shape)

        def fn(idx, parent=self, shape=list(shape)):
            return parent.at(split_linear(linear(idx, shape), parent.shape))
        return View(self.base, shape, fn)


def bcast_idx(out_idx, in_shape):
    """Input index exprs for an input broadcast into the output (aligned right)."""
    off = len(out_idx) - len(in_shape)
    return ["0" if n == 1 else out_idx[off + d] for d, n in enumerate(in_shape)]


# ------------------------------------------------------------------ kernels
def chain_lines(body, inputs, given, out_idx, out_id):
    """Loads + one line per op. inputs: [(ir id, View, dtype, param name)]."""
    lines, local = [], dict(given)
    for k, (i, v, dt, pname) in enumerate(inputs):
        if i in local:
            continue
        ct = "uchar" if dt == "bool" else "float"
        lines.append(f"        const {ct} x{k} = {pname}[{v.at(bcast_idx(out_idx, v.shape))}];"
                     f"  /* {i} */")
        local[i] = f"x{k}"
    for j, m in enumerate(body):
        expr = op_expr(m["op"], [local[i] for i in m["in"]], m.get("attr", {}))
        lines.append(f"        const float v{j} = {expr};  /* {m['id']} {m['op']} */")
        local[m["id"]] = f"v{j}"
    return lines, local[out_id]


def ew_kernel(name, out_shape, body, inputs, out_id):
    n = max(1, math.prod(out_shape))
    params = [f"__global const {'uchar' if dt == 'bool' else 'float'}* {p}"
              for _, _, dt, p in inputs]
    idx = split_linear("gid", out_shape) if out_shape else []
    lines, res = chain_lines(body, inputs, {}, idx, out_id)
    return (f"__kernel void {name}({', '.join(params + ['__global float* out'])})\n{{\n"
            f"    const int gid = get_global_id(0);\n    if (gid >= {n}) return;\n    {{\n"
            + "\n".join(lines) + f"\n        out[gid] = {res};\n    }}\n}}\n")


class Term:
    """One product A(bt, m, r) * B(bt, r, n), r in [0, R), for gemm_kernel.
    a_at / b_at: C expressions of the linear index into the buffers A / B."""

    def __init__(self, A, B, a_at, b_at, R, a_rfast=True, b_nfast=True):
        self.A, self.B, self.a_at, self.b_at, self.R = A, B, a_at, b_at, R
        self.a_rfast, self.b_nfast = a_rfast, b_nfast


def _tile_loop(t, TM, M, N, per, r_begin, r_end, ind="    "):
    """One tiled pass over the reduction of term t, adding into acc."""
    L = [f"{ind}for (int t = {r_begin}; t < {r_end}; t += 16) {{"]
    for q in range(TM * 16 // 256):
        e = f"(lid + {q * 256})" if q else "lid"
        L.append(f"{ind}    {{ const int kk = {e} % 16, mm = {e} / 16;" if t.a_rfast else
                 f"{ind}    {{ const int mm = {e} % {TM}, kk = {e} / {TM};")
        L.append(f"{ind}      const int m = row0 + mm, r = t + kk;")
        L.append(f"{ind}      As[kk][mm] = (m < {M} && r < {r_end}) ? "
                 f"{t.A}[{t.a_at('bt', 'm', 'r')}] : 0.0f; }}")
        L.append(f"{ind}    {{ const int nn = {e} % {TM}, kk = {e} / {TM};" if t.b_nfast else
                 f"{ind}    {{ const int kk = {e} % 16, nn = {e} / 16;")
        L.append(f"{ind}      const int n = col0 + nn, r = t + kk;")
        L.append(f"{ind}      Bs[kk][nn] = (n < {N} && r < {r_end}) ? "
                 f"{t.B}[{t.b_at('bt', 'r', 'n')}] : 0.0f; }}")
    L += [f"{ind}    barrier(CLK_LOCAL_MEM_FENCE);",
          f"{ind}    for (int kk = 0; kk < 16; kk++) {{",
          f"{ind}        float a[{per}], b[{per}];",
          f"{ind}        for (int i = 0; i < {per}; i++) a[i] = As[kk][ly + 16 * i];",
          f"{ind}        for (int j = 0; j < {per}; j++) b[j] = Bs[kk][lx + 16 * j];",
          f"{ind}        for (int i = 0; i < {per}; i++) for (int j = 0; j < {per}; j++)",
          f"{ind}            acc[i][j] = fma(a[i], b[j], acc[i][j]);",
          f"{ind}    }}",
          f"{ind}    barrier(CLK_LOCAL_MEM_FENCE);",
          f"{ind}}}"]
    return L


def _epi_params(epi):
    if epi is None:
        return []
    inputs, given = epi[1], epi[2]
    return [f"__global const {'uchar' if dt == 'bool' else 'float'}* {p}"
            for i, _, dt, p in inputs if i not in given]


def gemm_kernel(name, M, N, nbatch, terms, *, big, groups=False, splits=1, epi=None,
                partial=False):
    """C[bt, m, n] = sum over terms of sum_r A(bt, m, r) * B(bt, r, n).

    big: 64x64 tile, 16x16 work-items with 4x4 outputs each; else 16x16, one each.
    terms: Term list. groups=False: all terms add into ONE accumulator, one
    reduction after the other (the gradient of a value used by several matmuls,
    e.g. dX = gq Wq^T + gk Wk^T + gv Wv^T, is one GEMM). groups=True: the terms
    are independent GEMMs of the same shape in one launch; work-group z picks
    one (grp) and it writes out<grp>.
    splits > 1 (one term): z = bt * splits + s sums chunk s of r and (partial)
    writes out[(s * nbatch + bt) * M * N + ...]; split_reduce_kernel adds them.
    epi: (body, inputs, given {matmul id: C expr}, out id, out shape): an
    elementwise chain run on each result before the store."""
    TM = 64 if big else 16
    per = 4 if big else 1
    bufs = []
    for t in terms:
        for x in (t.A, t.B):
            if x not in bufs:
                bufs.append(x)
    outs = [f"out{g}" for g in range(len(terms))] if groups else ["out"]
    params = ([f"__global const float* {x}" for x in bufs] + _epi_params(epi)
              + [f"__global float* {o}" for o in outs])
    zdiv = nbatch * splits
    desc = " + ".join(f"[{M} x {t.R}] @ [{t.R} x {N}]" for t in terms)
    L = ["__kernel __attribute__((reqd_work_group_size(16, 16, 1)))",
         f"void {name}({', '.join(params)})", "{",
         f"    /* {nbatch} x ({desc}){' as ' + str(len(terms)) + ' groups' if groups else ''}, "
         f"{'64x64/4x4' if big else '16x16'}{f', split-K {splits}' if splits > 1 else ''} */",
         "    const int lx = get_local_id(0), ly = get_local_id(1), lid = ly * 16 + lx;",
         f"    const int col0 = get_group_id(0) * {TM}, row0 = get_group_id(1) * {TM};",
         f"    const int g2 = get_global_id(2), grp = g2 / {zdiv}, rem = g2 % {zdiv};",
         f"    const int bt = rem / {splits}, sp = rem % {splits};",
         f"    __local float As[16][{TM}], Bs[16][{TM}];",
         f"    float acc[{per}][{per}];",
         f"    for (int i = 0; i < {per}; i++) for (int j = 0; j < {per}; j++) acc[i][j] = 0.0f;"]
    if splits > 1:
        assert len(terms) == 1
        chunk = _round_up(-(-terms[0].R // splits), 16)
        L.append(f"    const int r_begin = sp * {chunk}, r_end = min({terms[0].R}, r_begin + {chunk});")
        L += _tile_loop(terms[0], TM, M, N, per, "r_begin", "r_end")
    elif groups:
        for g, t in enumerate(terms):
            L.append(f"    {'if' if g == 0 else 'else if'} (grp == {g}) {{")
            L += _tile_loop(t, TM, M, N, per, "0", str(t.R), ind="        ")
            L.append("    }")
        sel = outs[-1]
        for g in range(len(terms) - 2, -1, -1):
            sel = f"(grp == {g} ? out{g} : {sel})"
        L.append(f"    __global float* out = {sel};")
    else:
        for t in terms:
            L += _tile_loop(t, TM, M, N, per, "0", str(t.R))
    L += [f"    for (int i = 0; i < {per}; i++) for (int j = 0; j < {per}; j++) {{",
          "        const int row = row0 + ly + 16 * i, col = col0 + lx + 16 * j;",
          f"        if (row >= {M} || col >= {N}) continue;"]
    if partial:
        L.append(f"        out[(sp * {nbatch} + bt) * {M * N} + row * {N} + col] = acc[i][j];")
    else:
        L.append(f"        const int gid = bt * {M * N} + row * {N} + col;")
        L.append("        const float c = acc[i][j];")
        if epi is not None:
            body, inputs, given, out_id, out_shape = epi
            lines, res = chain_lines(body, inputs, given, split_linear("gid", out_shape), out_id)
            L += lines
            L.append(f"        out[gid] = {res};")
        else:
            L.append("        out[gid] = c;")
    L += ["    }", "}"]
    return "\n".join(L) + "\n"


def split_reduce_kernel(name, total, splits, epi=None):
    """out[gid] = sum of the split-K parts, in order, then the epilogue."""
    params = ["__global const float* part"] + _epi_params(epi)
    L = [f"__kernel void {name}({', '.join(params + ['__global float* out'])})", "{",
         "    const int gid = get_global_id(0);", f"    if (gid >= {total}) return;",
         "    float c = part[gid];",
         f"    for (int s = 1; s < {splits}; s++) c += part[s * {total} + gid];", "    {"]
    if epi is not None:
        body, inputs, given, out_id, out_shape = epi
        lines, res = chain_lines(body, inputs, given, split_linear("gid", out_shape), out_id)
        L += lines + [f"        out[gid] = {res};"]
    else:
        L.append("        out[gid] = c;")
    return "\n".join(L + ["    }", "}"]) + "\n"


def reduce_kernel(name, in_view, out_shape, red_dims, scale=None):
    """out[o] = sum over the reduced dims of in (sequential, in index order).
    in_view: View of the input; out has the input's shape with red_dims dropped,
    or (unbroadcast) set to 1 / removed in front. Used for sum/mean and
    unbroadcast that are not part of a GEMM."""
    ish = in_view.shape
    keep = [d for d in range(len(ish)) if d not in red_dims]
    kept_shape = [ish[d] for d in keep]
    red_shape = [ish[d] for d in red_dims]
    nred = max(1, math.prod(red_shape))
    nout = max(1, math.prod(out_shape))
    kidx = split_linear("gid", kept_shape) if kept_shape else []
    ridx = split_linear("j", red_shape) if red_shape else []
    idx = ["0"] * len(ish)
    for d, e in zip(keep, kidx):
        idx[d] = e
    for d, e in zip(red_dims, ridx):
        idx[d] = e
    tail = f" / {_f(scale)}" if scale is not None else ""
    return (f"__kernel void {name}(__global const float* in0, __global float* out)\n{{\n"
            f"    const int gid = get_global_id(0);\n    if (gid >= {nout}) return;\n"
            f"    float s = 0.0f;\n    for (int j = 0; j < {nred}; j++) s += in0[{in_view.at(idx)}];\n"
            f"    out[gid] = s{tail};\n}}\n")


def layer_norm_fwd_kernel(name, rows, n, eps, beta=False):
    """device.layer_norm_kernel, plus mean and rstd per row into `stats`.
    beta: y = xhat * gamma + beta (numpy-grad: y = y + beta.data after)."""
    bp = " __global const float* beta," if beta else ""
    badd = " + beta[j]" if beta else ""
    return (f"__kernel void {name}(__global const float* in0, __global const float* gamma,"
            f"{bp} __global float* stats, __global float* out)\n{{\n"
            "    const int r = get_global_id(0);\n"
            f"    if (r >= {rows}) return;\n"
            f"    __global const float* x = in0 + r * {n};\n"
            f"    __global float* y = out + r * {n};\n"
            + "\n".join(pairwise_sum(n, lambda j: f"x[{j}]", "sum_x")) + "\n"
            f"    const float mu = sum_x / {n}.0f;\n"
            + "\n".join(pairwise_sum(n, lambda j: f"(x[{j}] - mu) * (x[{j}] - mu)", "sum_c2"))
            + "\n"
            f"    const float rstd = 1.0f / sqrt(sum_c2 / {n}.0f + {_f(eps)});\n"
            "    stats[2 * r] = mu; stats[2 * r + 1] = rstd;\n"
            f"    for (int j = 0; j < {n}; j++) y[j] = ((x[j] - mu) * rstd) * gamma[j]{badd};\n"
            "}\n")


def layer_norm_grad_kernel(name, rows, n):
    """dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat)), dxhat = g * gamma."""
    return (f"__kernel void {name}(__global const float* g, __global const float* in0,"
            " __global const float* gamma, __global const float* stats, __global float* out)\n{\n"
            "    const int r = get_global_id(0);\n"
            f"    if (r >= {rows}) return;\n"
            f"    __global const float* x = in0 + r * {n};\n"
            f"    __global const float* gr = g + r * {n};\n"
            f"    __global float* y = out + r * {n};\n"
            "    const float mu = stats[2 * r], rstd = stats[2 * r + 1];\n"
            + "\n".join(pairwise_sum(n, lambda j: f"(gr[{j}] * gamma[{j}])", "s1")) + "\n"
            + "\n".join(pairwise_sum(n, lambda j: f"(gr[{j}] * gamma[{j}]) * ((x[{j}] - mu) * rstd)",
                                     "s2")) + "\n"
            f"    const float m1 = s1 / {n}.0f, m2 = s2 / {n}.0f;\n"
            f"    for (int j = 0; j < {n}; j++)\n"
            "        y[j] = rstd * ((gr[j] * gamma[j] - m1) - ((x[j] - mu) * rstd) * m2);\n"
            "}\n")


def layer_norm_dgamma_kernel(name, rows, n):
    """dgamma[j] = sum over rows of g * xhat. One work-group per 16 columns:
    16 x 16 work-items, each sums every 16th row, then the 16 partials."""
    return (f"__kernel __attribute__((reqd_work_group_size(16, 16, 1)))\n"
            f"void {name}(__global const float* g, __global const float* in0,"
            " __global const float* stats, __global float* out)\n{\n"
            "    const int c = get_global_id(0), lr = get_local_id(1), lc = get_local_id(0);\n"
            "    __local float part[16][17];\n"
            "    float s = 0.0f;\n"
            f"    if (c < {n})\n"
            f"        for (int r = lr; r < {rows}; r += 16)\n"
            f"            s += g[r * {n} + c] * ((in0[r * {n} + c] - stats[2 * r]) * stats[2 * r + 1]);\n"
            "    part[lr][lc] = s;\n"
            "    barrier(CLK_LOCAL_MEM_FENCE);\n"
            f"    if (lr == 0 && c < {n}) {{\n"
            "        float t = 0.0f;\n"
            "        for (int k = 0; k < 16; k++) t += part[k][lc];\n"
            "        out[c] = t;\n"
            "    }\n"
            "}\n")


def softmax_fwd_kernel(name, rows, n):
    from .device import softmax_kernel
    return softmax_kernel(rows, n, name)


def softmax_grad_kernel(name, rows, n):
    """dx = s * (g - sum(g * s)), last axis, one work-item per row."""
    return (f"__kernel void {name}(__global const float* g, __global const float* sm,"
            " __global float* out)\n{\n"
            "    const int r = get_global_id(0);\n"
            f"    if (r >= {rows}) return;\n"
            f"    __global const float* gr = g + r * {n};\n"
            f"    __global const float* s = sm + r * {n};\n"
            f"    __global float* y = out + r * {n};\n"
            + "\n".join(pairwise_sum(n, lambda j: f"gr[{j}] * s[{j}]", "st")) + "\n"
            f"    for (int j = 0; j < {n}; j++) y[j] = s[j] * (gr[j] - st);\n"
            "}\n")


_ROW_REDUCE = """\
    __local float red[%(WG)d];
    float m = -INFINITY;
    for (int j = lid; j < %(V)d; j += %(WG)d) m = fmax(m, x[j]);
    red[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = %(WG)d / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] = fmax(red[lid], red[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    m = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float se = 0.0f;
    for (int j = lid; j < %(V)d; j += %(WG)d) se += exp(x[j] - m);
    red[lid] = se;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = %(WG)d / 2; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float lse = log(red[0]);
"""


def cross_entropy_kernel(name, rows, V, reduction):
    """One work-group per row: max, log-sum-exp, loss = -(x[t] - m - lse)."""
    return (f"__kernel __attribute__((reqd_work_group_size({WG}, 1, 1)))\n"
            f"void {name}(__global const float* logits, __global const int* tg,"
            " __global float* out)\n{\n"
            f"    const int r = get_group_id(0), lid = get_local_id(0);\n"
            f"    __global const float* x = logits + (long)r * {V};\n"
            + _ROW_REDUCE % {"WG": WG, "V": V} +
            "    if (lid == 0) out[r] = -((x[tg[r]] - m) - lse);\n"
            "}\n")


def cross_entropy_grad_kernel(name, rows, V, reduction):
    """d logits = (softmax - onehot) * gout[r]  (reduction none)  or / rows * gout."""
    # numpy-grad: g * gout (none), g / N * gout (mean)
    return (f"__kernel __attribute__((reqd_work_group_size({WG}, 1, 1)))\n"
            f"void {name}(__global const float* logits, __global const int* tg,"
            " __global const float* gout, __global float* out)\n{\n"
            f"    const int r = get_group_id(0), lid = get_local_id(0);\n"
            f"    __global const float* x = logits + (long)r * {V};\n"
            f"    __global float* y = out + (long)r * {V};\n"
            + _ROW_REDUCE % {"WG": WG, "V": V} +
            "    const int t = tg[r];\n"
            f"    for (int j = lid; j < {V}; j += {WG}) {{\n"
            "        float p = exp((x[j] - m) - lse);\n"
            "        if (j == t) p -= 1.0f;\n"
            f"        y[j] = {'p * gout[r]' if reduction == 'none' else f'(p / {rows}.0f) * gout[0]'};\n"
            "    }\n"
            "}\n")


def embedding_kernel(name, n_rows, d):
    return (f"__kernel void {name}(__global const float* table, __global const int* idx,"
            " __global float* out)\n{\n"
            "    const int gid = get_global_id(0);\n"
            f"    if (gid >= {n_rows * d}) return;\n"
            f"    out[gid] = table[idx[gid / {d}] * {d} + gid % {d}];\n"
            "}\n")


def embedding_grad_kernel(name, rows, d):
    """out[u, c] = sum of g[pos[k], c] for k in [start[u], start[u+1]) (order of np.add.at)."""
    return (f"__kernel void {name}(__global const float* g, __global const int* pos,"
            " __global const int* start, __global float* out)\n{\n"
            "    const int gid = get_global_id(0);\n"
            f"    if (gid >= {rows * d}) return;\n"
            f"    const int u = gid / {d}, c = gid % {d};\n"
            "    float s = 0.0f;\n"
            f"    for (int k = start[u]; k < start[u + 1]; k++) s += g[pos[k] * {d} + c];\n"
            "    out[gid] = s;\n"
            "}\n")


OPTIM_SRC = """
/* global grad norm: part[wg] = sum of g^2 over a grid-stride slice */
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void sumsq_part(__global const float* g, __global float* part, int n) {
    const int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = get_global_id(0); i < n; i += get_global_size(0)) s += g[i] * g[i];
    __local float red[256];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) red[lid] += red[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) part[get_group_id(0)] = red[0];
}

/* scale[0]: what clip_grad_norm_ multiplies by (1 if not clipped); scale[1]: the norm */
__kernel void clip_scale(__global const float* part, __global float* scale, int nparts,
                         float max_norm) {
    if (get_global_id(0) != 0) return;
    float s = 0.0f;
    for (int k = 0; k < nparts; k++) s += part[k];
    const float total = sqrt(s);
    scale[0] = total > max_norm ? (float)((double)max_norm / ((double)total + 1e-8)) : 1.0f;
    scale[1] = total;
}

/* numpy-grad nn.AdamW.step, expression for expression (float32 constants made
   on the host the way NumPy rounds Python floats):
     data -= (lr * wd) * data
     m = b1 * m + (1 - b1) * g ;  v = b2 * v + (1 - b2) * g ** 2
     data -= lr * (m / bc1) / (sqrt(v / bc2) + eps)
   g is first multiplied by the clip scale (clip_grad_norm_: g *= scale). */
__kernel void adamw(__global float* p, __global const float* g, __global float* m,
                    __global float* v, __global const float* scale, int n,
                    float lr, float lr_wd, float b1, float one_b1, float b2, float one_b2,
                    float eps, float bc1, float bc2, int clip) {
    const int i = get_global_id(0);
    if (i >= n) return;
    float gi = g[i];
    if (clip && scale[0] != 1.0f) gi = gi * scale[0];
    float w = p[i];
    w = w - lr_wd * w;
    const float mi = b1 * m[i] + one_b1 * gi;
    const float vi = b2 * v[i] + one_b2 * (gi * gi);
    m[i] = mi;
    v[i] = vi;
    p[i] = w - lr * (mi / bc1) / (sqrt(vi / bc2) + eps);
}
"""


def adamw_constants(lr, b1, b2, eps, wd, t):
    """The float32 numbers numpy-grad's AdamW.step effectively uses (NumPy turns
    each Python float into float32 when it meets a float32 array)."""
    f = np.float32
    return dict(lr=f(lr), lr_wd=f(lr * wd), b1=f(b1), one_b1=f(1 - b1), b2=f(b2),
                one_b2=f(1 - b2), eps=f(eps), bc1=f(1 - b1 ** t), bc2=f(1 - b2 ** t))


def additive_inputs(body, out_id):
    """Ids that reach the chain's result only through additions (coefficient +1):
    used exactly once in the body, by an add that is itself additive."""
    users = {}
    for m in body:
        for i in m["in"]:
            users.setdefault(i, []).append(m)
    add_path = {out_id} if any(m["id"] == out_id and m["op"] == "add" for m in body) else set()
    for m in reversed(body):
        if m["id"] in add_path:
            continue
        u = users.get(m["id"], [])
        if m["op"] == "add" and len(u) == 1 and u[0]["id"] in add_path:
            add_path.add(m["id"])
    out = set()
    for i, u in users.items():
        if len(u) == 1 and u[0]["op"] == "add" and u[0]["id"] in add_path:
            out.add(i)
    return out


# ------------------------------------------------------------------ the planner
MM_OPS = ("matmul", "matmul_nt", "matmul_tn")


class TrainStep:
    """A fused training IR planned on one device. See the module docstring.

    ir: fuse(backward(trace ir)); inputs [ids (B,T) int, targets (B,T) int,
    weights (B,T) float] (any inputs work; int inputs feeding embedding_grad
    get their sorted index lists uploaded each step).
    param_order: param ids in the order the optimizer walks them (the flat
    buffer layout; numpy-grad's clip sums the norms in this order).
    share: another TrainStep of the same model (e.g. another sequence length):
    this one then uses its params, grads, AdamW m/v, step count and loss ring,
    so steps of either graph train the same weights, as one optimizer.
    track: scalar ids copied to a ring each step like the loss (tracked())."""

    def __init__(self, backend, ir, values, param_order=None, *, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0, max_norm=None, profile=False, share=None,
                 track=()):
        self.cl = cl = backend.cl
        self.ctx = backend.ctx
        self.queue = (cl.CommandQueue(self.ctx, properties=cl.command_queue_properties
                                      .PROFILING_ENABLE) if profile else backend.queue)
        self.ir = ir
        self.values = with_consts(ir, values)
        self.lr, (self.b1, self.b2), self.eps, self.wd = lr, betas, eps, weight_decay
        self.max_norm = max_norm
        self.share = share
        if share is not None and share.queue is not self.queue:
            raise ValueError("share: both TrainSteps must use the same queue")
        self.state: dict = share.state if share is not None else {"t": 0, "read_t": 0}
        self.track = list(track)
        self.grads = ir["grads"]
        self.param_order = list(param_order or [p["id"] for p in ir["params"]])
        self.shapes = {d["id"]: list(d["shape"]) for k in ("inputs", "params", "consts")
                       for d in ir[k]}
        self.dtypes = {d["id"]: d["dtype"] for k in ("inputs", "params", "consts")
                       for d in ir[k]}
        for n in ir["nodes"]:
            self.shapes[n["id"]] = list(n["shape"])
            self.dtypes[n["id"]] = self.dtypes.get(n["in"][0], "float32") \
                if n["op"] not in ("embedding",) else self.dtypes[n["in"][0]]
        self.sources, self.steps, self.fusion = [], [], []
        self.bufs = {}          # name -> cl.Buffer
        self.views = {}         # IR id -> View
        self.lazy = {}          # IR id -> reshape / transpose node, viewed when first read
        self.ln_stats = {}      # (x id, eps) -> stats buffer name
        self.host_index = []    # (input id, rows, pos, start): CSR uploaded each step
        self.checks = []        # (input id, rows): index range checked on the host
        self._flat()
        self._plan()
        self._build()

    @property
    def t(self):
        return self.state["t"]

    @t.setter
    def t(self, v):
        self.state["t"] = v

    # ------------------------------------------------------------ memory
    def _flat(self):
        """One buffer each for params, grads, m, v; each param a sub-buffer."""
        cl = self.cl
        align = max(64, self.ctx.devices[0].mem_base_addr_align // 32)     # floats
        self.offsets, off = {}, 0
        for p in self.param_order:
            self.offsets[p] = off
            off += _round_up(max(1, math.prod(self.shapes[p])), align)
        self.n_flat = off
        sh = self.share
        if sh is not None:
            if (sh.param_order != self.param_order or sh.offsets != self.offsets
                    or any(sh.shapes[p] != self.shapes[p] for p in self.param_order)):
                raise ValueError("share: a different model (params, order or shapes)")
            self.P, self.G, self.M, self.V = sh.P, sh.G, sh.M, sh.V
            self.part, self.scale, self.nparts = sh.part, sh.scale, sh.nparts
            self._subbuffers()
            return
        flat = np.zeros(off, np.float32)
        for p in self.param_order:
            a = np.asarray(self.values[p], np.float32).ravel()
            flat[self.offsets[p]:self.offsets[p] + a.size] = a
        mf = cl.mem_flags
        self.P = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=flat)
        zeros = np.zeros(off, np.float32)
        self.G = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros)
        self.M = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros)
        self.V = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zeros)
        self.nparts = 64
        self.part = cl.Buffer(self.ctx, mf.READ_WRITE, self.nparts * 4)
        self.scale = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                               hostbuf=np.ones(2, np.float32))
        self._subbuffers()

    def _subbuffers(self):
        for p in self.param_order:
            nb = max(1, math.prod(self.shapes[p])) * 4
            self.bufs[p] = self.P.get_sub_region(self.offsets[p] * 4, nb)
            self.views[p] = View(p, self.shapes[p])
        self.grad_slot = {}
        for p in self.param_order:
            gid = self.grads[p]
            nb = max(1, math.prod(self.shapes[p])) * 4
            self.grad_slot[gid] = ("G:" + p, self.G.get_sub_region(self.offsets[p] * 4, nb))

    def _alloc(self, i, n=None, nbytes=4):
        """Output buffer for IR id i (a gradient lands in its flat slot)."""
        if i in self.grad_slot and n is None:
            name, b = self.grad_slot[i]
            self.bufs[name] = b
            self.views[i] = View(name, self.shapes[i])
            return name
        n = n if n is not None else max(1, math.prod(self.shapes[i]))
        name = i if i not in self.bufs else f"{i}#{len(self.bufs)}"
        self.bufs[name] = self.cl.Buffer(self.ctx, self.cl.mem_flags.READ_WRITE, n * nbytes)
        if i in self.shapes and name == i:
            self.views[i] = View(name, self.shapes[i])
        return name

    def _const_buf(self, i):
        if i not in self.bufs:
            arr = np.ascontiguousarray(self.values[i])
            if arr.dtype == bool:
                arr = arr.astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.integer):
                arr = arr.astype(np.int32)
            else:
                arr = arr.astype(np.float32)
            mf = self.cl.mem_flags
            self.bufs[i] = self.cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                                          hostbuf=arr if arr.size else np.zeros(1, arr.dtype))
            self.views[i] = View(i, self.shapes[i])
        return self.views[i]

    def view(self, i):
        if i not in self.views:
            node = self.lazy.get(i)
            if node is None:
                self._const_buf(i)
            elif node["op"] == "reshape":
                self.views[i] = self.view(node["in"][0]).reshaped(self.shapes[i])
            else:
                src = node["in"][0]
                nd = len(self.shapes[src])
                axes = node.get("attr", {}).get("axes") or list(range(nd))[::-1]
                self.views[i] = self.view(src).transposed([a % nd for a in axes], self.shapes[i])
        return self.views[i]

    def contiguous(self, i):
        """Buffer name holding i contiguously (a copy kernel if i is a view)."""
        v = self.view(i)
        if v.contiguous:
            return v.base
        key = "mat:" + i
        if key not in self.views:
            nm = self._name(i, "copy")
            body = [{"id": i, "op": "copy", "in": ["src"], "shape": self.shapes[i]}]
            src = ew_kernel(nm, self.shapes[i], body, [("src", v, "float32", "in0")], i)
            out = self._alloc(key, n=max(1, math.prod(self.shapes[i])))
            self._step(nm, src, (_round_up(max(1, math.prod(self.shapes[i])), 64),), (64,),
                       [v.base, out], [i], kind="copy")
            self.views[key] = View(out, self.shapes[i])
        return self.views[key].base

    # ------------------------------------------------------------ steps
    def _name(self, i, what):
        return f"k{len(self.sources)}_{what}_{_cname(i)}"

    def _step(self, name, src, gsize, lsize, args, covers, kind="kernel"):
        self.sources.append((name, src))
        self.steps.append([name, gsize, lsize, args])
        self.fusion.append({"kind": kind, "name": name, "covers": list(covers)})

    def _inputs(self, ids, skip=()):
        out = []
        for k, i in enumerate(ids):
            if i in skip:
                out.append((i, None, "float32", None))
                continue
            out.append((i, self.view(i), self.dtypes.get(i, "float32"), f"in{k}"))
        return out

    # ------------------------------------------------------------ planning
    def _plan(self):
        ir = self.ir
        uses = {}
        for n in ir["nodes"]:
            for i in n["in"]:
                uses[i] = uses.get(i, 0) + 1
        for o in ir["outputs"]:
            uses[o] = uses.get(o, 0) + 1
        by_id = {n["id"]: n for n in ir["nodes"]}
        self.by_id = by_id
        self.step_items = []     # (buffer name, shape, dtype): filled from the host each step
        for d in ir["inputs"]:
            dt = np.int32 if d["dtype"].startswith(("int", "uint")) else np.float32
            if d["dtype"] == "bool":
                raise NotImplementedError("bool inputs on the device trainer")
            self.step_items.append((d["id"], list(d["shape"]), dt))
            self.views[d["id"]] = View(d["id"], d["shape"])
        nodes = ir["nodes"]
        pos = {n["id"]: k for k, n in enumerate(nodes)}

        def mm_like(i, n):
            m = by_id.get(i)
            return (m is not None and m["op"] in MM_OPS and uses[i] == 1
                    and self.shapes[i] == list(n["shape"]) and n["in"].count(i) == 1)

        # 1. epilogues: elementwise consumer -> the matmul(s) it absorbs. Several
        #    only if each reaches the output through adds alone: then they share
        #    one accumulator and the chain sees the others as 0.
        epi_mms, owner = {}, {}
        for n in nodes:
            if n["op"] != "fused" and n["op"] not in ELEMENTWISE:
                continue
            cands = [i for i in n["in"] if i not in owner and mm_like(i, n)]
            if not cands:
                continue
            body = n["attr"]["body"] if n["op"] == "fused" else [n]
            lin = [c for c in cands if c in additive_inputs(body, n["id"])]
            chosen = lin if len(lin) >= 2 else cands[:1]
            epi_mms[n["id"]] = chosen
            for c in chosen:
                owner[c] = n["id"]
        # 2. unbroadcast(matmul_tn) -> one GEMM reducing over the batch too
        reduce_mm = {}
        for n in nodes:
            if n["op"] == "unbroadcast":
                m = by_id.get(n["in"][0])
                if (m is not None and m["op"] in ("matmul_tn", "matmul") and uses[m["id"]] == 1
                        and len(n["shape"]) == 2 and m["id"] not in owner
                        and self.shapes[m["id"]][-2:] == n["shape"]):
                    reduce_mm[m["id"]] = n
        reduce_at = {n["id"]: mm for mm, n in reduce_mm.items()}
        # 3. independent GEMMs of one shape (no epilogue) -> one launch
        consumers = {}
        for n in nodes:
            for i in n["in"]:
                consumers.setdefault(i, []).append(n["id"])
        memo = {}

        def first_use(v):
            if v not in memo:
                if v in ir["outputs"]:
                    memo[v] = len(nodes)
                else:
                    ps = [first_use(c) if by_id[c]["op"] in ("reshape", "transpose")
                          else pos[c] for c in consumers.get(v, [])]
                    memo[v] = min(ps, default=len(nodes))
            return memo[v]
        groups, open_ = {}, {}
        for n in nodes:
            nid = n["id"]
            if nid in reduce_at:
                mm, red = by_id[reduce_at[nid]], n
            elif n["op"] in MM_OPS and nid not in owner and nid not in reduce_mm:
                mm, red = n, None
            else:
                continue
            sig = self._gemm_sig(mm, red)
            if sig[-1] != 1:                       # split-K GEMMs stay alone
                continue
            g = open_.get(sig)
            if g is not None and len(g) < 4 and all(first_use(v) > pos[nid] for v, _, _ in g):
                g.append((nid, mm, red))
            else:
                g = open_[sig] = [(nid, mm, red)]
                groups[id(g)] = g
        self.groups = [g for g in groups.values() if len(g) >= 2]
        emit_at = {g[-1][0]: g for g in self.groups}
        grouped = {v for g in self.groups for v, _, _ in g}

        for node in nodes:
            nid = node["id"]
            if nid in owner or nid in reduce_mm:
                continue                           # runs inside its consumer / reduction
            if nid in emit_at:
                self._gemm_group(emit_at[nid])
            elif nid in grouped:
                continue                           # runs with its group, later
            elif nid in epi_mms:
                self._gemm([by_id[m] for m in epi_mms[nid]], consumer=node)
            elif nid in reduce_at:
                self._gemm([by_id[reduce_at[nid]]], reduce_to=node)
            else:
                self._node(node)
        self._step_block()
        # gradients that ended up somewhere else than their slot: copy them in
        for p in self.param_order:
            gid = self.grads[p]
            name, _ = self.grad_slot[gid]
            v = self.view(gid)
            if v.base != name:
                self.bufs[name] = self.grad_slot[gid][1]
                nm = self._name(gid, "to_slot")
                body = [{"id": gid, "op": "copy", "in": ["src"], "shape": self.shapes[gid]}]
                src = ew_kernel(nm, self.shapes[gid], body, [("src", v, "float32", "in0")], gid)
                n = max(1, math.prod(self.shapes[gid]))
                self._step(nm, src, (_round_up(n, 64),), (64,), [v.base, name], [gid],
                           kind="copy")
        self.loss_id = ir["outputs"][0]
        for i in self.track:
            if self.shapes[i] not in ([], [1]) or not self.view(i).contiguous:
                raise ValueError(f"track: {i} is not a planned scalar")

    def _node(self, node):
        op, ins, nid = node["op"], node["in"], node["id"]
        shape = self.shapes[nid]
        n = max(1, math.prod(shape))
        if op in ("reshape", "transpose"):      # a view: made when first read (lazy, so
            self.lazy[nid] = node                # its producer may be planned later)
            self.fusion.append({"kind": "view", "name": None, "covers": [nid]})
            return
        if op == "fused" or op in ELEMENTWISE:
            body = node["attr"]["body"] if op == "fused" else [node]
            inputs = self._inputs(ins)
            nm = self._name(nid, "ew")
            src = ew_kernel(nm, shape, body, inputs, nid)
            out = self._alloc(nid)
            self._step(nm, src, (_round_up(n, 64),), (64,), [v.base for _, v, _, _ in inputs] + [out],
                       [m["id"] for m in body])
            return
        if op in MM_OPS:
            return self._gemm([node])
        if op == "embedding":
            table, idx = ins
            d = self.shapes[table][1]
            nm = self._name(nid, "embedding")
            out = self._alloc(nid)
            self._step(nm, embedding_kernel(nm, n // d, d), (_round_up(n, 64),), (64,),
                       [self.contiguous(table), self.contiguous(idx), out], [nid])
            if idx in self.shapes and any(d_["id"] == idx for d_ in self.ir["inputs"]):
                self.checks.append((idx, self.shapes[table][0]))
            return
        if op == "layer_norm":
            x, gamma = ins[0], ins[1]
            beta = [self.contiguous(ins[2])] if len(ins) == 3 else []
            rows, d = n // shape[-1], shape[-1]
            eps = node.get("attr", {}).get("eps", 1e-5)
            stats = self._alloc("stats:" + nid, n=2 * rows)
            self.ln_stats[(x, eps)] = stats
            nm = self._name(nid, "layer_norm")
            out = self._alloc(nid)
            self._step(nm, layer_norm_fwd_kernel(nm, rows, d, eps, beta=bool(beta)),
                       (_round_up(rows, 64),), (64,),
                       [self.contiguous(x), self.contiguous(gamma)] + beta + [stats, out], [nid])
            return
        if op == "layer_norm_grad":
            g, x, gamma = ins
            rows, d = n // shape[-1], shape[-1]
            stats = self._stats(x, node["attr"]["eps"])
            nm = self._name(nid, "ln_grad")
            out = self._alloc(nid)
            self._step(nm, layer_norm_grad_kernel(nm, rows, d), (_round_up(rows, 64),), (64,),
                       [self.contiguous(g), self.contiguous(x), self.contiguous(gamma), stats, out],
                       [nid])
            return
        if op == "layer_norm_dgamma":
            g, x = ins
            d = shape[-1]
            rows = math.prod(self.shapes[x]) // d
            stats = self._stats(x, node["attr"]["eps"])
            nm = self._name(nid, "ln_dgamma")
            out = self._alloc(nid)
            self._step(nm, layer_norm_dgamma_kernel(nm, rows, d), (_round_up(d, 16), 16), (16, 16),
                       [self.contiguous(g), self.contiguous(x), stats, out], [nid])
            return
        if op == "softmax":
            rows = n // shape[-1]
            nm = self._name(nid, "softmax")
            out = self._alloc(nid)
            self._step(nm, softmax_fwd_kernel(nm, rows, shape[-1]), (_round_up(rows, 64),), (64,),
                       [self.contiguous(ins[0]), out], [nid])
            return
        if op == "softmax_grad":
            rows = n // shape[-1]
            nm = self._name(nid, "softmax_grad")
            out = self._alloc(nid)
            self._step(nm, softmax_grad_kernel(nm, rows, shape[-1]), (_round_up(rows, 64),),
                       (64,), [self.contiguous(ins[0]), self.contiguous(ins[1]), out], [nid])
            return
        if op == "cross_entropy":
            V = self.shapes[ins[0]][-1]
            rows = math.prod(self.shapes[ins[0]]) // V
            red = node.get("attr", {}).get("reduction", "mean")
            nm = self._name(nid, "cross_entropy")
            if any(d_["id"] == ins[1] for d_ in self.ir["inputs"]):
                self.checks.append((ins[1], V))
            out = self._alloc(nid)
            rowbuf = out if red == "none" else self._alloc("rows:" + nid, n=rows)
            self._step(nm, cross_entropy_kernel(nm, rows, V, red), (rows * WG,), (WG,),
                       [self.contiguous(ins[0]), self.contiguous(ins[1]), rowbuf], [nid])
            if red != "none":           # reduction="mean": row_loss.mean()
                nm2 = self._name(nid, "ce_mean")
                self._step(nm2, reduce_kernel(nm2, View(rowbuf, [rows]), [], [0], rows),
                           (64,), (64,), [rowbuf, out], [nid])
            return
        if op == "cross_entropy_grad":
            lg, tg, gout = ins
            V = self.shapes[lg][-1]
            rows = math.prod(self.shapes[lg]) // V
            red = node.get("attr", {}).get("reduction", "mean")
            nm = self._name(nid, "ce_grad")
            out = self._alloc(nid)
            self._step(nm, cross_entropy_grad_kernel(nm, rows, V, red), (rows * WG,), (WG,),
                       [self.contiguous(lg), self.contiguous(tg), self.contiguous(gout), out], [nid])
            return
        if op == "embedding_grad":
            g, idx = ins
            rows = node["attr"]["rows"]
            d = math.prod(shape[1:])
            pos, start = self._csr(idx, rows)
            nm = self._name(nid, "embedding_grad")
            out = self._alloc(nid)
            self._step(nm, embedding_grad_kernel(nm, rows, d), (_round_up(n, 64),), (64,),
                       [self.contiguous(g), pos, start, out], [nid])
            return
        if op in ("sum", "mean", "unbroadcast"):
            return self._reduce(node)
        if op == "broadcast":
            a = node["attr"]
            src = self.view(ins[0])
            ish = list(self.shapes[ins[0]])
            if a.get("axis") is not None and not a.get("keepdims"):
                axes = (a["axis"],) if isinstance(a["axis"], int) else a["axis"]
                full = list(shape)
                for ax in sorted(x % len(shape) for x in axes):
                    full[ax] = 1
                src = src.reshaped(full) if src.contiguous else src
                ish = full
            body = [{"id": nid, "op": "div" if a.get("n") else "copy",
                     "in": ["src", "nconst"] if a.get("n") else ["src"], "shape": shape}]
            inputs = [("src", View(src.base, ish, src.fn if not src.contiguous else None),
                       "float32", "in0")]
            if a.get("n"):
                self.values["n:" + nid] = np.array(a["n"], np.float32)
                self.shapes["n:" + nid] = []
                inputs.append(("nconst", self._const_buf("n:" + nid), "float32", "in1"))
            nm = self._name(nid, "broadcast")
            out = self._alloc(nid)
            self._step(nm, ew_kernel(nm, shape, body, inputs, nid), (_round_up(n, 64),), (64,),
                       [v.base for _, v, _, _ in inputs] + [out], [nid])
            return
        raise NotImplementedError(f"device trainer: no kernel for {op!r} ({nid})")

    RING = 3            # staging buffers in flight
    LOG = 4096          # losses / norms kept on the device between losses() calls

    def _step_block(self):
        """Everything the host sends each step lives in ONE device buffer (each
        input a sub-buffer), filled by ONE device-side copy from a pinned,
        persistently mapped staging buffer (a ring of RING). On this driver
        (AMD APP 3652, Windows) any copy from a host pointer -- even a
        non-blocking one, even from pinned memory -- waits until the queue is
        idle, which serialised the host and the GPU: 6.7 -> ~4.6 ms per step."""
        cl, mf = self.cl, self.cl.mem_flags
        align = max(256, self.ctx.devices[0].mem_base_addr_align // 8)
        self.step_off, off = {}, 0
        for name, shape, dt in self.step_items:
            self.step_off[name] = off
            off += _round_up(max(1, math.prod(shape)) * 4, align)
        self.step_bytes = max(off, align)
        self.block = cl.Buffer(self.ctx, mf.READ_ONLY, self.step_bytes)
        for name, shape, dt in self.step_items:
            self.bufs[name] = self.block.get_sub_region(self.step_off[name],
                                                        max(1, math.prod(shape)) * 4)
        self.staging, self.stage_views, self.stage_ev = [], [], [None] * self.RING
        for _ in range(self.RING):
            b = cl.Buffer(self.ctx, mf.READ_ONLY | mf.ALLOC_HOST_PTR, self.step_bytes)
            m, _ = cl.enqueue_map_buffer(self.queue, b, cl.map_flags.WRITE, 0,
                                         (self.step_bytes,), np.uint8)
            views = {}
            for name, shape, dt in self.step_items:
                o = self.step_off[name]
                views[name] = m[o:o + max(1, math.prod(shape)) * 4].view(dt).reshape(
                    shape if shape else [1])
            self.staging.append((b, m))
            self.stage_views.append(views)
        self.n_step = 0
        if self.share is not None:
            self.loss_dev, self.norm_dev = self.share.loss_dev, self.share.norm_dev
            self.track_dev = self.share.track_dev
            if len(self.track) != len(self.share.track):
                raise ValueError("share: track the same number of values")
        else:
            self.loss_dev = cl.Buffer(self.ctx, mf.READ_WRITE, self.LOG * 4)
            self.norm_dev = cl.Buffer(self.ctx, mf.READ_WRITE, self.LOG * 4)
            self.track_dev = (cl.Buffer(self.ctx, mf.READ_WRITE, len(self.track) * self.LOG * 4)
                              if self.track else None)

    def _stats(self, x, eps):
        if (x, eps) in self.ln_stats:
            return self.ln_stats[(x, eps)]
        raise NotImplementedError(f"layer_norm backward without its forward stats ({x})")

    def _csr(self, idx, rows):
        """Buffers for the sorted positions of each index value. Inputs: filled
        every step (host argsort); consts: once now."""
        n = max(1, math.prod(self.shapes[idx]))
        pos, start = "pos:" + idx + f":{rows}", "start:" + idx + f":{rows}"
        if any(d["id"] == idx for d in self.ir["inputs"]):
            if all(pos != it[0] for it in self.step_items):
                self.step_items += [(pos, [n], np.int32), (start, [rows + 1], np.int32)]
                self.host_index.append((idx, rows, pos, start))
        else:
            pos = self._alloc(pos, n=n)
            start = self._alloc(start, n=rows + 1)
            p, s = csr(np.asarray(self.values[idx]).ravel(), rows)
            self.cl.enqueue_copy(self.queue, self.bufs[pos], p)
            self.cl.enqueue_copy(self.queue, self.bufs[start], s)
        return pos, start

    def _reduce(self, node):
        op, nid = node["op"], node["id"]
        x = node["in"][0]
        v = self.view(x)
        ish, osh = self.shapes[x], self.shapes[nid]
        scale = None
        if op == "unbroadcast":
            lead = len(ish) - len(osh)
            red = list(range(lead)) + [lead + d for d, s in enumerate(osh)
                                       if s == 1 and ish[lead + d] != 1]
        else:
            axis = node.get("attr", {}).get("axis")
            red = (list(range(len(ish))) if axis is None else
                   sorted(a % len(ish) for a in ((axis,) if isinstance(axis, int) else axis)))
            if op == "mean":
                scale = max(1, math.prod(ish[d] for d in red))
        nm = self._name(nid, op)
        out = self._alloc(nid)
        n = max(1, math.prod(osh))
        self._step(nm, reduce_kernel(nm, v, osh, red, scale), (_round_up(n, 64),), (64,),
                   [v.base, out], [nid])

    def _gemm_parts(self, mm, reduce_to=None):
        """(M, N, R, nbatch, A view, B view, a_at, b_at) of one matmul-like node,
        read through the operands' views; reduce_to folds the batch into R."""
        op, (a, b) = mm["op"], mm["in"]
        va, vb = self.view(a), self.view(b)
        osh = self.shapes[mm["id"]]
        M, N = osh[-2], osh[-1]
        obatch = osh[:-2]
        R = self.shapes[a][-1] if op in ("matmul", "matmul_nt") else self.shapes[a][-2]

        def bidx(bt, operand_shape):
            ob = operand_shape[:-2]
            if not ob:
                return []
            return bcast_idx(split_linear(bt, obatch) if obatch else [], ob)

        def a_at(bt, m, r, sa=self.shapes[a]):  # pyright: ignore[reportRedeclaration]
            return va.at(bidx(bt, sa) + ([r, m] if op == "matmul_tn" else [m, r]))

        def b_at(bt, r, n, sb=self.shapes[b]):  # pyright: ignore[reportRedeclaration]
            return vb.at(bidx(bt, sb) + ([n, r] if op == "matmul_nt" else [r, n]))
        nbatch = max(1, math.prod(obatch))
        if reduce_to is not None:            # sum over the batch inside the reduction
            Rb, f_a, f_b = R, a_at, b_at
            R, nbatch = R * nbatch, 1

            def a_at(bt, m, r):
                return f_a(f"(({r}) / {Rb})", m, f"(({r}) % {Rb})")

            def b_at(bt, r, n):
                return f_b(f"(({r}) / {Rb})", f"(({r}) % {Rb})", n)
        return M, N, R, nbatch, va, vb, a_at, b_at

    @staticmethod
    def _gemm_config(M, N, R, nbatch):
        """(big tile?, split-K parts) for a GEMM of this size."""
        big = M >= 48 and N >= 48 and -(-M // 64) * -(-N // 64) * nbatch >= 16
        TM = 64 if big else 16
        wgs = -(-M // TM) * -(-N // TM) * nbatch
        splits = min(max(1, 128 // wgs), R // 256) if (wgs < 64 and R >= 1024) else 1
        return big, splits

    def _gemm_sig(self, mm, reduce_to):
        """(M, N, R, nbatch, big, splits) from the shapes alone (before planning)."""
        op, a = mm["op"], mm["in"][0]
        osh = self.shapes[mm["id"]]
        M, N, nb = osh[-2], osh[-1], max(1, math.prod(osh[:-2]))
        R = self.shapes[a][-1] if op in ("matmul", "matmul_nt") else self.shapes[a][-2]
        if reduce_to is not None:
            R, nb = R * nb, 1
        return (M, N, R, nb) + self._gemm_config(M, N, R, nb)

    def _terms(self, parts_list):
        """Term objects (param names p0, p1, ... one per distinct buffer) + buffer names."""
        names, terms = {}, []
        for M, N, R, nb, va, vb, a_at, b_at in parts_list:
            for v in (va, vb):
                names.setdefault(v.base, f"p{len(names)}")

            def unit(f):
                """Is the last index (r for A, n for B) the unit-stride one? (load layout)"""
                try:
                    e = lambda *x: eval(f(*x).replace("/", "//"))
                    return abs(e("0", "0", "1") - e("0", "0", "0")) == 1
                except Exception:
                    return True
            terms.append(Term(names[va.base], names[vb.base], a_at, b_at, R,
                              a_rfast=unit(a_at), b_nfast=unit(b_at)))
        return terms, list(names)

    @staticmethod
    def _grid(M, N, big):
        return ((-(-N // 64) * 16, -(-M // 64) * 16) if big else
                (_round_up(N, 16), _round_up(M, 16)))

    def _gemm(self, mms, consumer=None, reduce_to=None):
        """One GEMM: the sum of the products in mms (one unless they share an
        additive epilogue), with consumer's chain as the epilogue, or reduced
        over the batch into reduce_to."""
        parts = [self._gemm_parts(m, reduce_to) for m in mms]
        M, N, R, nbatch = parts[0][:4]
        big, splits = self._gemm_config(M, N, R, nbatch)
        if len(parts) > 1:
            splits = 1
        terms, bufs = self._terms(parts)
        target = reduce_to or consumer or mms[0]
        epi, epi_args = None, []
        if consumer is not None:
            body = consumer["attr"]["body"] if consumer["op"] == "fused" else [consumer]
            ids = {m["id"] for m in mms}
            inputs = self._inputs(consumer["in"], skip=ids)
            given = {m["id"]: ("c" if k == 0 else "0.0f") for k, m in enumerate(mms)}
            epi = (body, inputs, given, consumer["id"], self.shapes[consumer["id"]])
            epi_args = [v.base for i, v, _, _ in inputs if i not in ids]
        nm = self._name(target["id"], "gemm")
        covers = [m["id"] for m in mms] + ([target["id"]] if target not in mms else [])
        gx, gy = self._grid(M, N, big)
        if splits == 1:
            out = self._alloc(target["id"])
            src = gemm_kernel(nm, M, N, nbatch, terms, big=big, epi=epi)
            self._step(nm, src, (gx, gy, nbatch), (16, 16, 1), bufs + epi_args + [out], covers)
        else:
            part = self._alloc("part:" + target["id"], n=splits * nbatch * M * N)
            src = gemm_kernel(nm, M, N, nbatch, terms, big=big, splits=splits, partial=True)
            self._step(nm, src, (gx, gy, nbatch * splits), (16, 16, 1), bufs + [part], covers)
            out = self._alloc(target["id"])
            nm2 = self._name(target["id"], "splitk_sum")
            total = nbatch * M * N
            self._step(nm2, split_reduce_kernel(nm2, total, splits, epi), (_round_up(total, 64),),
                       (64,), [part] + epi_args + [out], covers)

    def _gemm_group(self, group):
        """Independent GEMMs of one shape in one launch (z = member * nbatch + bt)."""
        parts = [self._gemm_parts(mm, red) for _, mm, red in group]
        M, N, R, nbatch = parts[0][:4]
        big, _ = self._gemm_config(M, N, R, nbatch)
        terms, bufs = self._terms(parts)
        outs = [self._alloc(v) for v, _, _ in group]
        nm = self._name(group[0][0], f"gemm_x{len(group)}")
        covers = []
        for v, mm, red in group:
            covers += [mm["id"]] + ([v] if red is not None else [])
        gx, gy = self._grid(M, N, big)
        src = gemm_kernel(nm, M, N, nbatch, terms, big=big, groups=True)
        self._step(nm, src, (gx, gy, nbatch * len(group)), (16, 16, 1), bufs + outs, covers)

    # ------------------------------------------------------------ build / run
    def _build(self):
        cl = self.cl
        src = ("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" + PREAMBLE + "\n"
               + "\n".join(s for _, s in self.sources) + OPTIM_SRC)
        self.source = src
        self.program = cl.Program(self.ctx, src).build(BUILD_OPTIONS)
        self.kernels = []
        for name, gsize, lsize, args in self.steps:
            k = getattr(self.program, name)
            k.set_args(*[self.bufs[a] for a in args])
            self.kernels.append((k, gsize, lsize))
        self.k_sumsq = self.program.sumsq_part
        self.k_sumsq.set_args(self.G, self.part, np.int32(self.n_flat))
        self.k_clip = self.program.clip_scale
        self.k_clip.set_args(self.part, self.scale, np.int32(self.nparts),
                             np.float32(self.max_norm or 0.0))
        self.k_adamw = self.program.adamw
        self.n_kernels = len(self.kernels) + 2 + (1 if self.max_norm else 0)

    def _upload_inputs(self, inputs):
        cl, q = self.cl, self.queue
        slot = self.n_step % self.RING
        if self.stage_ev[slot] is not None:       # the copy out of this slot is done
            self.stage_ev[slot].wait()  # pyright: ignore[reportAttributeAccessIssue]
        views = self.stage_views[slot]
        if len(inputs) != len(self.ir["inputs"]):
            raise ValueError(f"graph takes {len(self.ir['inputs'])} inputs, got {len(inputs)}")
        host = {}
        for (i, shape, dt), x in zip(self.step_items, inputs):
            x = np.asarray(x)
            if list(x.shape) != list(shape):
                raise ValueError(f"input {i}: shape {list(x.shape)}, graph wants {shape}")
            host[i] = x
        for i, rows in self.checks:
            v = host[i]
            if v.size and (v.min() < 0 or v.max() >= rows):
                raise IndexError(f"index input {i} out of range [0, {rows}): "
                                 f"min {v.min()}, max {v.max()}")
        for (i, shape, dt), x in zip(self.step_items, inputs):
            np.copyto(views[i], np.asarray(x).reshape(views[i].shape), casting="unsafe")
        for i, rows, pos, start in self.host_index:
            p, s_ = csr(host[i].ravel(), rows)
            views[pos][:] = p
            views[start][:] = s_
        self.stage_ev[slot] = cl.enqueue_copy(q, self.block, self.staging[slot][0],
                                              byte_count=self.step_bytes)
        self.n_step += 1

    def forward_backward(self, inputs, events=None):
        """Gradients into the flat buffer (no update)."""
        self._upload_inputs(inputs)
        cl, q = self.cl, self.queue
        for k, g, l in self.kernels:
            e = cl.enqueue_nd_range_kernel(q, k, g, l)
            if events is not None:
                events.append((k.function_name, e))

    def step(self, inputs, lr=None, events=None):
        """One training step: forward, backward, clip, AdamW. Returns nothing
        (the loss is copied back asynchronously: see last_loss / losses)."""
        cl, q = self.cl, self.queue
        self.forward_backward(inputs, events)
        ring = (self.t % self.LOG) * 4             # device-side copies only: never waits
        cl.enqueue_copy(q, self.loss_dev, self.bufs[self.view(self.loss_id).base],
                        byte_count=4, dst_offset=ring)
        for k, i in enumerate(self.track):
            cl.enqueue_copy(q, self.track_dev, self.bufs[self.view(i).base],
                            byte_count=4, dst_offset=k * self.LOG * 4 + ring)
        self.update(lr, events)
        cl.enqueue_copy(q, self.norm_dev, self.scale, byte_count=4, src_offset=4, dst_offset=ring)

    def update(self, lr=None, events=None):
        """Clip (if max_norm) + AdamW over the flat buffers."""
        cl, q = self.cl, self.queue
        self.t += 1
        lr = self.lr if lr is None else lr
        c = adamw_constants(lr, self.b1, self.b2, self.eps, self.wd, self.t)
        e1 = cl.enqueue_nd_range_kernel(q, self.k_sumsq, (self.nparts * 256,), (256,))
        e2 = cl.enqueue_nd_range_kernel(q, self.k_clip, (1,), None)
        self.k_adamw.set_args(self.P, self.G, self.M, self.V, self.scale, np.int32(self.n_flat),
                              c["lr"], c["lr_wd"], c["b1"], c["one_b1"], c["b2"], c["one_b2"],
                              c["eps"], c["bc1"], c["bc2"], np.int32(1 if self.max_norm else 0))
        e3 = cl.enqueue_nd_range_kernel(q, self.k_adamw, (_round_up(self.n_flat, 256),), (256,))
        if events is not None:
            events += [("sumsq_part", e1), ("clip_scale", e2), ("adamw", e3)]

    def _ring(self, buf):
        a = np.empty(self.LOG, np.float32)
        self.cl.enqueue_copy(self.queue, a, buf)     # blocking: waits for the queue
        return a

    def losses(self):
        """Losses of the steps since the last call (waits for the queue). Call
        it at least every LOG steps: the device keeps the last LOG."""
        n, start = self.t, self.state["read_t"]
        self.state["read_t"] = n
        start = max(start, n - self.LOG)
        ring = self._ring(self.loss_dev)
        out = [float(ring[i % self.LOG]) for i in range(start, n)]
        if self.track_dev is not None:
            a = np.empty(len(self.track) * self.LOG, np.float32)
            self.cl.enqueue_copy(self.queue, a, self.track_dev)
            self.state["tracked"] = [[float(a[k * self.LOG + i % self.LOG])
                                      for k in range(len(self.track))] for i in range(start, n)]
        return out

    def tracked(self):
        """The tracked values of the steps the last losses() call returned:
        [[value per track id] per step] (shared TrainSteps: all their steps)."""
        return self.state.get("tracked", [])

    def grad_norms(self):
        """Pre-clip global grad norm of the last step."""
        return float(self._ring(self.norm_dev)[(self.t - 1) % self.LOG]) if self.t else None

    # ------------------------------------------------------------ host access
    def _read_flat(self, buf):
        a = np.empty(self.n_flat, np.float32)
        self.cl.enqueue_copy(self.queue, a, buf)
        return a

    def params(self):
        flat = self._read_flat(self.P)
        return {p: flat[self.offsets[p]:self.offsets[p] + max(1, math.prod(self.shapes[p]))]
                .reshape(self.shapes[p]) for p in self.param_order}

    def gradients(self):
        flat = self._read_flat(self.G)
        return {p: flat[self.offsets[p]:self.offsets[p] + max(1, math.prod(self.shapes[p]))]
                .reshape(self.shapes[p]) for p in self.param_order}

    def read(self, i):
        """Any planned value (for tests): its contiguous copy on the host."""
        v = self.view(i)
        flat = np.empty(self.bufs[v.base].size // 4, np.float32)
        self.cl.enqueue_copy(self.queue, flat, self.bufs[v.base])
        sh = self.shapes[i]
        out = np.empty(max(1, math.prod(sh)), np.float32)
        idx = np.indices(sh).reshape(len(sh), -1).T if sh else [[]]
        if v.contiguous:
            return flat[:out.size].reshape(sh)
        for k, ix in enumerate(idx):
            out[k] = flat[v.num(list(ix))]
        return out.reshape(sh)

    def profile(self, inputs, lr=None):
        """[(kernel name, ms on the device)] for one step (queue made with profile=True)."""
        events = []
        self.step(inputs, lr, events)
        self.queue.finish()
        return [(n, (e.profile.end - e.profile.start) * 1e-6) for n, e in events]

    def profile_isolated(self, inputs, repeat=10):
        """[(kernel name, median ms, median wall ms)] with each forward/backward
        kernel run `repeat` times on its own after one normal pass (they only
        read their inputs and write their own output, so re-running is safe).
        wall = enqueue + finish around one launch: includes the launch cost."""
        import time
        cl, q = self.cl, self.queue
        self.forward_backward(inputs)
        q.finish()
        out = []
        for k, g, l in self.kernels:
            ev, wall = [], []
            for _ in range(repeat):
                t0 = time.perf_counter()
                e = cl.enqueue_nd_range_kernel(q, k, g, l)
                q.finish()
                wall.append((time.perf_counter() - t0) * 1e3)
                ev.append((e.profile.end - e.profile.start) * 1e-6)
            out.append((k.function_name, float(np.median(ev)), float(np.median(wall))))
        return out


def csr(idx, rows):
    """(positions sorted by index value, stable; start offsets per value), int32."""
    idx = np.asarray(idx, np.int64)
    order = np.argsort(idx, kind="stable").astype(np.int32)
    counts = np.bincount(idx, minlength=rows)
    start = np.zeros(rows + 1, np.int32)
    np.cumsum(counts, out=start[1:])
    return order, start
