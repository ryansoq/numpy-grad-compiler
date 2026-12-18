"""Run a whole (fused) IR on one OpenCL device, keeping the data there.

v0 ran each fused node as a kernel but copied its inputs up and its result
back every time, and left everything else (matmul, softmax, ...) on the CPU.
Here the whole graph is planned once:

  build (once)   params and consts are uploaded and stay on the device;
                 nodes that only depend on params/consts (W.T, the position
                 embedding of arange(T)) are computed once on the host and
                 uploaded like params ("folding");
                 every node gets a kernel, an output buffer, and its arguments.
  call           upload the inputs -> enqueue every kernel -> read the outputs.

Nodes and their kernels (one work-item per output element unless noted):
  fused / single elementwise op   the v0 kernel (opencl.fused_kernel)
  reshape                         no kernel: same buffer (all buffers are contiguous)
  transpose                       a copy with the permuted index math written in
  embedding                       out[r, c] = table[idx[r], c]
  softmax / layer_norm            last axis only; one work-item per row
  matmul                          tiled GEMM (see GEMM below), batched with
                                  broadcasting; an elementwise chain that only
                                  uses its result runs in the GEMM's epilogue
  anything else                   on the host: read inputs back, run numpy-grad's
                                  op, upload the result (counted in `n_host`)

State (v0.3, for a KV cache): `inplace` lets an elementwise output be written
over one of the graph's input buffers, and step() can leave inputs on the
device (None) and read back only some outputs.

Params are read once at build: if you change a param's values, build again.
float32 only, like numpy-grad's own CL kernels.
"""

from __future__ import annotations

import math

import numpy as np

from .fuse import ELEMENTWISE
from .opencl import BUILD_OPTIONS, PREAMBLE, fused_kernel, chain_code, index_expr, _cname

TS = 16   # GEMM tile: a 16 x 16 work-group computes a 16 x 16 block of C


# ------------------------------------------------------------------ kernel sources
def pairwise_sum(n, term, out, indent="    ", start=0):
    """C lines that add term(j) for j in [start, start + n) into float `out`,
    in exactly NumPy's order (pairwise_sum in loops_utils.h), so a row sum
    gives the same bits as numpy's x.sum(axis=-1):
      n < 8      one by one
      n <= 128   8 running sums r0..r7 (r_k gets j = k, k+8, ...), combined
                 as ((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7)), then the tail
      n > 128    split at n/2 (rounded down to a multiple of 8), recurse."""
    p = indent
    if n < 8:
        return [f"{p}float {out} = 0.0f;",
                f"{p}for (int j = {start}; j < {start + n}; j++) {out} += {term('j')};"]
    if n <= 128:
        main = n - n % 8
        lines = [f"{p}float {out};", f"{p}{{",
                 f"{p}    float r[8];",
                 f"{p}    for (int k = 0; k < 8; k++) r[k] = {term(f'{start} + k')};",
                 f"{p}    for (int i = {start + 8}; i < {start + main}; i += 8)",
                 f"{p}        for (int k = 0; k < 8; k++) r[k] += {term('i + k')};",
                 f"{p}    {out} = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));"]
        if n % 8:
            lines.append(f"{p}    for (int j = {start + main}; j < {start + n}; j++) "
                         f"{out} += {term('j')};")
        return lines + [f"{p}}}"]
    n2 = n // 2
    n2 -= n2 % 8
    return (pairwise_sum(n2, term, out + "a", indent, start)
            + pairwise_sum(n - n2, term, out + "b", indent, start + n2)
            + [f"{p}float {out} = {out}a + {out}b;"])


def transpose_kernel(in_shape, axes, name):
    """out[i0, i1, ...] = in[i_axes^-1 ...]: decompose gid into output indices,
    then sum index * (input stride of the axis it came from)."""
    out_shape = [in_shape[a] for a in axes]
    nd = len(in_shape)
    in_strides = [math.prod(in_shape[d + 1:]) for d in range(nd)]
    out_strides = [math.prod(out_shape[d + 1:]) for d in range(nd)]
    terms = []
    for d in range(nd):
        i = f"(gid / {out_strides[d]})" if out_strides[d] != 1 else "gid"
        if d > 0:
            i = f"({i} % {out_shape[d]})"
        terms.append(f"{i} * {in_strides[axes[d]]}")
    n = math.prod(out_shape)
    return (f"__kernel void {name}(__global const float* in0, __global float* out)\n"
            "{\n"
            "    const int gid = get_global_id(0);\n"
            f"    if (gid >= {n}) return;\n"
            f"    out[gid] = in0[{' + '.join(terms)}];   /* axes {list(axes)} */\n"
            "}\n")


def embedding_kernel(n_rows, d, name):
    return (f"__kernel void {name}(__global const float* table, __global const int* idx,"
            " __global float* out)\n"
            "{\n"
            "    const int gid = get_global_id(0);\n"
            f"    if (gid >= {n_rows * d}) return;\n"
            f"    out[gid] = table[idx[gid / {d}] * {d} + gid % {d}];\n"
            "}\n")


def softmax_kernel(rows, n, name):
    """Same steps as numpy_grad.ops.softmax: x - max, exp, divide by the sum."""
    return (f"__kernel void {name}(__global const float* in0, __global float* out)\n"
            "{\n"
            "    const int r = get_global_id(0);\n"
            f"    if (r >= {rows}) return;\n"
            f"    __global const float* x = in0 + r * {n};\n"
            f"    __global float* y = out + r * {n};\n"
            "    float m = x[0];\n"
            f"    for (int j = 1; j < {n}; j++) m = fmax(m, x[j]);\n"
            f"    for (int j = 0; j < {n}; j++) y[j] = exp(x[j] - m);\n"
            + "\n".join(pairwise_sum(n, lambda j: f"y[{j}]", "s")) + "\n"
            f"    for (int j = 0; j < {n}; j++) y[j] /= s;\n"
            "}\n")


def layer_norm_kernel(rows, n, eps, has_beta, name):
    """Same steps as numpy_grad.ops.layer_norm: mean, centred variance,
    xhat = (x - mean) * rstd, y = xhat * gamma (+ beta)."""
    beta = ", __global const float* beta" if has_beta else ""
    plus_beta = " + beta[j]" if has_beta else ""
    return (f"__kernel void {name}(__global const float* in0, __global const float* gamma"
            f"{beta}, __global float* out)\n"
            "{\n"
            "    const int r = get_global_id(0);\n"
            f"    if (r >= {rows}) return;\n"
            f"    __global const float* x = in0 + r * {n};\n"
            f"    __global float* y = out + r * {n};\n"
            + "\n".join(pairwise_sum(n, lambda j: f"x[{j}]", "sum_x")) + "\n"
            f"    const float mu = sum_x / {n}.0f;\n"
            + "\n".join(pairwise_sum(n, lambda j: f"(x[{j}] - mu) * (x[{j}] - mu)", "sum_c2")) + "\n"
            f"    const float var = sum_c2 / {n}.0f;\n"
            f"    const float rstd = 1.0f / sqrt(var + {float(np.float32(eps))!r}f);\n"
            f"    for (int j = 0; j < {n}; j++) y[j] = ((x[j] - mu) * rstd) * gamma[j]{plus_beta};\n"
            "}\n")


def gemm_kernel(a_shape, b_shape, out_shape, name, epilogue=None, acc="float"):
    """C = A @ B, batched, as a textbook tiled GEMM:

    A work-group of TS x TS work-items owns a TS x TS block of C. For each
    TS-wide step along K, every work-item loads one element of A's tile and
    one of B's tile into local memory; after a barrier each work-item does
    TS multiply-adds from local memory for its own C element.

    Batch dims broadcast like NumPy (a 2-D weight is shared by every batch).
    `epilogue` = (fused node, the matmul's id, input shapes, input dtypes):
    that chain runs on the accumulator before the single store, so e.g.
    x @ W -> + bias -> gelu writes C once and never reads it back.
    `acc` is the accumulator type: "double" rounds each output once.
    """
    M, K = a_shape[-2:]
    N = b_shape[-1]
    batch = tuple(out_shape[:-2])
    a_off = f"({index_expr(a_shape[:-2], batch, 'bt')}) * {M * K}" if a_shape[:-2] else "0"
    b_off = f"({index_expr(b_shape[:-2], batch, 'bt')}) * {K * N}" if b_shape[:-2] else "0"
    params = ["__global const float* A", "__global const float* B"]
    store = ["    out[gid] = c;"]
    if epilogue is not None:
        node, mm_id, in_shapes, in_dtypes = epilogue
        ep_params, ep_lines, result = chain_code(node, in_shapes, in_dtypes, tuple(out_shape),
                                                 given={mm_id: "c"})
        params += ep_params
        store = ep_lines + [f"    out[gid] = {result};"]
    params.append("__global float* out")
    return (f"__kernel __attribute__((reqd_work_group_size({TS}, {TS}, 1)))\n"
            f"void {name}({', '.join(params)})\n"
            "{\n"
            f"    /* ({'x'.join(map(str, batch)) or '-'}) x [{M} x {K}] @ [{K} x {N}] */\n"
            "    const int col = get_global_id(0), row = get_global_id(1), bt = get_global_id(2);\n"
            "    const int lc = get_local_id(0), lr = get_local_id(1);\n"
            f"    __local float As[{TS}][{TS}], Bs[{TS}][{TS}];\n"
            f"    A += {a_off};\n"
            f"    B += {b_off};\n"
            f"    {acc} acc = 0;\n"
            f"    for (int t = 0; t < {K}; t += {TS}) {{\n"
            f"        As[lr][lc] = (row < {M} && t + lc < {K}) ? A[row * {K} + t + lc] : 0.0f;\n"
            f"        Bs[lr][lc] = (t + lr < {K} && col < {N}) ? B[(t + lr) * {N} + col] : 0.0f;\n"
            "        barrier(CLK_LOCAL_MEM_FENCE);\n"
            f"        for (int k = 0; k < {TS}; k++) acc = fma(({acc})As[lr][k], ({acc})Bs[k][lc], acc);\n"
            "        barrier(CLK_LOCAL_MEM_FENCE);\n"
            "    }\n"
            f"    if (row >= {M} || col >= {N}) return;\n"
            f"    const int gid = bt * {M * N} + row * {N} + col;\n"
            "    const float c = (float)acc;\n"
            + "\n".join(store) + "\n"
            "}\n")


def _round_up(n, m):
    return (n + m - 1) // m * m


# ------------------------------------------------------------------ planning
def _as_chain(node):
    """A single elementwise node as a one-op fused node (same kernel code)."""
    if node["op"] == "fused":
        return node
    return {"id": node["id"], "op": "fused", "in": list(node["in"]),
            "shape": node["shape"], "attr": {"body": [node]}}


def _use_counts(ir):
    uses = {}
    for n in ir["nodes"]:
        for i in n["in"]:
            uses[i] = uses.get(i, 0) + 1
    for o in ir["outputs"]:
        uses[o] = uses.get(o, 0) + 1
    return uses


def find_epilogues(ir, shapes):
    """matmul id -> the elementwise node that becomes its epilogue.

    A matmul qualifies when its result is used exactly once, by a fused (or
    single elementwise) node with the same output shape: then nobody else
    needs the raw product and the chain can run before the store. The chain
    runs where the consumer was (all its other inputs exist by then)."""
    uses = _use_counts(ir)
    ops = {n["id"]: n["op"] for n in ir["nodes"]}
    mm_in = {n["id"]: n["in"] for n in ir["nodes"]}
    out = {}
    taken = set()
    for n in ir["nodes"]:
        if n["op"] != "fused" and n["op"] not in ELEMENTWISE:
            continue
        for i in n["in"]:
            if (ops.get(i) == "matmul" and uses[i] == 1
                    and all(len(shapes[x]) >= 2 for x in mm_in[i]) and i not in out
                    and n["id"] not in taken and shapes[i] == list(n["shape"])
                    and n["in"].count(i) == 1):
                out[i] = n
                taken.add(n["id"])
                break
    return out


class DeviceGraph:
    """A fused IR planned onto one OpenCL device. Call it like Compiled.

    matmul="gemm" runs matmul as an OpenCL kernel; "host" reads its inputs
    back and uses NumPy (what step 1 of v0.1 measured). epilogue=True runs
    the elementwise chain after a matmul inside the GEMM."""

    def __init__(self, backend, ir, values, matmul="gemm", epilogue=True, acc="float",
                 inplace=()):
        from .runtime import _default_dtype
        self._dtype = lambda: _default_dtype(ir)      # host work runs in the graph's dtype
        with self._dtype():
            self.acc = acc
            self.inplace = self._check_inplace(ir, inplace)
            self._build(backend, ir, values, matmul, epilogue)

    @staticmethod
    def _check_inplace(ir, pairs):
        """{output node id: input id} for (output index, input index) pairs.

        The output's kernel writes into the input's buffer (state that is
        updated every call, e.g. a KV cache). Safe only if that node is the
        input's single consumer, is elementwise, and has the input's exact
        shape: each work-item then reads input[gid] before writing out[gid]."""
        out = {}
        uses = _use_counts(ir)
        by_id = {n["id"]: n for n in ir["nodes"]}
        for o, i in pairs:
            oid, inp = ir["outputs"][o], ir["inputs"][i]
            node = by_id.get(oid)
            if (node is None or (node["op"] != "fused" and node["op"] not in ELEMENTWISE)
                    or list(node["shape"]) != list(inp["shape"]) or inp["dtype"] != "float32"
                    or uses.get(inp["id"], 0) != 1 or inp["id"] not in node["in"]):
                raise ValueError(f"output {oid} cannot be computed in place of input {inp['id']}")
            out[oid] = inp["id"]
        return out

    def __call__(self, *inputs):
        with self._dtype():
            return self._run(inputs)

    def step(self, inputs, read=None):
        """One call that keeps state on the device (used for the KV cache).

        inputs   one per graph input; None leaves that input's device buffer
                 as it is (not uploaded again). With `inplace` at build, an
                 input buffer holds the new state after each call.
        read     output indices to read back (default: all); returns those."""
        with self._dtype():
            return self._run(inputs, read=read)

    def profile(self, *inputs):
        """[(kernel name, ms on the device)] for one call. Needs a queue made
        with cl.command_queue_properties.PROFILING_ENABLE."""
        events = []
        with self._dtype():
            self._run(inputs, events)
        return [(name, (e.profile.end - e.profile.start) * 1e-6) for name, e in events]

    def _build(self, backend, ir, values, matmul, epilogue):
        from .runtime import eager_node
        self.cl = cl = backend.cl
        self.ctx, self.queue = backend.ctx, backend.queue
        self.ir, self.values = ir, values
        self._eager_node = eager_node
        self.shapes = {d["id"]: list(d["shape"]) for k in ("inputs", "params", "consts")
                       for d in ir[k]}
        self.dtypes = {d["id"]: d["dtype"] for k in ("inputs", "params", "consts")
                       for d in ir[k]}
        for n in ir["nodes"]:
            self.shapes[n["id"]] = list(n["shape"])
        self.dev = {}          # IR id -> cl.Buffer holding its value
        self.steps = []        # what __call__ runs, in order
        self.sources = []      # (kernel name, source) -> one program
        self.n_host = 0        # nodes that run on the host each call
        self.n_epilogue = 0
        self.fusion = []       # [{"kind", "name", "covers": [IR node ids]}] in plan order

        const = {i for i in values}
        for d in ir["inputs"]:
            const.discard(d["id"])
        self.env = env = dict(values)      # host values: params, consts, folded, inputs
        self.produced = set()              # ids computed on the device each call
        for d in ir["inputs"]:             # input buffers: filled by each call
            nbytes = 1 if d["dtype"] == "bool" else 4      # ints go up as int32
            self.dev[d["id"]] = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY,
                                          max(1, math.prod(d["shape"])) * nbytes)
        epi = find_epilogues(ir, self.shapes) if (matmul == "gemm" and epilogue) else {}
        epi_at = {n["id"]: mm for mm, n in epi.items()}       # consumer -> matmul
        by_id = {n["id"]: n for n in ir["nodes"]}

        for node in ir["nodes"]:
            if all(i in const for i in node["in"]):           # fold: compute once now
                env[node["id"]] = eager_node(node, env)
                const.add(node["id"])
                self.fusion.append({"kind": "folded", "name": None, "covers": [node["id"]]})
                continue
            if node["id"] in epi:                              # runs in its consumer
                continue
            if node["id"] in epi_at:
                self._plan_gemm(by_id[epi_at[node["id"]]], node, env)
                self.n_epilogue += 1
            else:
                self._plan(node, env, matmul)

        fp64 = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" if self.acc == "double" else ""
        src = fp64 + PREAMBLE + "\n" + "\n".join(s for _, s in self.sources)
        self.program = cl.Program(self.ctx, src).build(BUILD_OPTIONS)
        self.source = src
        for step in self.steps:
            if step[0] == "kernel":
                _, name, gsize, lsize, args = step
                k = getattr(self.program, name)
                k.set_args(*[self.buf(a) for a in args])
                step[1] = k

    # ------------------------------------------------------------ buffers
    def _upload(self, arr):
        cl = self.cl
        arr = np.ascontiguousarray(arr)
        if arr.dtype == bool:
            arr = arr.astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int32)
        else:
            arr = arr.astype(np.float32)
        return cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                         hostbuf=arr if arr.size else np.zeros(1, arr.dtype))

    def buf(self, i):
        """The device buffer for IR id i (params/consts/folded: uploaded on first use)."""
        if i not in self.dev:
            if i in self.env:
                self.dev[i] = self._upload(self.env[i])
            else:
                raise KeyError(f"{i} has no device buffer")
        return self.dev[i]

    def _new(self, i, nbytes_per=4):
        if i in self.inplace:                 # state: write over the input's buffer
            self.dev[i] = self.dev[self.inplace[i]]
            self.produced.add(i)
            return
        n = max(1, math.prod(self.shapes[i]))
        self.dev[i] = self.cl.Buffer(self.ctx, self.cl.mem_flags.READ_WRITE, n * nbytes_per)
        self.produced.add(i)

    def _dtype_of(self, i, env):
        if i in self.dtypes:
            return self.dtypes[i]
        if i in env:
            return "bool" if env[i].dtype == bool else str(env[i].dtype)
        return "float32"

    def _kernel(self, src_fn, node, gsize, lsize, args, covers=None):
        name = f"k{len(self.sources)}_{_cname(node['id'])}"
        self.sources.append((name, src_fn(name)))
        self.steps.append(["kernel", name, gsize, lsize, args])
        self.fusion.append({"kind": "kernel", "name": name,
                            "covers": covers or [node["id"]]})
        self._new(node["id"])

    # ------------------------------------------------------------ one node
    def _plan(self, node, env, matmul):
        op, i, shape = node["op"], node["in"], self.shapes[node["id"]]
        n = max(1, math.prod(shape))
        g1 = (_round_up(n, 64),)
        if op == "fused" or op in ELEMENTWISE:
            ch = _as_chain(node)
            in_shapes = [self.shapes[x] for x in i]
            in_dtypes = [self._dtype_of(x, env) for x in i]
            self._kernel(lambda nm: fused_kernel(ch, in_shapes, in_dtypes, nm),
                         node, g1, (64,), i + [node["id"]])
        elif op == "reshape":
            self.dev[node["id"]] = self.buf(i[0])    # same bytes, new shape
            self.fusion.append({"kind": "alias", "name": None, "covers": [node["id"]]})
            if i[0] in self.produced:
                self.produced.add(node["id"])
        elif op == "transpose":
            nd = len(self.shapes[i[0]])
            axes = node.get("attr", {}).get("axes") or list(range(nd))[::-1]
            axes = [a % nd for a in axes]
            self._kernel(lambda nm: transpose_kernel(self.shapes[i[0]], axes, nm),
                         node, g1, (64,), [i[0], node["id"]])
        elif (op == "embedding" and len(self.shapes[i[0]]) == 2
              and i[1] not in self.produced):          # indices from the host, as int32
            d = self.shapes[i[0]][1]
            self.steps.append(["check_index", i[1], self.shapes[i[0]][0]])
            self._kernel(lambda nm: embedding_kernel(n // d, d, nm),
                         node, g1, (64,), [i[0], i[1], node["id"]])
        elif op == "softmax" and node.get("attr", {}).get("axis", -1) in (-1, len(shape) - 1):
            rows = n // shape[-1]
            self._kernel(lambda nm: softmax_kernel(rows, shape[-1], nm),
                         node, (_round_up(rows, 64),), (64,), [i[0], node["id"]])
        elif op == "layer_norm":
            rows = n // shape[-1]
            eps = node.get("attr", {}).get("eps", 1e-5)
            self._kernel(lambda nm: layer_norm_kernel(rows, shape[-1], eps, len(i) == 3, nm),
                         node, (_round_up(rows, 64),), (64,), list(i) + [node["id"]])
        elif (op == "matmul" and matmul == "gemm" and len(self.shapes[i[0]]) >= 2
              and len(self.shapes[i[1]]) >= 2):
            self._plan_gemm(node, None, env)
        else:
            self.steps.append(["host", node])
            self.fusion.append({"kind": "host", "name": None, "covers": [node["id"]]})
            self.n_host += 1
            self._new(node["id"])

    def _plan_gemm(self, mm, consumer, env):
        a, b = mm["in"]
        out_shape = self.shapes[mm["id"]]
        M, N = out_shape[-2], out_shape[-1]
        batch = math.prod(out_shape[:-2])
        gsize = (_round_up(N, TS), _round_up(M, TS), batch)
        args = [a, b]
        target = mm
        epilogue = None
        if consumer is not None:
            ch = _as_chain(consumer)
            epilogue = (ch, mm["id"], [self.shapes[x] for x in ch["in"]],
                        [self._dtype_of(x, env) for x in ch["in"]])
            args += [x for x in ch["in"] if x != mm["id"]]
            target = consumer
        args.append(target["id"])
        self._kernel(lambda nm: gemm_kernel(self.shapes[a], self.shapes[b], out_shape, nm,
                                            epilogue, self.acc),
                     target, gsize, (TS, TS, 1), args,
                     covers=[mm["id"]] + ([consumer["id"]] if consumer is not None else []))

    # ------------------------------------------------------------ run
    def _host(self, i):
        """Value of i on the host: read back if the device computed it."""
        return self._read(i) if i in self.produced else self.env[i]

    def _read(self, i):
        arr = np.empty(self.shapes[i], np.float32)
        self.cl.enqueue_copy(self.queue, arr, self.dev[i])
        return arr

    def _run(self, inputs, events=None, read=None):
        cl, q = self.cl, self.queue
        for d, x in zip(self.ir["inputs"], inputs):
            if x is None:                                 # keep what the device has
                continue
            x = np.asarray(getattr(x, "data", x))
            if list(x.shape) != d["shape"]:
                raise ValueError(f"input {d['id']}: shape {list(x.shape)}, "
                                 f"graph wants {d['shape']}")
            self.env[d["id"]] = x
            conv = (x.astype(np.int32) if np.issubdtype(x.dtype, np.integer)
                    else x.astype(np.uint8) if x.dtype == bool else x.astype(np.float32))
            cl.enqueue_copy(q, self.dev[d["id"]], np.ascontiguousarray(conv))
        for step in self.steps:
            kind = step[0]
            if kind == "kernel":
                e = cl.enqueue_nd_range_kernel(q, step[1], step[2], step[3])
                if events is not None:
                    events.append((step[1].function_name, e))
            elif kind == "check_index":
                idx = self._host(step[1])
                if idx.size and (idx.min() < 0 or idx.max() >= step[2]):
                    raise IndexError(f"embedding index out of range [0, {step[2]}): "
                                     f"min {idx.min()}, max {idx.max()}")
            else:                                         # host: read back, run, upload
                node = step[1]
                local = {i: self._host(i) for i in node["in"]}
                out = np.ascontiguousarray(self._eager_node(node, local), np.float32)
                cl.enqueue_copy(q, self.dev[node["id"]], out)
        outs = []
        for k in (range(len(self.ir["outputs"])) if read is None else read):
            o = self.ir["outputs"][k]
            outs.append(np.empty(self.shapes[o], np.float32))
            cl.enqueue_copy(q, outs[-1], self.buf(o))     # blocking: waits for the kernels
        return outs
