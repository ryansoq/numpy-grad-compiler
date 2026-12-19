"""OpenCL backend: turn one fused node into one OpenCL C kernel.

Each work-item computes ONE output element:
  1. gid = its flat index in the output.
  2. Load each input at the index that element maps to (broadcasting is done
     with index math, worked out here in Python and written into the source
     as plain numbers, because all shapes are known when we compile).
  3. Run the chain of ops on that value in registers.
  4. Write one float to out[gid].

`opencl_source()` is pure Python (no pyopencl needed), so tests can read the
generated kernel on any machine. `OpenCLBackend` needs pyopencl and a device.
float32 only, like numpy-grad's own CL kernels.
"""

from __future__ import annotations

import math
import os

import numpy as np

# Helpers put at the top of every kernel. Same formulas, in the same order, as
# numpy_grad/ops.py. Rounding follows NumPy as closely as we can, because tiny
# per-op differences grow through a deep forward:
#   FP_CONTRACT OFF   a * b + c is two roundings like NumPy, never a fused fma
#   BUILD_OPTIONS     correctly rounded / and sqrt (OpenCL allows 2.5-3 ulp)
#   pown(x, 3)        NumPy's x ** 3 is one powf, not x * x * x
PREAMBLE = """\
#pragma OPENCL FP_CONTRACT OFF
inline float gelu_f(float x) {
    const float c = 0.7978845608028654f;   /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanh(c * (x + 0.044715f * pown(x, 3))));
}
inline float silu_f(float x) {
    const float xc = clamp(x, -20.0f, 20.0f);   /* avoid overflow in exp(-x) */
    return x * (1.0f / (1.0f + exp(-xc)));
}
/* backward (v1): the formulas of numpy-grad's gelu / silu closures */
inline float gelu_grad_f(float g, float x) {
    const float c = 0.7978845608028654f;
    const float t = tanh(c * (x + 0.044715f * pown(x, 3)));
    const float d_inner = c * (1.0f + 0.134145f * pown(x, 2));
    return g * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - pown(t, 2)) * d_inner);
}
inline float silu_grad_f(float g, float x) {
    const float xc = clamp(x, -20.0f, 20.0f);
    const float sig = 1.0f / (1.0f + exp(-xc));
    return g * (sig + x * sig * (1.0f - sig));
}
"""


BUILD_OPTIONS = ["-cl-fp32-correctly-rounded-divide-sqrt"]


def float_literal(v) -> str:
    """A Python number as an OpenCL float literal (rounded to float32 first)."""
    v = float(np.float32(v))
    if math.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    if math.isnan(v):
        return "NAN"
    return repr(v) + "f"


def op_expr(op, args, attr) -> str:
    """OpenCL C expression for one elementwise op on already-loaded values."""
    a = args[0]
    b = args[1] if len(args) > 1 else None
    if op == "add":
        return f"{a} + {b}"
    if op == "sub":
        return f"{a} - {b}"
    if op == "mul":
        return f"{a} * {b}"
    if op == "div":
        return f"{a} / {b}"
    if op == "neg":
        return f"-{a}"
    if op == "pow_scalar":
        p = attr["p"]
        if float(p).is_integer():
            return f"pown({a}, {int(p)})"     # pow() of a negative base is NaN in OpenCL
        return f"pow({a}, {float_literal(p)})"
    if op in ("exp", "log", "sqrt"):
        return f"{op}({a})"
    if op == "relu":
        return f"({a} > 0.0f ? {a} : 0.0f)"
    if op == "gelu":
        return f"gelu_f({a})"
    if op == "silu":
        return f"silu_f({a})"
    if op == "masked_fill":
        return f"({b} ? {float_literal(attr['value'])} : {a})"
    # backward ops (autodiff.py): a is the incoming gradient
    if op == "gelu_grad":
        return f"gelu_grad_f({a}, {b})"
    if op == "silu_grad":
        return f"silu_grad_f({a}, {b})"
    if op == "relu_grad":
        return f"({b} > 0.0f ? {a} : 0.0f)"
    if op == "sqrt_grad":
        return f"{a} * 0.5f / {b}"
    if op == "pow_grad":
        p = float(attr["p"])
        pw = (f"pown({b}, {int(p - 1)})" if (p - 1).is_integer()
              else f"pow({b}, {float_literal(p - 1)})")
        return f"{a} * {float_literal(p)} * {pw}"
    if op == "copy":
        return a
    raise ValueError(f"no OpenCL expression for {op!r}")


def index_expr(in_shape, out_shape, var="gid") -> str:
    """Where output element `var` (default gid) reads from an input that
    broadcasts to out_shape.

    out index along dim d  = (gid / out_stride[d]) % out_shape[d]
    input flat index       = sum over dims d that are not broadcast (size > 1)
                             of (that index) * in_stride[d]
    Examples (out (4, 2, 3)):  in (4, 2, 3) -> gid      in () -> 0
                               in (2, 1)    -> (gid / 3) % 2
    """
    in_shape, out_shape = tuple(in_shape), tuple(out_shape)
    if in_shape == out_shape:
        return var
    nd = len(out_shape)
    padded = (1,) * (nd - len(in_shape)) + in_shape
    out_strides = [math.prod(out_shape[d + 1:]) for d in range(nd)]
    in_strides = [math.prod(padded[d + 1:]) for d in range(nd)]
    terms = []
    for d in range(nd):
        if padded[d] == 1 or out_shape[d] == 1:
            continue                                   # broadcast: stride 0
        t = var if out_strides[d] == 1 else f"({var} / {out_strides[d]})"
        if d > 0:                                      # dim 0 never wraps around
            t = f"{t} % {out_shape[d]}"
        if in_strides[d] != 1:
            t = f"({t}) * {in_strides[d]}" if d > 0 else f"{t} * {in_strides[d]}"
        terms.append(t)
    return " + ".join(terms) or "0"


def _cname(i):
    return "".join(ch if ch.isalnum() else "_" for ch in i)


def chain_code(node, in_shapes, in_dtypes, out_shape, given=None):
    """(kernel params, body lines, result variable) for a fused node's chain.

    Each input is loaded at the index output element `gid` maps to; inputs
    named in `given` (IR id -> C expression) are already in a register,
    e.g. a matmul's accumulator when the chain is that matmul's epilogue."""
    given = given or {}
    params, lines = [], []
    local = dict(given)           # IR id -> C variable holding its value
    for k, (i, shape, dt) in enumerate(zip(node["in"], in_shapes, in_dtypes)):
        if i in given:
            continue
        ctype = "uchar" if dt == "bool" else "float"
        params.append(f"__global const {ctype}* in{k}")
        lines.append(f"    const {ctype} x{k} = in{k}[{index_expr(shape, out_shape)}];"
                     f"   /* {i} {list(shape)} */")
        local[i] = f"x{k}"
    for j, m in enumerate(node["attr"]["body"]):
        expr = op_expr(m["op"], [local[i] for i in m["in"]], m.get("attr", {}))
        lines.append(f"    const float v{j} = {expr};   /* {m['id']} = {m['op']}({', '.join(m['in'])}) */")
        local[m["id"]] = f"v{j}"
    return params, lines, local[node["id"]]


def fused_kernel(node, in_shapes, in_dtypes, name):
    """OpenCL C for one fused node, without PREAMBLE (see opencl_source)."""
    out_shape = tuple(node["shape"])
    n = math.prod(out_shape)
    params, lines, result = chain_code(node, in_shapes, in_dtypes, out_shape)
    params.append("__global float* out")
    return (f"__kernel void {name}({', '.join(params)})\n"
            "{\n"
            "    const int gid = get_global_id(0);\n"
            f"    if (gid >= {n}) return;\n"
            + "\n".join(lines) + "\n"
            f"    out[gid] = {result};\n"
            "}\n")


def opencl_source(node, in_shapes, in_dtypes):
    """(kernel source, kernel name) for a fused node with these input shapes."""
    name = "fused_" + _cname(node["id"])
    return PREAMBLE + "\n" + fused_kernel(node, in_shapes, in_dtypes, name), name


# ------------------------------------------------------------------ device
def opencl_available() -> bool:
    """True if pyopencl imports and sees at least one device."""
    try:
        import pyopencl as cl
        return any(p.get_devices() for p in cl.get_platforms())
    except Exception:
        return False


class OpenCLBackend:
    """Runs fused nodes as kernels. Each call uploads the inputs and reads the
    result back (v0: simple, not yet keeping data on the device)."""

    name = "opencl"

    def __init__(self):
        import pyopencl as cl
        self.cl = cl
        # NGC_CL="platform,device" picks one; default: first GPU, else anything
        if os.environ.get("NGC_CL"):
            p, d = (int(v) for v in os.environ["NGC_CL"].split(","))
            device = cl.get_platforms()[p].get_devices()[d]
        else:
            devs = [d for p in cl.get_platforms() for d in p.get_devices()]
            if not devs:
                raise RuntimeError("pyopencl found no OpenCL device")
            gpus = [d for d in devs if d.type & cl.device_type.GPU]
            device = (gpus or devs)[0]
        self.device = device
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx)
        self.kernels = {}         # source -> compiled kernel

    def kernel(self, src, name):
        if src not in self.kernels:
            self.kernels[src] = getattr(self.cl.Program(self.ctx, src).build(BUILD_OPTIONS), name)
        return self.kernels[src]

    def run_fused(self, node, arrays):
        cl = self.cl
        arrays = [np.ascontiguousarray(a, dtype=np.uint8 if a.dtype == bool else np.float32)
                  for a in arrays]
        src, name = opencl_source(node, [a.shape for a in arrays],
                                  ["bool" if a.dtype == np.uint8 else "float32" for a in arrays])
        k = self.kernel(src, name)
        mf = cl.mem_flags
        bufs = [cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
                for a in arrays]
        out = np.empty(node["shape"], dtype=np.float32)
        out_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, max(out.nbytes, 4))
        k(self.queue, (max(out.size, 1),), None, *bufs, out_buf)
        cl.enqueue_copy(self.queue, out, out_buf)
        return out
