"""Run an IR.

  run(ir, values, inputs)           eager: every node through numpy-grad's own op
                                    (the reference answer; same numbers as eager)
  compile_graph(graph, backend)     validate -> fuse -> a callable that runs
                                    fused nodes on a backend:
      "opencl"  the whole graph on one OpenCL device (device.DeviceGraph):
                params uploaded once, every node a kernel (matmul too),
                only inputs go up and outputs come back (needs pyopencl)
      "numpy"   one generated NumPy function per fused node (CPU)
      "eager"   no fusion at all
      "auto"    OpenCL if it works, else NumPy
  If a backend cannot start, we warn and use NumPy. If the device graph cannot
  be built or fails, we warn and run node by node (fused nodes as v0 kernels).
  If a fused node fails at run time, we warn and run its body eagerly.

$NGC_GEMM_ACC=double makes the OpenCL matmul accumulate in double.

The default backend is $NGC_BACKEND, else "auto".
"""

from __future__ import annotations

import contextlib
import inspect
import os
import warnings

import numpy as np

from ._ng import ng
from .fuse import fuse
from .trace import ARRAY_ARGS, OPS, TENSOR_ARGS
from .validate import validate

Tensor = ng.Tensor


# ------------------------------------------------------------------ eager
@contextlib.contextmanager
def _default_dtype(ir):
    """numpy-grad casts every Tensor to its default dtype, so run in the dtype
    the graph was traced in: ir["dtype"], or (older IR) the first float param/input)."""
    floats = [d["dtype"] for k in ("params", "inputs") for d in ir[k]
              if d["dtype"].startswith("float")]
    want = ir.get("dtype") or (floats[0] if floats else None)
    prev = ng.set_default_dtype(np.dtype(want) if want else ng.get_default_dtype())
    try:
        yield
    finally:
        ng.set_default_dtype(prev)


_EDGE_PARAMS = {}     # op -> names of its tensor/array parameters, in order


def _edge_params(op):
    if op not in _EDGE_PARAMS:
        sig = inspect.signature(getattr(ng.ops, OPS[op]))
        _EDGE_PARAMS[op] = [p for p in sig.parameters if p in TENSOR_ARGS | ARRAY_ARGS]
    return _EDGE_PARAMS[op]


def eager_node(node, env):
    """Run one (non-fused) node with numpy-grad's op. Returns an np.ndarray."""
    fn = getattr(ng.ops, OPS[node["op"]])
    # JSON has no tuples: axis=(1, 2) comes back as [1, 2], which numpy refuses
    kwargs = {k: tuple(v) if isinstance(v, list) else v
              for k, v in node.get("attr", {}).items()}
    for pname, i in zip(_edge_params(node["op"]), node["in"]):
        v = env[i]
        kwargs[pname] = Tensor(v) if pname in TENSOR_ARGS else v
    return fn(**kwargs).data


def _env(ir, values, inputs):
    if len(inputs) != len(ir["inputs"]):
        raise ValueError(f"graph takes {len(ir['inputs'])} inputs, got {len(inputs)}")
    env = dict(values)
    for d, x in zip(ir["inputs"], inputs):
        x = x.data if isinstance(x, Tensor) else np.asarray(x)
        if list(x.shape) != d["shape"]:
            raise ValueError(f"input {d['id']}: shape {list(x.shape)}, graph wants {d['shape']}")
        env[d["id"]] = x
    return env


def run(ir, values, inputs):
    """Eager reference: run every node with numpy-grad, return the outputs."""
    with _default_dtype(ir):
        env = _env(ir, values, inputs)
        for node in ir["nodes"]:
            env[node["id"]] = eager_node(node, env)
        return [env[o] for o in ir["outputs"]]


# ------------------------------------------------------------------ numpy backend
def _gelu(x):            # same formula as numpy_grad.ops.gelu
    c = float(np.sqrt(2.0 / np.pi))
    return 0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x ** 3)))


def _silu(x):            # same formula as numpy_grad.ops.silu
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -20, 20))))


NUMPY_EXPR = {
    "add": "{0} + {1}", "sub": "{0} - {1}", "mul": "{0} * {1}", "div": "{0} / {1}",
    "neg": "-{0}", "pow_scalar": "{0} ** {p!r}",
    "exp": "np.exp({0})", "log": "np.log({0})", "sqrt": "np.sqrt({0})",
    "relu": "np.where({0} > 0, {0}, 0.0)", "gelu": "gelu({0})", "silu": "silu({0})",
    "masked_fill": "np.where({1}, {value!r}, {0})",
}


def numpy_source(node):
    """Python source for one fused node: one line per op, values stay local."""
    args = [f"x{k}" for k in range(len(node["in"]))]
    local = dict(zip(node["in"], args))
    lines = [f"def fused_{len(node['attr']['body'])}({', '.join(args)}):"]
    for j, m in enumerate(node["attr"]["body"]):
        expr = NUMPY_EXPR[m["op"]].format(*[local[i] for i in m["in"]], **m.get("attr", {}))
        lines.append(f"    v{j} = {expr}   # {m['id']} = {m['op']}({', '.join(m['in'])})")
        local[m["id"]] = f"v{j}"
    lines.append(f"    return {local[node['id']]}")
    return "\n".join(lines) + "\n"


class NumpyBackend:
    """Each fused node becomes a small generated Python function (see
    numpy_source()), a readable twin of the OpenCL kernel.

    On a CPU the win of fusion is cache: eager gelu makes ~6 temporaries the
    size of the whole array, which fall out of cache between ops. So we run
    the function on a few rows at a time (about `chunk_elems` elements):
    the temporaries stay small and hot. Each op is elementwise, so the
    answer is bit-for-bit the same."""

    name = "numpy"

    def __init__(self, chunk_elems=16 * 1024):
        self.chunk_elems = chunk_elems
        self.funcs = {}

    def function(self, node):
        src = numpy_source(node)
        if src not in self.funcs:
            scope = {"np": np, "gelu": _gelu, "silu": _silu}
            exec(compile(src, f"<fused {node['id']}>", "exec"), scope)
            self.funcs[src] = next(v for k, v in scope.items() if k.startswith("fused_"))
        return self.funcs[src]

    def run_fused(self, node, arrays):
        fn = self.function(node)
        shape = tuple(node["shape"])
        rows = shape[0] if shape else 1
        per_row = max(1, int(np.prod(shape[1:])))
        step = max(1, self.chunk_elems // per_row)
        if not shape or step >= rows:
            return fn(*arrays)
        out = np.empty(shape, dtype=ng.get_default_dtype())
        # an input that has the output's first axis is sliced with it;
        # anything else (a bias, a scalar, a mask) broadcasts and is passed whole
        sliced = [a.ndim == len(shape) and a.shape[0] == rows for a in arrays]
        for r in range(0, rows, step):
            part = [a[r:r + step] if s else a for a, s in zip(arrays, sliced)]
            out[r:r + step] = fn(*part)
        return out


def make_backend(name):
    """A backend object, or None for "eager". Falls back to NumPy with a warning."""
    if name == "eager":
        return None
    if name == "numpy":
        return NumpyBackend()
    if name in ("opencl", "auto"):
        try:
            from .opencl import OpenCLBackend
            return OpenCLBackend()
        except Exception as e:
            if name == "opencl":
                warnings.warn(f"OpenCL backend unavailable ({e!r}); using NumPy")
            return NumpyBackend()
    raise ValueError(f"unknown backend {name!r}")


class Compiled:
    """A validated, fused graph you can call like the original function."""

    # Set by bundle.compile_bundle() (declared for type checkers; no runtime default):
    manifest: dict
    plan: dict

    def __init__(self, graph, backend=None, inplace=()):
        validate(graph.ir)
        name = backend or os.environ.get("NGC_BACKEND", "auto")
        self.backend = make_backend(name)
        self.ir = graph.ir if self.backend is None else fuse(graph.ir)
        validate(self.ir)
        self.values = graph.values
        self.n_fused = sum(n["op"] == "fused" for n in self.ir["nodes"])
        self.device = None        # the whole graph on the OpenCL device, if we can
        if getattr(self.backend, "name", None) == "opencl":
            try:
                from .device import DeviceGraph
                self.device = DeviceGraph(self.backend, self.ir, self.values,
                                          acc=os.environ.get("NGC_GEMM_ACC", "float"),
                                          inplace=inplace)
            except Exception as e:
                warnings.warn(f"could not plan the graph on the device ({e!r}); "
                              "running node by node")

    @property
    def backend_name(self):
        return "eager" if self.backend is None else self.backend.name

    def _fused(self, node, env):
        arrays = [env[i] for i in node["in"]]
        try:
            out = self.backend.run_fused(node, arrays)
        except Exception as e:
            warnings.warn(f"fused node {node['id']} failed on {self.backend_name} "
                          f"({e!r}); running it eagerly")
            local = dict(zip(node["in"], arrays))
            for m in node["attr"]["body"]:
                local[m["id"]] = eager_node(m, local)
            return local[node["id"]]
        return np.asarray(out, dtype=ng.get_default_dtype())

    def __call__(self, *inputs):
        if self.device is not None:
            try:
                return self.device(*inputs)
            except (ValueError, IndexError):
                raise                      # bad inputs: the same error eager would give
            except Exception as e:
                warnings.warn(f"device graph failed ({e!r}); running node by node")
                self.device = None
        with _default_dtype(self.ir):
            env = _env(self.ir, self.values, inputs)
            for node in self.ir["nodes"]:
                if node["op"] == "fused":
                    env[node["id"]] = self._fused(node, env)
                else:
                    env[node["id"]] = eager_node(node, env)
            return [env[o] for o in self.ir["outputs"]]


def compile_graph(graph, backend=None, inplace=()) -> Compiled:
    """inplace: (output index, input index) pairs whose output overwrites the
    input's device buffer (see DeviceGraph); ignored off the device."""
    return Compiled(graph, backend, inplace)
