"""trace(): run a numpy-grad function once and write down every op as IR.

How it works (no change to numpy-grad):
  numpy-grad looks ops up by name every time they are called
  (`from .ops import add` inside Tensor.__add__, `ops.layer_norm(...)` in nn.py).
  So for the length of one call we swap each function in `numpy_grad.ops`
  for a small wrapper that
      1. calls the real op (eager, same numbers as always),
      2. appends one IR node: op name, input ids, output shape, attributes.
  Afterwards the original functions are put back (try/finally).

IR (see docs/design.md):
  {"version": 0,
   "dtype":   "float32",                                        # numpy-grad's default dtype while tracing
   "inputs":  [{"id": "x0", "shape": [...], "dtype": "..."}],   # given at run time
   "params":  [{"id": "W",  "shape": [...], "dtype": "..."}],   # values in Graph.values
   "consts":  [{"id": "c0", "shape": [], "dtype": "float32", "value": 0.5}],
   "nodes":   [{"id": "t1", "op": "matmul", "in": ["x0", "W"], "shape": [...]}],
   "outputs": ["t3"]}
"consts" is the one addition to the draft: Python numbers (`x * 0.5`) and
fixed arrays (the causal mask, `np.arange(T)`) that the forward makes itself.
"""

from __future__ import annotations

import inspect
import json

import numpy as np

from ._ng import ng

Tensor = ng.Tensor

# IR op name -> name of the function in numpy_grad/ops.py
OPS = {
    "add": "add", "sub": "sub", "mul": "mul", "div": "div", "neg": "neg",
    "pow_scalar": "pow_scalar", "matmul": "matmul",
    "sum": "sum_op", "mean": "mean_op",
    "exp": "exp", "log": "log", "relu": "relu", "gelu": "gelu", "silu": "silu",
    "sqrt": "sqrt", "softmax": "softmax", "transpose": "transpose",
    "reshape": "reshape", "embedding": "embedding", "masked_fill": "masked_fill",
    "dropout": "dropout", "layer_norm": "layer_norm",
    "cross_entropy": "cross_entropy_loss",
}

# What each argument of an op is, by its parameter name in ops.py.
TENSOR_ARGS = {"a", "b", "x", "table", "logits", "gamma", "beta"}   # graph edges
ARRAY_ARGS = {"indices", "mask", "targets"}                         # plain arrays: edges too
# everything else (axis, keepdims, axes, shape, p, value, eps) is an attribute

INLINE_CONST_MAX = 64   # consts with at most this many elements are written into the JSON


def _jsonable(v):
    """Turn an attribute into plain JSON data (tuples -> lists, np ints -> int)."""
    if isinstance(v, (tuple, list)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def named_params(obj, prefix=""):
    """Walk a Module like Module.parameters() does, but keep the path as a name:
    {"blocks.0.mha.Wq.W": Tensor, ...}."""
    out = {}

    def walk(o, name):
        if isinstance(o, Tensor):
            if o.requires_grad and not o._parents and id(o) not in seen:
                seen.add(id(o))
                out[name] = o
        elif isinstance(o, ng.nn.Module):
            for k, v in vars(o).items():
                walk(v, f"{name}.{k}" if name else k)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{name}.{i}" if name else str(i))

    seen = set()
    walk(obj, prefix)
    return out


class Graph:
    """The result of trace(): the IR (pure JSON data) plus the arrays it needs."""

    # Set after __init__ (declared for type checkers; no runtime default):
    dropout_inputs: list    # by trace()
    manifest: dict          # by bundle.load_bundle()
    path: object            # by bundle.load_bundle()

    def __init__(self, ir: dict, values: dict, outputs: list):
        self.ir = ir              # JSON-able dict
        self.values = values      # id -> np.ndarray for params and consts
        self.outputs = outputs    # eager outputs of the traced call (np arrays)

    def to_json(self, header=None) -> str:
        """JSON with one node per line, so it reads like a program.
        header: extra top-level keys written first (e.g. a bundle's format)."""
        return ir_to_json(self.ir, header)

    def save(self, path):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.to_json())


LIST_KEYS = ("inputs", "params", "consts", "nodes")


def ir_to_json(ir, header=None) -> str:
    """An IR dict as JSON text: scalar keys first, then one item per line."""
    head = dict(header or {})
    head.update((k, v) for k, v in ir.items() if k not in LIST_KEYS + ("outputs",))
    lines = ["{"] + [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},"
                     for k, v in head.items()]
    for key in LIST_KEYS:
        items = ir[key]
        lines.append(f'  "{key}": [')
        for i, item in enumerate(items):
            comma = "," if i < len(items) - 1 else ""
            lines.append("    " + json.dumps(item, ensure_ascii=False) + comma)
        lines.append("  ],")
    lines.append(f'  "outputs": {json.dumps(ir["outputs"])}')
    lines.append("}")
    return "\n".join(lines) + "\n"


class _Recorder:
    def __init__(self, params: dict):
        self.ir = {"version": 0, "dtype": np.dtype(ng.get_default_dtype()).name,
                   "inputs": [], "params": [], "consts": [], "nodes": [], "outputs": []}
        self.values = {}
        self.ids = {}          # id(python object) -> IR id
        self.keep = []         # hold every object we gave an id, so id() is never reused
        self.param_names = {id(t): name for name, t in params.items()}
        self.dropout_inputs = []   # the traced call's dropout masks (extra inputs)
        self.depth = 0         # >0 while inside an op (ops never call ops today; just in case)

    def _name(self, obj, ir_id):
        self.ids[id(obj)] = ir_id
        self.keep.append(obj)
        return ir_id

    @staticmethod
    def _desc(ir_id, arr):
        return {"id": ir_id, "shape": list(arr.shape), "dtype": arr.dtype.name}

    def add_input(self, x):
        arr = x.data if isinstance(x, Tensor) else np.asarray(x)
        ir_id = f"x{len(self.ir['inputs'])}"
        self.ir["inputs"].append(self._desc(ir_id, arr))
        return self._name(x, ir_id)

    def _const(self, obj, arr):
        ir_id = f"c{len(self.ir['consts'])}"
        d = self._desc(ir_id, arr)
        if arr.size <= INLINE_CONST_MAX:
            d["value"] = arr.tolist()
        self.ir["consts"].append(d)
        self.values[ir_id] = arr
        return self._name(obj, ir_id)

    def tensor_id(self, t):
        if id(t) in self.ids:
            return self.ids[id(t)]
        if t.requires_grad and not t._parents:            # a parameter
            name = self.param_names.get(id(t), f"p{len(self.ir['params'])}")
            self.ir["params"].append(self._desc(name, t.data))
            self.values[name] = t.data
            return self._name(t, name)
        # made outside the traced ops (e.g. Tensor(0.5) from `x * 0.5`): a constant
        return self._const(t, t.data)

    def array_id(self, a):
        if id(a) in self.ids:
            return self.ids[id(a)]
        return self._const(a, np.asarray(a))

    def record(self, op, sig, args, kwargs, out):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        ins, attr = [], {}
        for name, v in bound.arguments.items():
            if name in TENSOR_ARGS:
                if v is not None:          # layer_norm(beta=None)
                    ins.append(self.tensor_id(v))
            elif name in ARRAY_ARGS:
                ins.append(self.array_id(v))
            else:
                attr[name] = _jsonable(v)
        node = {"id": f"t{len(self.ir['nodes']) + 1}", "op": op, "in": ins,
                "shape": list(out.shape)}
        if attr:
            node["attr"] = attr
        self.ir["nodes"].append(node)
        self._name(out, node["id"])

    def record_dropout(self, sig, args, kwargs, out, state):
        """dropout(x, p > 0) -> mul(x, keep) with `keep` a new graph input
        (role "dropout_mask"): the mask is random, so each step passes its own
        (dropout_masks). We redraw the traced call's mask from the RNG state
        it started from, so the trace's own numbers are unchanged."""
        bound = sig.bind(*args, **kwargs)
        x, p = bound.arguments["a"], float(bound.arguments["p"])
        rng = np.random.RandomState()
        rng.set_state(state)
        keep = dropout_keep(x.data.shape, p, x.data.dtype, rng)
        mid = f"x{len(self.ir['inputs'])}"
        d = self._desc(mid, keep)
        d.update(role="dropout_mask", p=p)
        self.ir["inputs"].append(d)
        self.keep.append(keep)
        self.dropout_inputs.append(keep)
        node = {"id": f"t{len(self.ir['nodes']) + 1}", "op": "mul",
                "in": [self.tensor_id(x), mid], "shape": list(out.shape),
                "from": "dropout"}
        self.ir["nodes"].append(node)
        self._name(out, node["id"])


def dropout_keep(shape, p, dtype, rng=None):
    """numpy-grad's dropout mask, expression for expression (ops.dropout):
    (random_sample(shape) >= p) as dtype, divided by (1 - p). rng: np.random
    (the global stream numpy-grad draws from) or a np.random.RandomState."""
    rng = np.random if rng is None else rng
    keep = (rng.random_sample(tuple(shape)) >= p).astype(dtype)
    keep /= (1.0 - p)
    return keep


def dropout_masks(ir, rng=None):
    """One keep mask per dropout of `ir`, drawn in trace order from `rng`
    (default the global np.random, as numpy-grad's forward draws them).
    Pass them after the other inputs."""
    return [dropout_keep(d["shape"], d["p"], d["dtype"], rng)
            for d in ir["inputs"] if d.get("role") == "dropout_mask"]


def trace(fn, example_inputs, params=None) -> Graph:
    """Run fn(*example_inputs) once (eager) and return its Graph.

    example_inputs: Tensors (float data) or np arrays (token ids, ...).
    params: dict name -> Tensor, or a Module (names like "blocks.0.mha.Wq.W"),
            or None (parameters are then called p0, p1, ...).
    """
    if params is None:
        params = {}
    elif isinstance(params, ng.nn.Module):
        params = named_params(params)
    rec = _Recorder(params)
    for x in example_inputs:
        rec.add_input(x)

    originals = {fname: getattr(ng.ops, fname) for fname in OPS.values()}

    def make_wrapper(op, real):
        sig = inspect.signature(real)

        def wrapper(*args, **kwargs):
            if rec.depth:
                return real(*args, **kwargs)
            rec.depth += 1
            state = np.random.get_state() if op == "dropout" else None
            try:
                out = real(*args, **kwargs)
            finally:
                rec.depth -= 1
            if any(out is a for a in args):    # e.g. dropout(p=0) returns its input
                return out
            if op == "dropout":
                rec.record_dropout(sig, args, kwargs, out, state)
                return out
            rec.record(op, sig, args, kwargs, out)
            return out
        return wrapper

    try:
        for op, fname in OPS.items():
            setattr(ng.ops, fname, make_wrapper(op, originals[fname]))
        result = fn(*example_inputs)
    finally:
        for fname, real in originals.items():
            setattr(ng.ops, fname, real)

    outs = list(result) if isinstance(result, (tuple, list)) else [result]
    rec.ir["outputs"] = [rec.tensor_id(t) for t in outs]
    g = Graph(rec.ir, rec.values, [np.array(t.data) for t in outs])
    g.dropout_inputs = rec.dropout_inputs
    return g
