"""validate(): check an IR before anyone trusts it.

Three questions, in order:
  1. Is it well formed?   version 0, ids unique, each input defined before use.
  2. Is every op known?   only the op names in numpy-grad's ops.py (+ "fused").
  3. Do shapes add up?    we work out each node's shape from its inputs with
                          the same rules NumPy uses, and compare with the
                          "shape" written in the node.
No arrays are touched; this only reads the JSON.
"""

from __future__ import annotations

from .trace import OPS


class IRError(ValueError):
    pass


# how many inputs each op takes: (min, max)
ARITY = {op: (1, 1) for op in OPS}
ARITY.update({op: (2, 2) for op in ("add", "sub", "mul", "div", "matmul",
                                    "embedding", "masked_fill", "cross_entropy")})
ARITY["layer_norm"] = (2, 3)   # x, gamma[, beta]


# ---------------------------------------------------------------- shape rules
def broadcast(*shapes):
    """NumPy broadcasting: line shapes up on the right; each pair of sizes
    must be equal or one of them must be 1."""
    ndim = max(len(s) for s in shapes)
    out = []
    for i in range(-ndim, 0):
        sizes = {s[i] for s in shapes if len(s) >= -i} - {1}
        if len(sizes) > 1:
            raise IRError(f"cannot broadcast {' with '.join(map(str, shapes))}")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


def _axis(ax, ndim):
    if not -ndim <= ax < ndim:
        raise IRError(f"axis {ax} out of range for {ndim}-d")
    return ax % ndim


def _matmul(a, b):
    if not a or not b:
        raise IRError("matmul of a 0-d array")
    # a 1-D operand is promoted to a matrix, and the added axis removed after
    A = (1,) + a if len(a) == 1 else a
    B = b + (1,) if len(b) == 1 else b
    if A[-1] != B[-2]:
        raise IRError(f"matmul inner dims differ: {a} @ {b}")
    out = broadcast(A[:-2], B[:-2]) + (A[-2], B[-1])
    if len(a) == 1:
        out = out[:-2] + out[-1:]
    if len(b) == 1:
        out = out[:-1]
    return out


def _reduce(a, axis, keepdims):
    if axis is None:
        return tuple(1 for _ in a) if keepdims else ()
    axes = {_axis(ax, len(a)) for ax in ([axis] if isinstance(axis, int) else axis)}
    if keepdims:
        return tuple(1 if i in axes else n for i, n in enumerate(a))
    return tuple(n for i, n in enumerate(a) if i not in axes)


def _reshape(a, shape):
    size = 1
    for n in a:
        size *= n
    shape = list(shape)
    if shape.count(-1) > 1:
        raise IRError("reshape: more than one -1")
    known = 1
    for n in shape:
        if n != -1:
            known *= n
    if -1 in shape:
        if known == 0 or size % known:
            raise IRError(f"reshape {a} -> {shape}: sizes do not divide")
        shape[shape.index(-1)] = size // known
    elif known != size:
        raise IRError(f"reshape {a} -> {shape}: {size} elements vs {known}")
    return tuple(shape)


def _transpose(a, axes):
    if not axes:
        return tuple(reversed(a))
    axes = [_axis(ax, len(a)) for ax in axes]
    if sorted(axes) != list(range(len(a))):
        raise IRError(f"transpose axes {axes} are not a permutation of {len(a)} dims")
    return tuple(a[ax] for ax in axes)


def infer_shape(op, ins, attr, dtypes=None):
    """The output shape of `op` given its input shapes (tuples) and attributes."""
    a = ins[0]
    if op in ("add", "sub", "mul", "div"):
        return broadcast(ins[0], ins[1])
    if op in ("neg", "pow_scalar", "exp", "log", "relu", "gelu", "silu", "sqrt",
              "dropout"):
        return a
    if op == "softmax":
        _axis(attr.get("axis", -1), len(a))
        return a
    if op == "matmul":
        return _matmul(ins[0], ins[1])
    if op in ("sum", "mean"):
        return _reduce(a, attr.get("axis"), attr.get("keepdims", False))
    if op == "transpose":
        return _transpose(a, attr.get("axes"))
    if op == "reshape":
        return _reshape(a, attr["shape"])
    if op == "embedding":
        table, idx = ins
        if dtypes and not dtypes[1].startswith(("int", "uint")):
            raise IRError(f"embedding indices must be integers, got {dtypes[1]}")
        return idx + table[1:]
    if op == "masked_fill":
        if broadcast(a, ins[1]) != a:
            raise IRError(f"masked_fill: mask {ins[1]} does not broadcast to {a}")
        return a
    if op == "layer_norm":
        for p in ins[1:]:
            if p != a[-1:]:
                raise IRError(f"layer_norm: gamma/beta {p} must be ({a[-1]},)")
        return a
    if op == "cross_entropy":
        if ins[1] != a[:-1]:
            raise IRError(f"cross_entropy: targets {ins[1]} must be logits.shape[:-1] {a[:-1]}")
        return a[:-1] if attr.get("reduction", "mean") == "none" else ()
    raise IRError(f"unknown op {op!r}")


# ---------------------------------------------------------------- the checker
def validate(ir: dict) -> dict:
    """Raise IRError on the first problem. Returns {id: shape} for every value."""
    if ir.get("version") != 0:
        raise IRError(f"version must be 0, got {ir.get('version')!r}")
    shapes, dtypes = {}, {}

    def define(i, shape, dtype, where):
        if i in shapes:
            raise IRError(f"{where}: duplicate id {i!r}")
        shapes[i] = tuple(shape)
        dtypes[i] = dtype

    for key in ("inputs", "params", "consts"):
        for d in ir.get(key, []):
            define(d["id"], d["shape"], d["dtype"], key)

    for n in ir["nodes"]:
        check_node(n, shapes, dtypes)
        # every op's result has the dtype of its first input (embedding: the table)
        define(n["id"], n["shape"], dtypes[n["in"][0]], n["id"])

    for o in ir["outputs"]:
        if o not in shapes:
            raise IRError(f"output {o!r} is not defined")
    return shapes


def check_node(n, shapes, dtypes):
    """Check one node against the values defined so far."""
    where, op = n.get("id", "?"), n.get("op")
    if op == "fused":
        from .fuse import check_fused      # a fused node checks its own body
        return check_fused(n, shapes, dtypes)
    from .autodiff import BWD_ARITY, bwd_shape     # backward ops (v1)
    if op not in OPS and op not in BWD_ARITY:
        raise IRError(f"{where}: unknown op {op!r}")
    lo, hi = ARITY[op] if op in OPS else BWD_ARITY[op]
    if not lo <= len(n["in"]) <= hi:
        want = lo if lo == hi else f"{lo}-{hi}"
        raise IRError(f"{where}: {op} takes {want} inputs, got {len(n['in'])}")
    for i in n["in"]:
        if i not in shapes:
            raise IRError(f"{where}: input {i!r} is not defined (before this node)")
    try:
        if op in BWD_ARITY:
            got = bwd_shape(op, [shapes[i] for i in n["in"]], n.get("attr", {}))
        else:
            got = infer_shape(op, [shapes[i] for i in n["in"]], n.get("attr", {}),
                              [dtypes[i] for i in n["in"]])
    except IRError as e:
        raise IRError(f"{where}: {e}") from None
    if tuple(n["shape"]) != got:
        raise IRError(f"{where}: {op} gives shape {list(got)}, node says {n['shape']}")
