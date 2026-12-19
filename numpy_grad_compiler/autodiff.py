"""backward(): reverse-mode autodiff over the forward IR (v1).

trace() records only the forward. Here we write the backward as more IR nodes,
appended after the forward ones, so the training step is one graph that the
backends can plan and fuse like any other:

    ir_train = backward(ir, loss="t119", wrt=[param ids])
    ir_train["outputs"] == [loss, grad of wrt[0], grad of wrt[1], ...]

The rules are numpy-grad's own `_backward` closures (numpy_grad/ops.py), one by
one, and the gradients are accumulated in the order numpy-grad accumulates them
(its Tensor._topo walk, reversed). Every backward node has a NumPy reference
(`REF` below) that is the same NumPy expression as the closure, in the same
order, so running the graph on the CPU (`run_reference`) gives the gradients
numpy-grad's `loss.backward()` gives, bit for bit.

Backward ops (besides forward ops reused as they are: add, neg, mul, div,
pow_scalar, transpose, reshape, masked_fill):

  unbroadcast(g)               attr shape: numpy-grad's _unbroadcast (sum away
                               broadcast axes; leading axes one at a time)
  broadcast(g)                 attr shape, axis, keepdims, n: the sum/mean
                               backward (expand the reduced axes, broadcast,
                               copy, divide by n for mean)
  matmul_nt(g, b)              g @ swapaxes(b, -1, -2)      (d of the left operand)
  matmul_tn(a, g)              swapaxes(a, -1, -2) @ g      (d of the right operand)
  gelu_grad(g, x)  silu_grad(g, x)  relu_grad(g, x)  sqrt_grad(g, s)
  pow_grad(g, x)               attr p
  softmax_grad(g, s)           attr axis: s * (g - sum(g * s))
  layer_norm_grad(g, x, gamma) attr eps: d of x
  layer_norm_dgamma(g, x)      attr eps, shape: d of gamma (already reduced)
  embedding_grad(g, idx)       attr rows: zeros, then np.add.at
  cross_entropy_grad(logits, targets, g)   attr reduction
Elementwise ones (gelu_grad, silu_grad, relu_grad, sqrt_grad, pow_grad) fuse
like forward elementwise ops.

Only values that depend on a `wrt` id get a gradient (numpy-grad also computes
gradients of constants and throws them away; that does not change any bits).
dropout (p > 0): trace() records it as mul(x, keep) with `keep` an extra graph
input (role "dropout_mask"; trace.dropout_masks draws it the way numpy-grad
does), so its backward is mul's: g * keep, numpy-grad's closure. A raw
dropout node with p > 0 (no mask) is refused.
"""

from __future__ import annotations

import copy

import numpy as np

from ._ng import ng

_unbroadcast = ng.tensor._unbroadcast

# ------------------------------------------------------------------ op table
# op -> (min inputs, max inputs)
BWD_ARITY = {
    "unbroadcast": (1, 1), "broadcast": (1, 1),
    "matmul_nt": (2, 2), "matmul_tn": (2, 2),
    "gelu_grad": (2, 2), "silu_grad": (2, 2), "relu_grad": (2, 2),
    "sqrt_grad": (2, 2), "pow_grad": (2, 2),
    "softmax_grad": (2, 2), "layer_norm_grad": (3, 3), "layer_norm_dgamma": (2, 2),
    "embedding_grad": (2, 2), "cross_entropy_grad": (3, 3),
}
BWD_ELEMENTWISE = {"gelu_grad", "silu_grad", "relu_grad", "sqrt_grad", "pow_grad"}


def bwd_shape(op, ins, attr):
    """Output shape of a backward op (for validate)."""
    from .validate import IRError, broadcast
    a = ins[0]
    if op in ("unbroadcast", "broadcast", "layer_norm_dgamma"):
        return tuple(attr["shape"])
    if op == "matmul_nt":
        g, b = ins
        if len(g) < 2 or len(b) < 2 or g[-1] != b[-1]:
            raise IRError(f"matmul_nt: {g} @ {b}^T")
        return broadcast(g[:-2], b[:-2]) + (g[-2], b[-2])
    if op == "matmul_tn":
        x, g = ins
        if len(x) < 2 or len(g) < 2 or x[-2] != g[-2]:
            raise IRError(f"matmul_tn: {x}^T @ {g}")
        return broadcast(x[:-2], g[:-2]) + (x[-1], g[-1])
    if op in BWD_ELEMENTWISE or op in ("softmax_grad", "layer_norm_grad"):
        if ins[1] != a:
            raise IRError(f"{op}: shapes {ins[0]} and {ins[1]} differ")
        return a
    if op == "embedding_grad":
        return (attr["rows"],) + a[len(ins[1]):]
    if op == "cross_entropy_grad":
        return ins[0]
    raise IRError(f"unknown op {op!r}")


# ------------------------------------------------------------------ NumPy references
# Each is the expression of the matching numpy-grad closure, in the same order.
def _gelu_grad(g, x):
    c = float(np.sqrt(2.0 / np.pi))
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    d_inner = c * (1.0 + 0.134145 * x ** 2)
    d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * d_inner
    return g * d


def _silu_grad(g, a):
    x = np.clip(a, -20, 20)
    sig = 1.0 / (1.0 + np.exp(-x))
    return g * (sig + a * sig * (1.0 - sig))


def _broadcast(g, shape, axis, keepdims, n):
    if axis is not None and not keepdims:
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        for ax in sorted([ax % len(shape) for ax in axes]):
            g = np.expand_dims(g, axis=ax)
    out = np.broadcast_to(g, tuple(shape)).copy()
    return out / n if n is not None else out


def _ln_xhat(x, eps):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + eps)
    return xc * rstd, rstd


def _layer_norm_grad(g, x, gamma, eps):
    xhat, rstd = _ln_xhat(x, eps)
    dxhat = g * gamma
    return rstd * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                   - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))


def _layer_norm_dgamma(g, x, eps, shape):
    xhat, _ = _ln_xhat(x, eps)
    return _unbroadcast(g * xhat, tuple(shape))


def _softmax_grad(g, s, axis):
    sum_term = (g * s).sum(axis=axis, keepdims=True)
    return s * (g - sum_term)


def _embedding_grad(g, idx, rows):
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros((rows,) + g.shape[idx.ndim:], dtype=g.dtype)
    np.add.at(out, idx, g)
    return out


def _cross_entropy_grad(logits, targets, gout, reduction):
    targets = np.asarray(targets, dtype=np.int64)
    flat = logits.reshape(-1, logits.shape[-1])
    ft = targets.reshape(-1)
    N = flat.shape[0]
    shifted = flat - flat.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    g = np.exp(log_probs)                    # probs (numpy-grad copies them; same bits)
    g[np.arange(N), ft] -= 1.0
    if reduction == "none":
        g = g * np.asarray(gout).reshape(N, 1)
    else:
        g = g / N * gout
    return g.reshape(logits.shape)


REF = {
    "unbroadcast": lambda env, n, a: _unbroadcast(env[a[0]], tuple(n["attr"]["shape"])),
    "broadcast": lambda env, n, a: _broadcast(env[a[0]], n["attr"]["shape"],
                                              n["attr"].get("axis"),
                                              n["attr"].get("keepdims", False),
                                              n["attr"].get("n")),
    "matmul_nt": lambda env, n, a: env[a[0]] @ np.swapaxes(env[a[1]], -1, -2),
    "matmul_tn": lambda env, n, a: np.swapaxes(env[a[0]], -1, -2) @ env[a[1]],
    "gelu_grad": lambda env, n, a: _gelu_grad(env[a[0]], env[a[1]]),
    "silu_grad": lambda env, n, a: _silu_grad(env[a[0]], env[a[1]]),
    "relu_grad": lambda env, n, a: env[a[0]] * (env[a[1]] > 0),
    "sqrt_grad": lambda env, n, a: env[a[0]] * 0.5 / env[a[1]],
    "pow_grad": lambda env, n, a: (env[a[0]] * n["attr"]["p"]
                                   * env[a[1]] ** (n["attr"]["p"] - 1)),
    "softmax_grad": lambda env, n, a: _softmax_grad(env[a[0]], env[a[1]],
                                                    n["attr"].get("axis", -1)),
    "layer_norm_grad": lambda env, n, a: _layer_norm_grad(env[a[0]], env[a[1]], env[a[2]],
                                                          n["attr"]["eps"]),
    "layer_norm_dgamma": lambda env, n, a: _layer_norm_dgamma(env[a[0]], env[a[1]],
                                                              n["attr"]["eps"],
                                                              n["attr"]["shape"]),
    "embedding_grad": lambda env, n, a: _embedding_grad(env[a[0]], env[a[1]],
                                                        n["attr"]["rows"]),
    "cross_entropy_grad": lambda env, n, a: _cross_entropy_grad(
        env[a[0]], env[a[1]], env[a[2]], n["attr"].get("reduction", "mean")),
}


# ------------------------------------------------------------------ graph walk
def tensor_parents(node):
    """The inputs numpy-grad keeps as Tensor parents (arrays like indices,
    masks and targets are not parents)."""
    op, ins = node["op"], node["in"]
    if op in ("embedding", "cross_entropy", "masked_fill", "dropout"):
        return ins[:1]
    return list(ins)


def numpy_grad_topo(ir, root):
    """Ids in the order numpy-grad's Tensor._topo visits them (parents first):
    the same iterative depth-first search, over the IR."""
    by_id = {n["id"]: n for n in ir["nodes"]}
    topo, visited = [], set()
    stack = [(root, False)]
    while stack:
        t, done = stack.pop()
        if done:
            topo.append(t)
            continue
        if t in visited:
            continue
        visited.add(t)
        stack.append((t, True))
        parents = tensor_parents(by_id[t]) if t in by_id else []
        for p in reversed(parents):
            if p not in visited:
                stack.append((p, False))
    return topo


class _Builder:
    def __init__(self, ir):
        self.ir = ir
        self.shapes = {d["id"]: tuple(d["shape"]) for k in ("inputs", "params", "consts")
                       for d in ir[k]}
        for n in ir["nodes"]:
            self.shapes[n["id"]] = tuple(n["shape"])
        self.nodes = []
        self.k = 0
        self.consts = {}

    def const(self, value):
        key = float(value)
        if key not in self.consts:
            cid = f"gc{len(self.consts)}"
            dt = self.ir.get("dtype", "float32")
            self.ir["consts"].append({"id": cid, "shape": [], "dtype": dt, "value": key})
            self.consts[key] = cid
            self.shapes[cid] = ()
        return self.consts[key]

    def emit(self, op, ins, shape, attr=None, of=None):
        self.k += 1
        nid = f"g{self.k}"
        node = {"id": nid, "op": op, "in": list(ins), "shape": list(shape)}
        if attr:
            node["attr"] = attr
        if of is not None:
            node["grad_of"] = of            # which value this is a gradient for (readability)
        self.nodes.append(node)
        self.shapes[nid] = tuple(shape)
        return nid

    def unb(self, g, target, of):
        """numpy-grad's _accum calls _unbroadcast on every gradient."""
        if self.shapes[g] == self.shapes[target]:
            return g
        return self.emit("unbroadcast", [g], self.shapes[target],
                         {"shape": list(self.shapes[target])}, of=target)


def _rules(b, node, g):
    """[(parent id, gradient id)] for one node, in the order numpy-grad's
    closure calls _accum (the gradient already unbroadcast to the parent)."""
    op, ins, sh = node["op"], node["in"], b.shapes
    a = ins[0]
    attr = node.get("attr", {})
    out = []

    def acc(p, gid):
        out.append((p, b.unb(gid, p, p)))

    if op == "add":
        acc(ins[0], g); acc(ins[1], g)
    elif op == "sub":
        acc(ins[0], g)
        acc(ins[1], b.emit("neg", [g], sh[g], of=ins[1]))
    elif op == "mul":
        acc(ins[0], b.emit("mul", [g, ins[1]], sh[node["id"]], of=ins[0]))
        acc(ins[1], b.emit("mul", [g, ins[0]], sh[node["id"]], of=ins[1]))
    elif op == "div":
        acc(ins[0], b.emit("div", [g, ins[1]], sh[node["id"]], of=ins[0]))
        ng_ = b.emit("neg", [g], sh[g])
        t = b.emit("mul", [ng_, ins[0]], sh[node["id"]])
        sq = b.emit("pow_scalar", [ins[1]], sh[ins[1]], {"p": 2})
        acc(ins[1], b.emit("div", [t, sq], sh[node["id"]], of=ins[1]))
    elif op == "neg":
        acc(a, b.emit("neg", [g], sh[g], of=a))
    elif op == "pow_scalar":
        acc(a, b.emit("pow_grad", [g, a], sh[a], {"p": attr["p"]}, of=a))
    elif op == "matmul":
        if len(sh[ins[0]]) < 2 or len(sh[ins[1]]) < 2:
            raise NotImplementedError("backward of a matmul with a 1-D operand")
        A, B = ins
        acc(A, b.emit("matmul_nt", [g, B], bwd_shape("matmul_nt", [sh[g], sh[B]], {}), of=A))
        acc(B, b.emit("matmul_tn", [A, g], bwd_shape("matmul_tn", [sh[A], sh[g]], {}), of=B))
    elif op in ("sum", "mean"):
        axis = attr.get("axis")
        n = None
        if op == "mean":
            n = (int(np.prod(sh[a])) if axis is None else
                 int(np.prod([sh[a][x] for x in ((axis,) if isinstance(axis, int) else axis)])))
        acc(a, b.emit("broadcast", [g], sh[a], {"shape": list(sh[a]), "axis": axis,
                                                "keepdims": attr.get("keepdims", False),
                                                "n": n}, of=a))
    elif op == "exp":
        acc(a, b.emit("mul", [g, node["id"]], sh[a], of=a))
    elif op == "log":
        acc(a, b.emit("div", [g, a], sh[a], of=a))
    elif op == "relu":
        acc(a, b.emit("relu_grad", [g, a], sh[a], of=a))
    elif op == "transpose":
        nd = len(sh[a])
        axes = attr.get("axes")
        inv = (list(np.argsort([x % nd for x in axes])) if axes
               else list(range(nd))[::-1])
        acc(a, b.emit("transpose", [g], sh[a], {"axes": [int(x) for x in inv]}, of=a))
    elif op == "reshape":
        acc(a, b.emit("reshape", [g], sh[a], {"shape": list(sh[a])}, of=a))
    elif op == "sqrt":
        acc(a, b.emit("sqrt_grad", [g, node["id"]], sh[a], of=a))
    elif op == "gelu":
        acc(a, b.emit("gelu_grad", [g, a], sh[a], of=a))
    elif op == "silu":
        acc(a, b.emit("silu_grad", [g, a], sh[a], of=a))
    elif op == "softmax":
        acc(a, b.emit("softmax_grad", [g, node["id"]], sh[a], {"axis": attr.get("axis", -1)},
                      of=a))
    elif op == "embedding":
        acc(a, b.emit("embedding_grad", [g, ins[1]], sh[a], {"rows": sh[a][0]}, of=a))
    elif op == "cross_entropy":
        acc(a, b.emit("cross_entropy_grad", [a, ins[1], g], sh[a],
                      {"reduction": attr.get("reduction", "mean")}, of=a))
    elif op == "masked_fill":
        acc(a, b.emit("masked_fill", [g, ins[1]], sh[a], {"value": 0.0}, of=a))
    elif op == "layer_norm":
        x, gamma = ins[0], ins[1]
        eps = attr.get("eps", 1e-5)
        acc(x, b.emit("layer_norm_grad", [g, x, gamma], sh[x], {"eps": eps}, of=x))
        acc(gamma, b.emit("layer_norm_dgamma", [g, x], sh[gamma],
                          {"eps": eps, "shape": list(sh[gamma])}, of=gamma))
        if len(ins) == 3:
            acc(ins[2], g)
    elif op == "dropout":
        if attr.get("p", 0.0) == 0.0:
            acc(a, g)
        else:
            raise NotImplementedError("backward of dropout with p > 0")
    else:
        raise NotImplementedError(f"no backward rule for {op!r}")
    return out


def backward(ir, loss=None, wrt=None):
    """A new IR: the forward nodes, then the backward nodes.

    loss: id of a scalar value (default: the first output).
    wrt:  ids to differentiate with respect to (default: every param).
    Outputs: [loss] + [d loss / d w for w in wrt]. The input IR is not changed."""
    out = copy.deepcopy(ir)
    loss = loss or ir["outputs"][0]
    wrt = list(wrt) if wrt is not None else [p["id"] for p in ir["params"]]
    by_id = {n["id"]: n for n in out["nodes"]}
    b = _Builder(out)
    if b.shapes[loss] != ():
        raise ValueError(f"loss {loss} must be a scalar, has shape {list(b.shapes[loss])}")

    # which values depend on something in wrt (only those need a gradient)
    needs = set(wrt)
    for n in out["nodes"]:
        if any(i in needs for i in tensor_parents(n)):
            needs.add(n["id"])
    missing = [w for w in wrt if w not in needs]
    if loss not in needs:
        raise ValueError(f"loss {loss} does not depend on {wrt}")

    grad = {loss: b.const(1.0)}            # np.ones_like(loss)
    for t in reversed(numpy_grad_topo(out, loss)):
        node = by_id.get(t)
        if node is None or t not in grad:
            continue
        for p, gp in _rules(b, node, grad[t]):
            if p not in needs:
                continue
            if p not in grad:
                grad[p] = gp
            else:                            # t.grad = t.grad + g
                grad[p] = b.emit("add", [grad[p], gp], b.shapes[p], of=p)
    for w in wrt:
        if w not in grad:
            raise ValueError(f"{w} gets no gradient from {loss}"
                             + (" (it does not reach the loss)" if w in missing else ""))
    # drop backward nodes no output needs (gradients of values off the path)
    keep = {grad[w] for w in wrt}
    for n in reversed(b.nodes):
        if n["id"] in keep:
            keep.update(n["in"])
    out["nodes"] = out["nodes"] + [n for n in b.nodes if n["id"] in keep]
    out["outputs"] = [loss] + [grad[w] for w in wrt]
    out["grads"] = {w: grad[w] for w in wrt}
    return out


# ------------------------------------------------------------------ CPU reference
def with_consts(ir, values):
    """values plus the small consts written inline in the IR (backward adds gc0 = 1.0)."""
    out = dict(values)
    for c in ir["consts"]:
        if c["id"] not in out and "value" in c:
            out[c["id"]] = np.array(c["value"], dtype=c["dtype"])
    return out


def run_reference(ir, values, inputs, outputs=None):
    """Run a training IR on the CPU: forward nodes with numpy-grad's ops
    (runtime.eager_node), backward nodes with REF. Returns the outputs
    (or the given ids)."""
    from .runtime import _default_dtype, _env
    with _default_dtype(ir):
        env = _env(ir, with_consts(ir, values), inputs)
        for node in ir["nodes"]:
            env[node["id"]] = run_node(node, env)
        return [env[o] for o in (outputs or ir["outputs"])]


def run_node(node, env):
    from .runtime import eager_node
    op = node["op"]
    if op == "fused":
        local = {i: env[i] for i in node["in"]}
        for m in node["attr"]["body"]:
            local[m["id"]] = run_node(m, local)
        return local[node["id"]]
    if op in REF:
        r = REF[op](env, node, node["in"])
        return np.asarray(r, dtype=ng.get_default_dtype())
    return eager_node(node, env)
