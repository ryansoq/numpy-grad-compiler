"""fuse(): merge chains of elementwise ops into one "fused" node.

Why: in eager mode `gelu(x @ W + b)` writes the (x@W + b) array to memory and
reads it back for gelu, and gelu itself makes ~6 temporaries. Fused, each
element is loaded once, goes through add then gelu in registers, and is
written once. One kernel launch instead of many.

The rule (v0, kept simple on purpose): a chain is a list of elementwise
nodes n1 -> n2 -> ... where
  * each n_{k+1} takes n_k as one of its inputs,
  * n_k is used by nobody else (not by another node, not a graph output),
    so nothing outside the chain ever needs it written to memory,
  * every node in the chain has the same output shape.
Other inputs of chain nodes (a bias, a scalar, a mask) come from outside and
may broadcast. The members do not have to be next to each other in the node
list (SwiGLU: silu, then another matmul, then the mul).

A fused node looks like
  {"id": "t3", "op": "fused", "in": ["t1", "b"], "shape": [2, 3],
   "attr": {"body": [{"id": "t2", "op": "add",  "in": ["t1", "b"], "shape": [2, 3]},
                     {"id": "t3", "op": "gelu", "in": ["t2"],      "shape": [2, 3]}]}}
It keeps the id of the last member, so later nodes need no renaming.
"""

from __future__ import annotations

import copy

from .validate import IRError, check_node

ELEMENTWISE = {"add", "sub", "mul", "div", "neg", "pow_scalar", "exp", "log",
               "relu", "gelu", "silu", "sqrt", "masked_fill",
               # backward (autodiff.py, v1)
               "gelu_grad", "silu_grad", "relu_grad", "sqrt_grad", "pow_grad"}


def _use_counts(ir):
    uses = {}
    for node in ir["nodes"]:
        for i in node["in"]:
            uses[i] = uses.get(i, 0) + 1
    for o in ir["outputs"]:
        uses[o] = uses.get(o, 0) + 1
    return uses


def find_chains(ir):
    """Lists of node dicts, each a chain of 2+ elementwise ops to fuse."""
    uses = _use_counts(ir)
    chains = []
    open_tail = {}          # id of a chain's last node -> that chain (still growable)
    for node in ir["nodes"]:
        if node["op"] not in ELEMENTWISE:
            continue
        chain = None
        for i in node["in"]:
            c = open_tail.get(i)
            if c is not None and uses[i] == 1 and c[-1]["shape"] == node["shape"]:
                chain = c
                del open_tail[i]
                break
        if chain is None:
            chain = []
            chains.append(chain)
        chain.append(node)
        open_tail[node["id"]] = chain
    return [c for c in chains if len(c) >= 2]


def make_fused(chain):
    """One fused node for a chain. Its inputs: every value the chain reads
    that is not made inside it, in first-use order."""
    inside = {m["id"] for m in chain}
    ext = []
    for m in chain:
        for i in m["in"]:
            if i not in inside and i not in ext:
                ext.append(i)
    last = chain[-1]
    return {"id": last["id"], "op": "fused", "in": ext, "shape": list(last["shape"]),
            "attr": {"body": copy.deepcopy(chain)}}


def fuse(ir: dict) -> dict:
    """Return a new IR with each chain replaced by one fused node (placed
    where the chain's last node was). The input IR is not changed."""
    out = copy.deepcopy(ir)
    chains = find_chains(out)
    member_of = {m["id"]: c for c in chains for m in c}
    nodes = []
    for node in out["nodes"]:
        c = member_of.get(node["id"])
        if c is None:
            nodes.append(node)
        elif node is c[-1]:
            nodes.append(make_fused(c))
        # other members disappear into the fused node
    out["nodes"] = nodes
    return out


def check_fused(n, shapes, dtypes):
    """Validate a fused node: its body may read only the fused inputs and
    earlier body values, may use only elementwise ops, and ends in n's id."""
    where = n.get("id", "?")
    body = n.get("attr", {}).get("body") or []
    if not body:
        raise IRError(f"{where}: fused node has an empty body")
    for i in n["in"]:
        if i not in shapes:
            raise IRError(f"{where}: input {i!r} is not defined (before this node)")
    local_shapes = {i: shapes[i] for i in n["in"]}
    local_dtypes = {i: dtypes[i] for i in n["in"]}
    for m in body:
        if m["op"] not in ELEMENTWISE:
            raise IRError(f"{where}: {m['op']!r} is not elementwise, cannot be fused")
        check_node(m, local_shapes, local_dtypes)
        local_shapes[m["id"]] = tuple(m["shape"])
        local_dtypes[m["id"]] = local_dtypes[m["in"][0]]
    if body[-1]["id"] != where or tuple(body[-1]["shape"]) != tuple(n["shape"]):
        raise IRError(f"{where}: fused body must end in {where} with shape {n['shape']}")
