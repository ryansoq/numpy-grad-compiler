"""fuse(): chains of elementwise ops become one "fused" node."""

import copy
import unittest

from numpy_grad_compiler.fuse import fuse
from numpy_grad_compiler.validate import IRError, validate


def ir_of(nodes, outputs, inputs=None, params=None, consts=None):
    return {"version": 0,
            "inputs": inputs or [{"id": "x", "shape": [2, 4], "dtype": "float32"}],
            "params": params or [{"id": "W", "shape": [4, 3], "dtype": "float32"},
                                 {"id": "b", "shape": [3], "dtype": "float32"}],
            "consts": consts or [],
            "nodes": nodes, "outputs": outputs}


def n(i, op, ins, shape, **attr):
    d = {"id": i, "op": op, "in": ins, "shape": shape}
    if attr:
        d["attr"] = attr
    return d


class TestFuse(unittest.TestCase):
    def test_matmul_add_gelu(self):
        ir = ir_of([n("t1", "matmul", ["x", "W"], [2, 3]),
                    n("t2", "add", ["t1", "b"], [2, 3]),
                    n("t3", "gelu", ["t2"], [2, 3])], ["t3"])
        out = fuse(ir)
        self.assertEqual([m["op"] for m in out["nodes"]], ["matmul", "fused"])
        f = out["nodes"][1]
        self.assertEqual(f["id"], "t3")                 # consumers see the same id
        self.assertEqual(f["in"], ["t1", "b"])          # values coming from outside
        self.assertEqual([m["op"] for m in f["attr"]["body"]], ["add", "gelu"])
        validate(out)
        self.assertEqual(len(ir["nodes"]), 3)           # input IR not changed

    def test_intermediate_used_twice_is_not_fused(self):
        # t2 is needed by t3 and by t4, so it must be written out: no fusion t2->t3
        ir = ir_of([n("t1", "matmul", ["x", "W"], [2, 3]),
                    n("t2", "add", ["t1", "b"], [2, 3]),
                    n("t3", "gelu", ["t2"], [2, 3]),
                    n("t4", "mul", ["t3", "t2"], [2, 3])], ["t4"])
        out = fuse(ir)
        self.assertEqual([m["op"] for m in out["nodes"]], ["matmul", "add", "fused"])
        self.assertEqual([m["op"] for m in out["nodes"][2]["attr"]["body"]], ["gelu", "mul"])
        validate(out)

    def test_graph_output_is_not_swallowed(self):
        ir = ir_of([n("t1", "add", ["x", "x"], [2, 4]),
                    n("t2", "exp", ["t1"], [2, 4])], ["t1", "t2"])
        self.assertEqual([m["op"] for m in fuse(ir)["nodes"]], ["add", "exp"])

    def test_non_adjacent_chain_swiglu(self):
        # silu(x@W1) * (x@Wg): the mul comes after another matmul, still one chain
        params = [{"id": "W1", "shape": [4, 3], "dtype": "float32"},
                  {"id": "Wg", "shape": [4, 3], "dtype": "float32"}]
        ir = ir_of([n("t1", "matmul", ["x", "W1"], [2, 3]),
                    n("t2", "silu", ["t1"], [2, 3]),
                    n("t3", "matmul", ["x", "Wg"], [2, 3]),
                    n("t4", "mul", ["t2", "t3"], [2, 3])], ["t4"], params=params)
        out = fuse(ir)
        self.assertEqual([m["op"] for m in out["nodes"]], ["matmul", "matmul", "fused"])
        self.assertEqual(out["nodes"][2]["in"], ["t1", "t3"])
        validate(out)

    def test_shape_change_breaks_chain(self):
        # (2,4) + (3,2,4) broadcasts up: the result is bigger, so a new chain starts
        inputs = [{"id": "x", "shape": [2, 4], "dtype": "float32"},
                  {"id": "y", "shape": [3, 2, 4], "dtype": "float32"}]
        ir = ir_of([n("t1", "exp", ["x"], [2, 4]),
                    n("t2", "add", ["t1", "y"], [3, 2, 4]),
                    n("t3", "relu", ["t2"], [3, 2, 4])], ["t3"], inputs=inputs)
        out = fuse(ir)
        self.assertEqual([m["op"] for m in out["nodes"]], ["exp", "fused"])
        validate(out)

    def test_masked_fill_and_scalar_const(self):
        consts = [{"id": "c0", "shape": [], "dtype": "float32", "value": 0.5},
                  {"id": "c1", "shape": [4], "dtype": "bool", "value": [True] * 4}]
        ir = ir_of([n("t1", "mul", ["x", "c0"], [2, 4]),
                    n("t2", "masked_fill", ["t1", "c1"], [2, 4], value=-1e9),
                    n("t3", "softmax", ["t2"], [2, 4], axis=-1)], ["t3"], consts=consts)
        out = fuse(ir)
        self.assertEqual([m["op"] for m in out["nodes"]], ["fused", "softmax"])
        validate(out)

    def test_fused_body_is_validated(self):
        ir = fuse(ir_of([n("t1", "add", ["x", "x"], [2, 4]),
                         n("t2", "exp", ["t1"], [2, 4])], ["t2"]))
        bad = copy.deepcopy(ir)
        bad["nodes"][0]["attr"]["body"][1]["op"] = "softmax"
        with self.assertRaises(IRError):
            validate(bad)
        bad = copy.deepcopy(ir)
        bad["nodes"][0]["attr"]["body"][0]["in"] = ["W", "x"]   # W is not a fused input
        with self.assertRaises(IRError):
            validate(bad)


if __name__ == "__main__":
    unittest.main()
