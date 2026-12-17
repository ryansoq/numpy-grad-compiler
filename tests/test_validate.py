"""validate(): every op is known, every input exists, every shape adds up."""

import copy
import unittest

import numpy as np

from numpy_grad_compiler import trace
from numpy_grad_compiler.validate import IRError, infer_shape, validate
from numpy_grad_compiler._ng import ng

Tensor = ng.Tensor


def small_ir():
    return {
        "version": 0,
        "inputs": [{"id": "x", "shape": [2, 4], "dtype": "float32"}],
        "params": [{"id": "W", "shape": [4, 3], "dtype": "float32"},
                   {"id": "b", "shape": [3], "dtype": "float32"}],
        "consts": [],
        "nodes": [
            {"id": "t1", "op": "matmul", "in": ["x", "W"], "shape": [2, 3]},
            {"id": "t2", "op": "add", "in": ["t1", "b"], "shape": [2, 3]},
            {"id": "t3", "op": "gelu", "in": ["t2"], "shape": [2, 3]},
        ],
        "outputs": ["t3"],
    }


class TestValidate(unittest.TestCase):
    def test_good_ir_passes(self):
        shapes = validate(small_ir())
        self.assertEqual(shapes["t3"], (2, 3))

    def assertBad(self, ir, words):
        with self.assertRaises(IRError) as cm:
            validate(ir)
        self.assertIn(words, str(cm.exception))

    def test_unknown_op(self):
        ir = small_ir()
        ir["nodes"][2]["op"] = "tanh"
        self.assertBad(ir, "unknown op 'tanh'")

    def test_wrong_shape(self):
        ir = small_ir()
        ir["nodes"][1]["shape"] = [2, 4]
        self.assertBad(ir, "t2")

    def test_matmul_inner_dims(self):
        ir = small_ir()
        ir["params"][0]["shape"] = [5, 3]
        self.assertBad(ir, "matmul")

    def test_undefined_input_and_use_before_def(self):
        ir = small_ir()
        ir["nodes"][1]["in"] = ["t3", "b"]
        self.assertBad(ir, "'t3' is not defined")

    def test_duplicate_id_and_missing_output(self):
        ir = small_ir()
        ir["nodes"][1]["id"] = "t1"
        self.assertBad(ir, "duplicate id 't1'")
        ir = small_ir()
        ir["outputs"] = ["t9"]
        self.assertBad(ir, "output 't9'")

    def test_arity(self):
        ir = small_ir()
        ir["nodes"][2]["in"] = ["t2", "t1"]
        self.assertBad(ir, "gelu takes 1")


class TestShapeRules(unittest.TestCase):
    """Expected shapes are the ones NumPy gives for the same op."""

    def check(self, op, in_shapes, attr=None, dtypes=None):
        got = infer_shape(op, [tuple(s) for s in in_shapes], attr or {}, dtypes)
        return got

    def test_rules_match_numpy(self):
        cases = [
            ("add", [(2, 1, 3), (4, 1)], {}, (2, 4, 3)),
            ("matmul", [(5, 2, 3), (3, 7)], {}, (5, 2, 7)),
            ("matmul", [(3,), (2, 3, 4)], {}, (2, 4)),
            ("matmul", [(2, 3), (3,)], {}, (2,)),
            ("sum", [(2, 3, 4)], {"axis": -1, "keepdims": False}, (2, 3)),
            ("mean", [(2, 3, 4)], {"axis": [0, 2], "keepdims": True}, (1, 3, 1)),
            ("sum", [(2, 3)], {"axis": None, "keepdims": False}, ()),
            ("transpose", [(2, 3, 4)], {"axes": [0, 2, 1]}, (2, 4, 3)),
            ("transpose", [(2, 3, 4)], {"axes": None}, (4, 3, 2)),
            ("reshape", [(2, 3, 4)], {"shape": [6, -1]}, (6, 4)),
            ("embedding", [(10, 8), (2, 5)], {}, (2, 5, 8)),
            ("masked_fill", [(2, 3, 3), (3, 3)], {"value": 0.0}, (2, 3, 3)),
            ("layer_norm", [(2, 3, 4), (4,)], {"eps": 1e-5}, (2, 3, 4)),
            ("cross_entropy", [(2, 3, 9), (2, 3)], {}, ()),
            ("softmax", [(2, 3)], {"axis": -1}, (2, 3)),
        ]
        for op, ins, attr, want in cases:
            with self.subTest(op=op, ins=ins):
                self.assertEqual(self.check(op, ins, attr), want)

    def test_bad_shapes_raise(self):
        bad = [
            ("add", [(2, 3), (4,)], {}),
            ("reshape", [(2, 3)], {"shape": [4, -1]}),
            ("layer_norm", [(2, 4), (3,)], {"eps": 1e-5}),
            ("cross_entropy", [(2, 9), (2, 1)], {}),
            ("transpose", [(2, 3)], {"axes": [0, 0]}),
        ]
        for op, ins, attr in bad:
            with self.subTest(op=op):
                with self.assertRaises(IRError):
                    self.check(op, ins, attr)

    def test_traced_ir_validates(self):
        prev = ng.set_default_dtype(np.float32)
        try:
            mha = ng.nn.MultiHeadAttention(16, 4)
            x = Tensor(np.random.default_rng(0).standard_normal((2, 5, 16)))
            g = trace(lambda x: ng.nn.LayerNorm(16)(mha(x)).softmax(), [x], params=mha)
            validate(copy.deepcopy(g.ir))
        finally:
            ng.set_default_dtype(prev)


if __name__ == "__main__":
    unittest.main()
