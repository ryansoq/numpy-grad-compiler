"""Acceptance: a nami-lm-shaped forward, fused vs eager, float32, diff < 1e-5."""

import unittest

import numpy as np

from numpy_grad_compiler import compile_graph, run, trace
from numpy_grad_compiler.models import NAMI_SHAPE, nami_shaped
from numpy_grad_compiler.validate import validate
from numpy_grad_compiler._ng import ng

TOL = 1e-5


class TestNamiShape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.ids = nami_shaped()
        prev = ng.set_default_dtype(np.float32)
        try:
            cls.g = trace(cls.model, [cls.ids], params=cls.model)
        finally:
            ng.set_default_dtype(prev)

    def test_ir_shape_and_validates(self):
        ir = self.g.ir
        validate(ir)
        B, T, V = NAMI_SHAPE["batch"], NAMI_SHAPE["max_seq_len"], NAMI_SHAPE["vocab_size"]
        self.assertEqual(ir["inputs"], [{"id": "x0", "shape": [B, T], "dtype": "int64"}])
        self.assertEqual(ir["nodes"][-1]["shape"], [B, T, V])
        self.assertIn("blocks.0.mha.Wq.W", [p["id"] for p in ir["params"]])
        self.assertEqual(ir["nodes"][0]["in"], ["token_emb.weight", "x0"])

    def test_fused_matches_eager(self):
        c = compile_graph(self.g, backend="numpy")
        # per block: (scores * scale) -> masked_fill, and silu -> mul in SwiGLU
        self.assertEqual(c.n_fused, 2 * NAMI_SHAPE["num_layers"])
        ids = np.random.default_rng(1).integers(0, NAMI_SHAPE["vocab_size"],
                                                size=self.ids.shape, dtype=np.int64)
        (want,) = run(self.g.ir, self.g.values, [ids])
        (got,) = c(ids)
        self.assertEqual(got.dtype, np.float32)
        self.assertLess(np.abs(got - want).max(), TOL)

    def test_eager_replay_equals_traced_output(self):
        (y,) = run(self.g.ir, self.g.values, [self.ids])
        np.testing.assert_array_equal(y, self.g.outputs[0])


if __name__ == "__main__":
    unittest.main()
