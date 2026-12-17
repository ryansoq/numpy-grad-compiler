"""trace(): run a function once in eager mode and write down every op as IR."""

import json
import unittest

import numpy as np

from numpy_grad_compiler import trace
from numpy_grad_compiler._ng import ng

Tensor = ng.Tensor


class TestTrace(unittest.TestCase):
    def setUp(self):
        self.prev = ng.set_default_dtype(np.float32)
        rng = np.random.default_rng(0)
        self.W = Tensor(rng.standard_normal((4, 3)), requires_grad=True)
        self.b = Tensor(rng.standard_normal(3), requires_grad=True)
        self.x = rng.standard_normal((2, 4)).astype(np.float32)

    def tearDown(self):
        ng.set_default_dtype(self.prev)

    def test_matmul_add_gelu(self):
        g = trace(lambda x: (x @ self.W + self.b).gelu(), [Tensor(self.x)],
                  params={"W": self.W, "b": self.b})
        ir = g.ir
        self.assertEqual(ir["version"], 0)
        self.assertEqual(ir["inputs"], [{"id": "x0", "shape": [2, 4], "dtype": "float32"}])
        self.assertEqual([p["id"] for p in ir["params"]], ["W", "b"])
        self.assertEqual([(n["op"], n["in"], n["shape"]) for n in ir["nodes"]], [
            ("matmul", ["x0", "W"], [2, 3]),
            ("add", ["t1", "b"], [2, 3]),
            ("gelu", ["t2"], [2, 3]),
        ])
        self.assertEqual(ir["outputs"], ["t3"])
        # the eager result is kept, so callers can compare against it
        want = (Tensor(self.x) @ self.W + self.b).gelu().data
        np.testing.assert_array_equal(g.outputs[0], want)
        # parameter values live next to the IR (not inside the JSON)
        np.testing.assert_array_equal(g.values["W"], self.W.data)

    def test_attrs_and_unnamed_params(self):
        g = trace(lambda x: x.sum(axis=-1, keepdims=True) * self.W.sum()
                  , [Tensor(self.x)])
        ops = [(n["op"], n.get("attr")) for n in g.ir["nodes"]]
        self.assertEqual(ops, [("sum", {"axis": -1, "keepdims": True}),
                               ("sum", {"axis": None, "keepdims": False}),
                               ("mul", None)])
        self.assertEqual(g.ir["params"][0]["id"], "p0")   # no name given

    def test_python_scalar_becomes_const(self):
        g = trace(lambda x: x * 0.5, [Tensor(self.x)])
        (c,) = g.ir["consts"]
        self.assertEqual(c["value"], 0.5)
        self.assertEqual(g.ir["nodes"][0]["in"], ["x0", c["id"]])

    def test_array_inputs_embedding_and_mask(self):
        table = Tensor(np.arange(12.0).reshape(6, 2), requires_grad=True)
        ids = np.array([[1, 5, 0]], dtype=np.int64)
        mask = np.array([True, False])

        def f(ids):
            from numpy_grad.ops import embedding
            return embedding(table, ids).masked_fill(mask, -1e9)

        g = trace(f, [ids], params={"E": table})
        self.assertEqual(g.ir["inputs"], [{"id": "x0", "shape": [1, 3], "dtype": "int64"}])
        n1, n2 = g.ir["nodes"]
        self.assertEqual((n1["op"], n1["in"], n1["shape"]), ("embedding", ["E", "x0"], [1, 3, 2]))
        self.assertEqual(n2["op"], "masked_fill")
        self.assertEqual(n2["attr"], {"value": -1e9})
        mask_const = [c for c in g.ir["consts"] if c["id"] == n2["in"][1]][0]
        self.assertEqual(mask_const["dtype"], "bool")
        self.assertEqual(mask_const["value"], [True, False])

    def test_module_params_get_names(self):
        lin = ng.nn.Linear(4, 3)
        g = trace(lambda x: lin(x), [Tensor(self.x)], params=lin)
        self.assertEqual([p["id"] for p in g.ir["params"]], ["W", "b"])

    def test_ops_are_restored_and_eager_unchanged(self):
        before = ng.ops.add
        trace(lambda x: x + x, [Tensor(self.x)])
        self.assertIs(ng.ops.add, before)

    def test_save_load_json(self):
        import os
        import tempfile
        g = trace(lambda x: (x @ self.W).relu(), [Tensor(self.x)], params={"W": self.W})
        path = os.path.join(tempfile.mkdtemp(), "g.ir.json")
        g.save(path)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(json.loads(text), g.ir)
        # one node per line, so a human can read it
        self.assertIn('{"id": "t1", "op": "matmul"', text)


if __name__ == "__main__":
    unittest.main()
