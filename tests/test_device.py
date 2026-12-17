"""The whole graph on the OpenCL device (device.DeviceGraph).

Accuracy rule for the GPU path (docs/design.md, "v0.1"): once matmul leaves
OpenBLAS the sums run in a different order, and eager float32 is itself
~1.65e-5 away from float64 on the nami-lm shape. So we check:
  1. |gpu - float64| <= |eager - float64|      (at least as accurate as eager)
  2. |gpu - eager| < 1e-5 * max|eager|        (relative)
With matmul left on the CPU the old rule holds: |gpu - eager| < 1e-5.
"""

import os
import re
import unittest
import warnings

import numpy as np

from numpy_grad_compiler import compile_graph, run, trace
from numpy_grad_compiler.device import (find_epilogues, gemm_kernel, pairwise_sum,
                                        transpose_kernel)
from numpy_grad_compiler.fuse import fuse
from numpy_grad_compiler.models import NAMI_SHAPE, nami_shaped
from numpy_grad_compiler.opencl import opencl_available
from numpy_grad_compiler._ng import ng

Tensor = ng.Tensor
TOL = 1e-5


def c_index_to_python(expr):
    """C integer index math -> Python (all values are non-negative)."""
    return expr.replace("/", "//")


class TestDeviceSource(unittest.TestCase):
    """Kernel text and planning, no device needed."""

    def test_transpose_index_math(self):
        for shape, axes in [((2, 3, 4), (0, 2, 1)), ((2, 3, 4, 5), (0, 2, 1, 3)),
                            ((3, 4), (1, 0))]:
            src = transpose_kernel(list(shape), list(axes), "t")
            expr = re.search(r"out\[gid\] = in0\[(.*)\];", src).group(1)
            a = np.arange(np.prod(shape)).reshape(shape)
            want = a.transpose(axes).ravel()
            got = [eval(c_index_to_python(expr), {"gid": g}) for g in range(a.size)]
            np.testing.assert_array_equal(got, want)

    def test_pairwise_sum_follows_numpy(self):
        """Interpret the generated C for a row and compare bits with np.sum."""
        rng = np.random.default_rng(0)
        for n in (5, 64, 128, 130, 200, 515):
            x = rng.standard_normal(n).astype(np.float32)
            got = run_pairwise_c(pairwise_sum(n, lambda j: f"x[{j}]", "s"), x)
            self.assertEqual(got, x.sum(), msg=f"n={n}")

    def test_nami_epilogues(self):
        model, ids = nami_shaped()
        g = trace(model, [ids], params=model)
        ir = fuse(g.ir)
        shapes = {n["id"]: n["shape"] for n in ir["nodes"]}
        shapes.update({d["id"]: d["shape"] for k in ("inputs", "params", "consts")
                       for d in ir[k]})
        epi = find_epilogues(ir, shapes)
        # per block: scores -> (scale, mask); attn out -> residual add;
        # SwiGLU gate -> silu * w1; w2 -> residual add.  Plus head -> gelu.
        self.assertEqual(len(epi), 4 * NAMI_SHAPE["num_layers"] + 1)
        ops = sorted({tuple(m["op"] for m in n["attr"]["body"]) if n["op"] == "fused"
                      else (n["op"],) for n in epi.values()})
        self.assertEqual(ops, [("add",), ("gelu",), ("mul", "masked_fill"), ("silu", "mul")])

    def test_gemm_source(self):
        node = {"id": "t3", "op": "fused", "in": ["t1", "b"], "shape": [4, 5, 6],
                "attr": {"body": [
                    {"id": "t2", "op": "add", "in": ["t1", "b"], "shape": [4, 5, 6]},
                    {"id": "t3", "op": "gelu", "in": ["t2"], "shape": [4, 5, 6]}]}}
        src = gemm_kernel([4, 5, 3], [3, 6], [4, 5, 6], "g",
                          epilogue=(node, "t1", [[4, 5, 6], [6]], ["float32", "float32"]))
        self.assertIn("reqd_work_group_size(16, 16, 1)", src)
        self.assertIn("A += (bt) * 15;", src)          # A is batched
        self.assertIn("B += 0;", src)                  # the weight is shared
        self.assertIn("in1[gid % 6]", src)             # bias read in the epilogue
        self.assertIn("gelu_f(v0)", src)
        self.assertNotIn("in0", src)                   # t1 is the accumulator, never loaded
        self.assertIn("double acc", gemm_kernel([5, 3], [3, 6], [5, 6], "g", acc="double"))


def run_pairwise_c(lines, x):
    """A tiny interpreter for exactly the C that pairwise_sum emits, in float32."""
    f = np.float32
    env = {"x": x, "r": [f(0)] * 8}
    py = []
    depth = 0
    for line in lines:
        s = line.strip()
        if s in ("{", "}"):
            continue
        s = s.rstrip(";")
        s = s.replace("float r[8]", "r = [f(0)] * 8").replace("0.0f", "f(0)")
        s = re.sub(r"^float (\w+)$", r"\1 = f(0)", s)
        s = re.sub(r"^float ", "", s)
        m = re.match(r"for \(int (\w) = (\d+); \w < (\d+); \w(\+\+| \+= 8)\)(.*)", s)
        if m:
            var, a, b, step, body = m.groups()
            step = 1 if step == "++" else 8     # the only two steps it emits
            py.append("    " * depth + f"for {var} in range({a}, {b}, {step}):")
            if body.strip():
                py.append("    " * (depth + 1) + body.strip().rstrip(";"))
            else:
                depth += 1
                continue
        else:
            m = re.match(r"for \(int k = 0; k < 8; k\+\+\) (.*)", s)
            if m:
                py.append("    " * depth + f"for k in range(8): {m.group(1)}")
            else:
                py.append("    " * depth + s)
        depth = 0
    exec("\n".join(py), {"f": f}, env)
    return env["s"]


@unittest.skipUnless(os.environ.get("NGC_TEST_OPENCL") == "1" and opencl_available(),
                     "set NGC_TEST_OPENCL=1 (and have pyopencl + a device) to run kernels")
class TestDeviceGraph(unittest.TestCase):
    def setUp(self):
        self.prev = ng.set_default_dtype(np.float32)
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        ng.set_default_dtype(self.prev)

    def randn(self, *shape):
        return self.rng.standard_normal(shape).astype(np.float32)

    def check(self, fn, inputs, params=None, n_host=0):
        g = trace(fn, [Tensor(x) if x.dtype.kind == "f" else x for x in inputs],
                  params=params)
        c = compile_graph(g, backend="opencl")
        self.assertIsNotNone(c.device, "graph was not planned on the device")
        self.assertEqual(c.device.n_host, n_host)
        new = [self.randn(*x.shape) if x.dtype.kind == "f" else x for x in inputs]
        with warnings.catch_warnings():
            warnings.simplefilter("error")         # no silent fallback
            got = c(*new)
        want = run(g.ir, g.values, new)
        for a, b in zip(got, want):
            self.assertEqual(a.shape, b.shape)
            np.testing.assert_allclose(a, b, rtol=TOL, atol=TOL)
        return c

    def test_matmul_shapes(self):
        W = Tensor(self.randn(20, 37), requires_grad=True)
        self.check(lambda x: x @ W, [self.randn(3, 17, 20)], {"W": W})     # shared weight
        self.check(lambda a, b: a @ b, [self.randn(2, 3, 5, 4), self.randn(2, 3, 4, 6)])
        self.check(lambda a, b: a @ b, [self.randn(2, 1, 5, 4), self.randn(3, 4, 6)])

    def test_epilogues(self):
        W = Tensor(self.randn(40, 24), requires_grad=True)
        b = Tensor(self.randn(24), requires_grad=True)
        c = self.check(lambda x, r: r + (x @ W + b).gelu(), [self.randn(33, 40), self.randn(33, 24)],
                       {"W": W, "b": b})
        self.assertEqual(c.device.n_epilogue, 1)

    def test_row_ops_and_layout(self):
        gamma = Tensor(self.randn(24), requires_grad=True)
        beta = Tensor(self.randn(24), requires_grad=True)
        self.check(lambda x: ng.ops.layer_norm(x, gamma), [self.randn(5, 7, 24)], {"g": gamma})
        self.check(lambda x: ng.ops.layer_norm(x, gamma, beta), [self.randn(5, 24)],
                   {"g": gamma, "b": beta})
        self.check(lambda x: (x * 3.0).softmax(axis=-1), [self.randn(6, 5, 70)])
        self.check(lambda x: x.reshape(4, 3, 10).transpose(0, 2, 1) + 1.0, [self.randn(12, 10)])

    def test_embedding(self):
        table = Tensor(self.randn(50, 8), requires_grad=True)
        ids = self.rng.integers(0, 50, size=(3, 7))
        c = self.check(lambda i: ng.ops.embedding(table, i) * 2.0, [ids], {"t": table})
        with self.assertRaises(IndexError):
            c(np.full((3, 7), 50))

    def test_unsupported_op_runs_on_host(self):
        self.check(lambda x: (x.exp().softmax(axis=0)) * 2.0, [self.randn(4, 6)], n_host=1)

    def test_nami_shaped_forward(self):
        model, ids = nami_shaped()
        g = trace(model, [ids], params=model)
        prev = ng.set_default_dtype(np.float64)
        try:
            y64 = model(ids).data
        finally:
            ng.set_default_dtype(np.float32)
        self.assertEqual(y64.dtype, np.float64)
        (eager,) = run(g.ir, g.values, [ids])
        eager_err = np.abs(eager - y64).max()

        c = compile_graph(g, backend="opencl")
        self.assertEqual((c.backend_name, c.n_fused, c.device.n_host), ("opencl", 8, 0))
        self.assertEqual(c.device.n_epilogue, 17)
        from numpy_grad_compiler.device import DeviceGraph
        for acc in ("float", "double"):
            with self.subTest(acc=acc):
                d = DeviceGraph(c.backend, c.ir, c.values, acc=acc)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    got = d(ids)[0]
                self.assertLessEqual(np.abs(got - y64).max(), eager_err)
                self.assertLess(np.abs(got - eager).max(), TOL * np.abs(eager).max())

        # matmul on the CPU (everything else on the device): the strict rule
        d = DeviceGraph(c.backend, c.ir, c.values, matmul="host")
        self.assertEqual(d.n_host, 39)
        self.assertLess(np.abs(d(ids)[0] - eager).max(), TOL)


if __name__ == "__main__":
    unittest.main()
