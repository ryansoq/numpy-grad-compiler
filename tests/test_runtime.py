"""Running the IR: eager (node by node with numpy-grad's own ops) and fused."""

import os
import unittest
import warnings

import numpy as np

from numpy_grad_compiler import compile_graph, trace
from numpy_grad_compiler.autodiff import BWD_ELEMENTWISE
from numpy_grad_compiler.fuse import ELEMENTWISE
from numpy_grad_compiler.opencl import opencl_available, opencl_source
from numpy_grad_compiler.runtime import run
from numpy_grad_compiler._ng import ng

Tensor = ng.Tensor
TOL = 1e-5


class F32(unittest.TestCase):
    def setUp(self):
        self.prev = ng.set_default_dtype(np.float32)
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        ng.set_default_dtype(self.prev)

    def randn(self, *shape):
        return self.rng.standard_normal(shape).astype(np.float32)


class TestEagerInterpreter(F32):
    def test_replays_trace_exactly(self):
        W = Tensor(self.randn(4, 3), requires_grad=True)
        b = Tensor(self.randn(3), requires_grad=True)
        x = Tensor(self.randn(2, 4))
        g = trace(lambda x: ((x @ W + b).gelu() * 0.5).softmax(), [x],
                  params={"W": W, "b": b})
        (y,) = run(g.ir, g.values, [x.data])
        np.testing.assert_array_equal(y, g.outputs[0])

    def test_new_inputs_give_new_answers(self):
        W = Tensor(self.randn(4, 3), requires_grad=True)
        g = trace(lambda x: (x @ W).relu(), [Tensor(self.randn(2, 4))], params={"W": W})
        x2 = self.randn(2, 4)
        (y,) = run(g.ir, g.values, [x2])
        np.testing.assert_array_equal(y, (Tensor(x2) @ W).relu().data)


class TestFusedNumpy(F32):
    def compiled(self, fn, inputs, params=None, backend="numpy"):
        g = trace(fn, inputs, params=params)
        return g, compile_graph(g, backend=backend)

    def test_matmul_add_gelu(self):
        W = Tensor(self.randn(64, 32), requires_grad=True)
        b = Tensor(self.randn(32), requires_grad=True)
        g, c = self.compiled(lambda x: (x @ W + b).gelu(), [Tensor(self.randn(16, 64))],
                             {"W": W, "b": b})
        self.assertEqual(c.n_fused, 1)
        self.assertEqual(c.backend_name, "numpy")
        x = self.randn(16, 64)
        (y,) = c(x)
        (want,) = run(g.ir, g.values, [x])
        self.assertLess(np.abs(y - want).max(), TOL)
        self.assertEqual(y.dtype, np.float32)

    def test_every_elementwise_op_fused(self):
        self.check_every_elementwise_op(backend="numpy")

    def check_every_elementwise_op(self, backend):
        """Each elementwise op, as the 2nd link of a chain, matches eager."""
        mask = self.rng.random((5, 7)) > 0.5
        bodies = {
            "add": lambda t, y: t + y, "sub": lambda t, y: t - y,
            "mul": lambda t, y: t * y, "div": lambda t, y: t / (y * y + 1.0),
            "neg": lambda t, y: -t, "pow_scalar": lambda t, y: t ** 3,
            "exp": lambda t, y: t.exp(), "log": lambda t, y: (t * t).log(),
            "relu": lambda t, y: t.relu(), "gelu": lambda t, y: t.gelu(),
            "silu": lambda t, y: t.silu(), "sqrt": lambda t, y: (t * t).sqrt(),
            "masked_fill": lambda t, y: t.masked_fill(mask, -1e9),
        }
        self.assertEqual(set(bodies), ELEMENTWISE - BWD_ELEMENTWISE)   # backward ops: test_autodiff
        for op, body in bodies.items():
            with self.subTest(op=op):
                x, y = Tensor(self.randn(5, 7)), Tensor(self.randn(7))   # y broadcasts
                g = trace(lambda x, y: body(x * 1.5, y), [x, y])
                c = compile_graph(g, backend=backend)
                self.assertEqual(c.backend_name, backend)
                self.assertGreaterEqual(c.n_fused, 1)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")    # no silent fallback to eager
                    got = c(x.data, y.data)[0]
                np.testing.assert_allclose(got, g.outputs[0], rtol=TOL, atol=TOL)

    def test_chunks_give_the_same_bits(self):
        """The NumPy backend works on a few rows at a time (to stay in cache);
        every op is elementwise, so the answer must not change at all."""
        from numpy_grad_compiler.runtime import NumpyBackend
        b = Tensor(self.randn(1, 6))
        g, c = self.compiled(lambda x, m: (x + b).gelu() * m, [Tensor(self.randn(9, 5, 6)),
                                                              Tensor(self.randn(5, 1))])
        x, m = self.randn(9, 5, 6), self.randn(5, 1)
        whole = c(x, m)[0]
        c.backend = NumpyBackend(chunk_elems=60)      # 2 rows of 30 per chunk -> 5 chunks
        np.testing.assert_array_equal(c(x, m)[0], whole)
        np.testing.assert_allclose(whole, run(g.ir, g.values, [x, m])[0], rtol=TOL, atol=TOL)

    def test_eager_backend_does_not_fuse(self):
        g, c = self.compiled(lambda x: (x + x).exp(), [Tensor(self.randn(3))],
                             backend="eager")
        self.assertEqual(c.n_fused, 0)
        x = self.randn(3)
        np.testing.assert_array_equal(c(x)[0], (Tensor(x) + Tensor(x)).exp().data)


class TestFallback(F32):
    def test_opencl_missing_falls_back_to_numpy(self):
        if opencl_available():
            self.skipTest("OpenCL is available here")
        g = trace(lambda x: (x + x).exp(), [Tensor(self.randn(3))])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = compile_graph(g, backend="opencl")
        self.assertEqual(c.backend_name, "numpy")
        self.assertTrue(any("OpenCL" in str(m.message) for m in w))
        np.testing.assert_allclose(c(self.randn(3) * 0 + 1)[0], np.exp(np.float32(2)), rtol=TOL)

    def test_kernel_failure_runs_the_body_eagerly(self):
        class Broken:
            name = "broken"

            def run_fused(self, node, arrays):
                raise RuntimeError("kernel exploded")

        g = trace(lambda x: (x + x).exp(), [Tensor(self.randn(3))])
        c = compile_graph(g, backend="numpy")
        c.backend = Broken()  # pyright: ignore[reportAttributeAccessIssue]
        x = self.randn(3)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            (y,) = c(x)
        np.testing.assert_array_equal(y, (Tensor(x) + Tensor(x)).exp().data)
        self.assertTrue(any("kernel exploded" in str(m.message) for m in w))


class TestOpenCLSource(unittest.TestCase):
    """The kernel text can be checked without any OpenCL device."""

    def node(self):
        return {"id": "t3", "op": "fused", "in": ["t1", "b"], "shape": [2, 3],
                "attr": {"body": [
                    {"id": "t2", "op": "add", "in": ["t1", "b"], "shape": [2, 3]},
                    {"id": "t3", "op": "gelu", "in": ["t2"], "shape": [2, 3]}]}}

    def test_add_gelu_kernel(self):
        src, name = opencl_source(self.node(), [(2, 3), (3,)], ["float32", "float32"])
        self.assertEqual(name, "fused_t3")
        self.assertIn("__kernel void fused_t3(__global const float* in0, "
                      "__global const float* in1, __global float* out)", src)
        self.assertIn("in0[gid]", src)        # same shape: read straight
        self.assertIn("in1[gid % 3]", src)    # bias (3,) broadcast over rows
        self.assertIn("tanh(", src)
        self.assertIn("if (gid >= 6) return;", src)

    def test_broadcast_index(self):
        node = self.node()
        for m in node["attr"]["body"]:
            m["shape"] = [4, 2, 3]
        node["shape"] = [4, 2, 3]
        src, _ = opencl_source(node, [(4, 2, 3), (2, 1)], ["float32", "float32"])
        self.assertIn("in1[(gid / 3) % 2]", src)
        src, _ = opencl_source(node, [(4, 2, 3), (4, 1, 3)], ["float32", "float32"])
        self.assertIn("in1[(gid / 6) * 3 + gid % 3]", src)
        src, _ = opencl_source(node, [(4, 2, 3), ()], ["float32", "float32"])
        self.assertIn("in1[0]", src)

    def test_mask_is_uchar(self):
        node = {"id": "t2", "op": "fused", "in": ["x", "m"], "shape": [4],
                "attr": {"body": [
                    {"id": "t1", "op": "exp", "in": ["x"], "shape": [4]},
                    {"id": "t2", "op": "masked_fill", "in": ["t1", "m"], "shape": [4],
                     "attr": {"value": -1e9}}]}}
        src, _ = opencl_source(node, [(4,), (4,)], ["float32", "bool"])
        self.assertIn("__global const uchar* in1", src)
        self.assertIn("-1000000000.0f", src)


@unittest.skipUnless(os.environ.get("NGC_TEST_OPENCL") == "1" and opencl_available(),
                     "set NGC_TEST_OPENCL=1 (and have pyopencl + a device) to run kernels")
class TestOpenCLDevice(F32):
    def test_fused_kernels_match_eager(self):
        W = Tensor(self.randn(64, 32), requires_grad=True)
        b = Tensor(self.randn(32), requires_grad=True)
        g = trace(lambda x: ((x @ W + b).gelu() * 0.5).silu(), [Tensor(self.randn(16, 64))],
                  params={"W": W, "b": b})
        c = compile_graph(g, backend="opencl")
        self.assertEqual(c.backend_name, "opencl")
        x = self.randn(16, 64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")      # a silent fallback to eager would hide a bad kernel
            np.testing.assert_allclose(c(x)[0], run(g.ir, g.values, [x])[0], rtol=TOL, atol=TOL)

    def test_every_elementwise_op_on_device(self):
        TestFusedNumpy.check_every_elementwise_op(self, backend="opencl")

    def test_nami_shaped_forward_on_device(self):
        from numpy_grad_compiler.models import nami_shaped
        model, ids = nami_shaped()
        g = trace(model, [ids], params=model)
        c = compile_graph(g, backend="opencl")
        self.assertEqual((c.backend_name, c.n_fused), ("opencl", 8))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = c(ids)[0]
        # matmul runs on the device too, so the rule is relative (the full
        # check against float64 is in test_device.TestDeviceGraph)
        want = run(g.ir, g.values, [ids])[0]
        self.assertLess(np.abs(got - want).max(), TOL * np.abs(want).max())


if __name__ == "__main__":
    unittest.main()
