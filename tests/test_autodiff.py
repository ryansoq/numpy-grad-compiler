"""v1: backward graph from the IR, CPU and OpenCL training steps vs numpy-grad.

CPU (always):   every op's backward, the whole nami-lm-shaped model, and N
                optimizer steps are BIT-FOR-BIT numpy-grad's (loss.backward(),
                clip_grad_norm_, nn.AdamW).
OpenCL (NGC_TEST_OPENCL=1): the same gradients within GRAD_TOL (GEMMs sum in
                another order than OpenBLAS), the fused AdamW kernel bit for bit,
                and N steps of the loss curve within LOSS_TOL.
"""

import os
import unittest

import numpy as np

from numpy_grad_compiler import trace
from numpy_grad_compiler.trace import dropout_masks, named_params
from numpy_grad_compiler._ng import ng
from numpy_grad_compiler.autodiff import backward, numpy_grad_topo, run_reference
from numpy_grad_compiler.fuse import fuse
from numpy_grad_compiler.models import nami_shaped
from numpy_grad_compiler.training import TrainGraph, numpy_grad_step
from numpy_grad_compiler.validate import validate

Tensor = ng.Tensor
OPENCL = os.environ.get("NGC_TEST_OPENCL") == "1"
GRAD_TOL = 1e-4        # max |gpu - cpu| <= GRAD_TOL * max |cpu|, per gradient
LOSS_TOL = 1e-3        # relative, per step, over the N-step loss curve


def _rng(seed=0):
    return np.random.default_rng(seed)


def op_cases():
    """(name, fn(*inputs) -> scalar Tensor, params {name: array}, inputs) per op."""
    r = _rng(1)
    f = lambda *s: r.standard_normal(s)
    pos = lambda *s: r.random(s) + 0.5
    R = f(3, 4)                                   # makes the incoming gradient non-trivial
    mask = np.triu(np.ones((4, 4), bool), 1)
    ids = r.integers(0, 6, (2, 3))
    tg = r.integers(0, 5, (2, 3))
    R3, R14, R234, R44, R23 = f(3), f(1, 4), f(2, 3, 4), f(4, 4), f(2, 3)
    cases = [
        ("add_broadcast", lambda x, P: ((x @ P["W"] + P["b"]) * R).sum(), {"W": f(5, 4), "b": f(4)}, f(3, 5)),
        ("sub", lambda x, P: ((P["a"] - x) * R).sum(), {"a": f(3, 4)}, f(3, 4)),
        ("mul", lambda x, P: (P["a"] * P["b"] * x).sum(), {"a": f(3, 4), "b": f(1, 4)}, f(3, 4)),
        ("div", lambda x, P: ((P["a"] / P["b"]) * R).sum(), {"a": f(3, 4), "b": pos(3, 4)}, f(1)),
        ("neg", lambda x, P: ((-P["a"]) * R).sum(), {"a": f(3, 4)}, f(1)),
        ("pow_scalar", lambda x, P: ((P["a"] ** 3) * R).sum(), {"a": f(3, 4)}, f(1)),
        ("exp", lambda x, P: (P["a"].exp() * R).sum(), {"a": f(3, 4)}, f(1)),
        ("log", lambda x, P: (P["a"].log() * R).sum(), {"a": pos(3, 4)}, f(1)),
        ("relu", lambda x, P: (P["a"].relu() * R).sum(), {"a": f(3, 4)}, f(1)),
        ("gelu", lambda x, P: (P["a"].gelu() * R).sum(), {"a": f(3, 4)}, f(1)),
        ("silu", lambda x, P: (P["a"].silu() * R).sum(), {"a": f(3, 4) * 8}, f(1)),
        ("sqrt", lambda x, P: (P["a"].sqrt() * R).sum(), {"a": pos(3, 4)}, f(1)),
        ("softmax", lambda x, P: (P["a"].softmax(-1) * R).sum(), {"a": f(3, 4)}, f(1)),
        ("transpose", lambda x, P: (P["a"].transpose(1, 0) @ x).sum(), {"a": f(4, 3)}, f(4, 2)),
        ("reshape", lambda x, P: (P["a"].reshape(3, 4) * R).sum(), {"a": f(2, 6)}, f(1)),
        ("sum_axis", lambda x, P: (P["a"].sum(axis=1) * R3).sum(), {"a": f(3, 4)}, f(1)),
        ("mean_axis", lambda x, P: (P["a"].mean(axis=0, keepdims=True) * R14).sum(),
         {"a": f(3, 4)}, f(1)),
        ("matmul_2d", lambda x, P: ((x @ P["W"]) * R).sum(), {"W": f(5, 4)}, f(3, 5)),
        ("matmul_batched", lambda x, P: ((P["a"] @ P["b"]) * R234).sum(),
         {"a": f(2, 3, 5), "b": f(2, 5, 4)}, f(1)),
        ("matmul_3d_by_2d", lambda x, P: ((P["a"] @ P["W"]) * R234).sum(),
         {"a": f(2, 3, 5), "W": f(5, 4)}, f(1)),
        ("embedding", lambda x, P: (ng.ops.embedding(P["E"], ids) * R234).sum(),
         {"E": f(6, 4)}, f(1)),
        ("masked_fill", lambda x, P: (P["a"].masked_fill(mask, -1e9).softmax(-1) * R44).sum(),
         {"a": f(4, 4)}, f(1)),
        ("layer_norm", lambda x, P: (ng.ops.layer_norm(P["a"], P["g"]) * R).sum(),
         {"a": f(3, 4), "g": f(4)}, f(1)),
        ("layer_norm_beta", lambda x, P: (ng.ops.layer_norm(P["a"], P["g"], P["b"]) * R).sum(),
         {"a": f(3, 4), "g": f(4), "b": f(4)}, f(1)),
        ("cross_entropy_mean", lambda x, P: ng.ops.cross_entropy_loss(P["a"], tg),
         {"a": f(2, 3, 5)}, f(1)),
        ("cross_entropy_none", lambda x, P: (ng.ops.cross_entropy_loss(P["a"], tg, reduction="none")
                                             * R23).mean(), {"a": f(2, 3, 5)}, f(1)),
        ("shared_value", lambda x, P: ((P["a"] * P["a"] + P["a"].exp()) * R).sum(),
         {"a": f(3, 4)}, f(1)),
    ]
    return cases


def dropout_cases():
    """Like op_cases, with dropout (numpy-grad draws its mask from np.random)."""
    r = _rng(2)
    f = lambda *s: r.standard_normal(s)
    R, R234 = f(3, 4), f(2, 3, 4)
    return [
        ("dropout", lambda x, P: (ng.ops.dropout(P["a"], 0.3) * R).sum(), {"a": f(3, 4)}, f(1)),
        ("dropout_twice_mlp", lambda x, P: (ng.ops.dropout(
            ng.ops.dropout(x @ P["W"], 0.5).gelu() @ P["V"], 0.1) * R234).sum(),
         {"W": f(5, 6), "V": f(6, 4)}, f(2, 3, 5)),
        ("dropout_module", lambda x, P: (ng.nn.Dropout(0.25)(ng.ops.layer_norm(x, P["g"], P["b"]))
                                         * R234).sum(), {"g": f(4), "b": f(4)}, f(2, 3, 4)),
    ]


def _numpy_grad(fn, params, x, dtype):
    prev = ng.set_default_dtype(dtype)
    try:
        P = {k: Tensor(v, requires_grad=True) for k, v in params.items()}
        loss = fn(Tensor(x), P)
        loss.backward()
        return P, float(loss.data)
    finally:
        ng.set_default_dtype(prev)


def _traced(fn, params, x, dtype):
    prev = ng.set_default_dtype(dtype)
    try:
        P = {k: Tensor(v, requires_grad=True) for k, v in params.items()}
        g = trace(lambda xx: fn(xx, P), [Tensor(x)], params=P)
    finally:
        ng.set_default_dtype(prev)
    return g


class TestBackwardCPU(unittest.TestCase):
    def test_every_op_is_bitwise_numpy_grad(self):
        for dtype in (np.float64, np.float32):
            for name, fn, params, x in op_cases():
                with self.subTest(op=name, dtype=dtype.__name__):
                    g = _traced(fn, params, x, dtype)
                    tr = backward(g.ir)
                    validate(tr)
                    for ir in (tr, fuse(tr)):
                        out = run_reference(ir, g.values, [np.asarray(x, dtype)])
                        P, loss = _numpy_grad(fn, params, x, dtype)
                        self.assertEqual(float(out[0]), loss)
                        for p, gv in zip([d["id"] for d in g.ir["params"]], out[1:]):
                            self.assertEqual(gv.dtype, np.dtype(dtype))
                            np.testing.assert_array_equal(gv, P[p].grad, err_msg=p)

    def test_topo_order_is_numpy_grads(self):
        """The accumulation order is Tensor._topo's (it decides the rounding of
        a gradient that has several contributions)."""
        model, ids = nami_shaped(batch=2, max_seq_len=8, vocab_size=50, num_layers=2)
        tgr = TrainGraph(model, 2, 8)
        topo = numpy_grad_topo(tgr.graph.ir, tgr.graph.ir["outputs"][0])
        ids_ = {n["id"] for n in tgr.graph.ir["nodes"]}
        nodes = [t for t in topo if t in ids_]
        self.assertEqual(len(nodes), len(tgr.graph.ir["nodes"]))
        self.assertEqual(topo[-1], tgr.graph.ir["outputs"][0])

    def test_nami_shaped_model_grads_are_bitwise(self):
        B, T, V = 4, 32, 5715
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V)
        tgr = TrainGraph(model, B, T)
        r = _rng(3)
        ids, tgt = r.integers(0, V, (B, T)), r.integers(0, V, (B, T))
        w = r.random((B, T)).astype(np.float32)
        loss, grads = tgr.grads(ids, tgt, w)
        prev = ng.set_default_dtype(np.float32)
        try:
            model.zero_grad()
            ref = ng.ops.cross_entropy_loss(model(ids), tgt, reduction="none")
            ref = (ref * Tensor(w)).mean()
            ref.backward()
        finally:
            ng.set_default_dtype(prev)
        self.assertEqual(loss, float(ref.data))
        from numpy_grad_compiler.trace import named_params
        P = named_params(model)
        self.assertEqual(len(grads), 40)
        for p, gv in grads.items():
            np.testing.assert_array_equal(gv, P[p].grad, err_msg=p)

    def test_n_steps_bitwise_numpy_grad_trainer(self):
        """CPU trainer (IR backward + numpy-grad clip/AdamW) == numpy-grad's own loop."""
        B, T, V, N = 2, 16, 300, 5
        hp = dict(lr=2e-3, weight_decay=0.02, max_norm=0.5)
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=2)
        tgr = TrainGraph(model, B, T)
        cpu = tgr.cpu_trainer(**hp)
        ref_model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=2)
        prev = ng.set_default_dtype(np.float32)
        try:
            opt = ng.nn.AdamW(ref_model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
            r = _rng(4)
            for k in range(N):
                ids, tgt = r.integers(0, V, (B, T)), r.integers(0, V, (B, T))
                w = np.repeat(r.random((B, 1)), T, 1).astype(np.float32)
                lr = hp["lr"] * (k + 1) / N
                a = cpu.step(ids, tgt, w, lr=lr)
                b = numpy_grad_step(ref_model, opt, ids, tgt, w, max_norm=0.5, lr=lr)
                self.assertEqual(a, b, f"step {k}")
        finally:
            ng.set_default_dtype(prev)
        from numpy_grad_compiler.trace import named_params
        P = named_params(ref_model)
        for p, v in cpu.param_values().items():
            np.testing.assert_array_equal(v, P[p].data, err_msg=p)

    def test_padding_with_zero_weight_is_the_short_batch(self):
        """A length-L batch padded to T with weight 0 (real weights * T / L) has
        the loss and gradients of the length-L batch (to float32 rounding)."""
        B, T, L, V = 2, 16, 9, 200
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=1)
        full, short = TrainGraph(model, B, T), TrainGraph(model, B, L)
        r = _rng(5)
        ids, tgt = r.integers(0, V, (B, L)), r.integers(0, V, (B, L))
        w = np.ones((B, L), np.float32)
        l1, g1 = short.grads(ids, tgt, w)
        pid = np.zeros((B, T), np.int64); pid[:, :L] = ids
        ptg = np.zeros((B, T), np.int64); ptg[:, :L] = tgt
        pw = np.zeros((B, T), np.float32); pw[:, :L] = T / L
        values = dict(full.graph.values)
        l2, g2 = full.grads(pid, ptg, pw, values)
        self.assertAlmostEqual(l1, l2, places=5)
        for p in g1:
            np.testing.assert_allclose(g2[p], g1[p], rtol=1e-4, atol=1e-5 * np.abs(g1[p]).max())

    def test_raw_dropout_node_is_refused(self):
        """trace() turns dropout(p > 0) into mul(x, mask input); a hand-written
        dropout node with p > 0 has no mask, so it has no backward."""
        x = Tensor(np.ones((2, 2)), requires_grad=True)
        g = trace(lambda: ng.ops.dropout(x, 0.5).sum(), [], params={"x": x})
        n = next(n for n in g.ir["nodes"] if n.get("from") == "dropout")
        ir = dict(g.ir, nodes=[dict(n, op="dropout", **{"in": n["in"][:1], "attr": {"p": 0.5}})
                               if m is n else m for m in g.ir["nodes"]])
        with self.assertRaises(NotImplementedError):
            backward(ir)

    def test_dropout_seeded_mask_is_bitwise_numpy_grad(self):
        """dropout's mask is a graph input drawn like numpy-grad draws it: same
        seed, same masks, same loss and gradients bit for bit."""
        for dtype in (np.float64, np.float32):
            for name, fn, params, x in dropout_cases():
                with self.subTest(op=name, dtype=dtype.__name__):
                    np.random.seed(11)
                    g = _traced(fn, params, x, dtype)
                    masks = g.ir["inputs"][1:]
                    self.assertTrue(masks and all(d["role"] == "dropout_mask" for d in masks))
                    tr = backward(g.ir)
                    validate(tr)
                    for seed in (11, 12):
                        np.random.seed(seed)
                        P, loss = _numpy_grad(fn, params, x, dtype)
                        m = dropout_masks(g.ir, np.random.RandomState(seed))
                        for ir in (tr, fuse(tr)):
                            out = run_reference(ir, g.values, [np.asarray(x, dtype)] + m)
                            self.assertEqual(float(out[0]), loss)
                            for p, gv in zip([d["id"] for d in g.ir["params"]], out[1:]):
                                np.testing.assert_array_equal(gv, P[p].grad, err_msg=p)


class TestPlannerRules(unittest.TestCase):
    def test_additive_inputs(self):
        """Products may share one GEMM accumulator only if they reach the chain's
        result through additions alone."""
        from numpy_grad_compiler.train_device import additive_inputs
        n = lambda i, op, *ins: {"id": i, "op": op, "in": list(ins), "shape": [2]}
        self.assertEqual(additive_inputs([n("a", "add", "m1", "m2"), n("b", "add", "a", "m3")], "b"),
                         {"m1", "m2", "m3", "a"})
        body = [n("a", "add", "m1", "m2"), n("b", "mul", "a", "m3")]
        self.assertEqual(additive_inputs(body, "b"), set())            # (m1 + m2) * m3
        body = [n("a", "add", "m1", "m1")]
        self.assertEqual(additive_inputs(body, "a"), set())            # 2 * m1
        body = [n("a", "silu", "m1"), n("b", "add", "a", "m2")]
        self.assertEqual(additive_inputs(body, "b"), {"a", "m2"})      # m1 is not
        body = [n("a", "add", "m1", "m2"), n("b", "add", "a", "x"), n("c", "mul", "a", "y"),
                n("d", "add", "b", "c")]
        self.assertNotIn("m1", additive_inputs(body, "d"))              # a is used twice


@unittest.skipUnless(OPENCL, "set NGC_TEST_OPENCL=1 to run on the OpenCL device")
class TestTrainOpenCL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from numpy_grad_compiler.opencl import OpenCLBackend
        cls.backend = OpenCLBackend()

    def _close(self, got, ref, what):
        err = np.abs(got - ref).max()
        self.assertLessEqual(err, GRAD_TOL * max(np.abs(ref).max(), 1e-30), what)
        return err / max(np.abs(ref).max(), 1e-30)

    def test_every_op_grad_on_device(self):
        from numpy_grad_compiler.train_device import TrainStep
        cases = [c + (False,) for c in op_cases()] + [c + (True,) for c in dropout_cases()]
        for name, fn, params, x, drop in cases:
            with self.subTest(op=name):
                np.random.seed(11)
                g = _traced(fn, params, x, np.float32)
                tr = fuse(backward(g.ir))
                m = dropout_masks(g.ir, np.random.RandomState(5)) if drop else []
                ref = run_reference(tr, g.values, [np.asarray(x, np.float32)] + m)
                ts = TrainStep(self.backend, tr, g.values)
                ts.forward_backward([x] + m)
                got = ts.gradients()
                self.assertAlmostEqual(float(ts.read(ts.loss_id)), float(ref[0]),
                                       delta=1e-5 * max(1, abs(float(ref[0]))))
                for p, rv in zip([d["id"] for d in g.ir["params"]], ref[1:]):
                    self._close(got[p], rv, f"{name} {p}")

    def test_nami_shaped_grads_on_device(self):
        from numpy_grad_compiler.train_device import TrainStep
        B, T, V = 8, 64, 5715
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V)
        tgr = TrainGraph(model, B, T)
        r = _rng(6)
        ids, tgt = r.integers(0, V, (B, T)), r.integers(0, V, (B, T))
        w = r.random((B, T)).astype(np.float32)
        loss, ref = tgr.grads(ids, tgt, w)
        ts = TrainStep(self.backend, tgr.fused, tgr.graph.values, tgr.param_order)
        ts.forward_backward([ids, tgt, w])
        got = ts.gradients()
        self.assertAlmostEqual(float(ts.read(ts.loss_id)), loss, delta=1e-5 * loss)
        worst = max(self._close(got[p], ref[p], p) for p in tgr.param_order)
        print(f"\n  nami-shaped grads: max |gpu - cpu| / max |cpu| = {worst:.2e}")

    def test_adamw_kernel_is_bitwise_numpy_grad(self):
        """Same gradients in -> the fused clip + AdamW kernel gives numpy-grad's bits."""
        B, T, V = 2, 16, 300
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=1)
        tgr = TrainGraph(model, B, T)
        gpu = tgr.gpu_trainer(backend=self.backend, lr=2e-3, weight_decay=0.02, max_norm=None)
        dev = gpu.dev
        r = _rng(7)
        prev = ng.set_default_dtype(np.float32)
        try:
            P = [Tensor(np.array(tgr.graph.values[p]), requires_grad=True) for p in tgr.param_order]
            opt = ng.nn.AdamW(P, lr=2e-3, weight_decay=0.02)
            for k in range(3):
                grads = [r.standard_normal(p.shape).astype(np.float32) * 0.1 for p in P]
                flat = np.zeros(dev.n_flat, np.float32)
                for name, gv, p in zip(tgr.param_order, grads, P):
                    flat[dev.offsets[name]:dev.offsets[name] + gv.size] = gv.ravel()
                    p.grad = gv
                dev.cl.enqueue_copy(dev.queue, dev.G, flat)
                lr = 2e-3 * (k + 1)
                dev.update(lr)
                opt.lr = lr
                opt.step()
            got = dev.params()
            for name, p in zip(tgr.param_order, P):
                np.testing.assert_array_equal(got[name], p.data, err_msg=name)
        finally:
            ng.set_default_dtype(prev)

    def test_clip_matches_numpy_grad(self):
        B, T, V = 2, 16, 300
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=1)
        tgr = TrainGraph(model, B, T)
        dev = tgr.gpu_trainer(backend=self.backend, lr=1e-3, max_norm=0.5).dev
        r = _rng(8)
        ids, tgt = r.integers(0, V, (B, T)), r.integers(0, V, (B, T))
        w = np.ones((B, T), np.float32)
        _, grads = tgr.grads(ids, tgt, w)
        total = float(np.sqrt(sum((g * g).sum() for g in grads.values())))
        dev.step([ids, tgt, w])
        self.assertAlmostEqual(dev.grad_norms(), total, delta=1e-5 * total)

    def test_device_training_is_deterministic(self):
        """No atomics, fixed reduction orders: two runs give the same bits."""
        B, T, V, N = 4, 32, 500, 8
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V, num_layers=2)
        tgr = TrainGraph(model, B, T)
        runs = []
        for _ in range(2):
            gpu = tgr.gpu_trainer(backend=self.backend, lr=2e-3, weight_decay=0.02, max_norm=0.5)
            r = _rng(10)
            for k in range(N):
                ids = r.integers(0, V, (B, T + 1))
                gpu.step(ids[:, :-1], ids[:, 1:], np.ones((B, T), np.float32))
            runs.append((gpu.losses(), gpu.param_values()))
        self.assertEqual(runs[0][0], runs[1][0])
        for p in runs[0][1]:
            np.testing.assert_array_equal(runs[0][1][p], runs[1][1][p], err_msg=p)

    def test_n_steps_loss_curve_matches_numpy_grad(self):
        B, T, V, N = 8, 64, 5715, 30
        hp = dict(lr=2e-3, weight_decay=0.02, max_norm=0.5)
        model, _ = nami_shaped(batch=B, max_seq_len=T, vocab_size=V)
        tgr = TrainGraph(model, B, T)
        cpu, gpu = tgr.cpu_trainer(**hp), tgr.gpu_trainer(backend=self.backend, **hp)
        r = _rng(9)
        ref = []
        for k in range(N):
            ids = r.integers(0, 300, (B, T + 1))       # a small effective vocab: the loss moves
            w = np.ones((B, T), np.float32)
            ref.append(cpu.step(ids[:, :-1], ids[:, 1:], w))
            gpu.step(ids[:, :-1], ids[:, 1:], w)
        got = gpu.losses()
        rel = np.abs(np.array(got) - np.array(ref)) / np.array(ref)
        print(f"\n  {N} steps: loss {ref[0]:.4f} -> {ref[-1]:.4f} (cpu), "
              f"{got[0]:.4f} -> {got[-1]:.4f} (gpu), max rel diff {rel.max():.2e}")
        self.assertLess(ref[-1], ref[0] - 0.5)
        self.assertLess(rel.max(), LOSS_TOL)

    def test_shared_padded_graphs_train_like_numpy_grad(self):
        """nami_train's step: batches of several lengths and sizes, each padded
        to one of two graphs that share weights and AdamW state, vs numpy-grad's
        own loop on the unpadded batches (train.py's weighted_lm_loss). Also the
        tracked unweighted mean CE."""
        from numpy_grad_compiler.nami_train import pad_batch
        V, N = 300, 24
        model, _ = nami_shaped(batch=8, max_seq_len=16, vocab_size=V, num_layers=2)
        hp = dict(lr=3e-3, weight_decay=0.02, max_norm=0.5)
        g8, g16 = TrainGraph(model, 8, 8, unweighted=True), TrainGraph(model, 8, 16, unweighted=True)
        t8 = g8.gpu_trainer(backend=self.backend, **hp)
        t16 = g16.gpu_trainer(share=t8, **hp)
        prev = ng.set_default_dtype(np.float32)
        try:
            ref_model, _ = nami_shaped(batch=8, max_seq_len=16, vocab_size=V, num_layers=2)
            opt = ng.nn.AdamW(ref_model.parameters(), lr=hp["lr"], weight_decay=0.02)
            r = _rng(4)
            ref, ref_u = [], []
            for k in range(N):
                L, b = int(r.integers(3, 17)), int(r.integers(1, 9))
                seqs = [(list(r.integers(0, 60, L)), float(r.choice([1.0, 3.0]))) for _ in range(b)]
                ids = np.array([s[:-1] for s, _ in seqs]); tgt = np.array([s[1:] for s, _ in seqs])
                w = np.repeat(np.array([x for _, x in seqs], np.float32)[:, None], L - 1, 1)
                opt.zero_grad()
                per_tok = ng.ops.cross_entropy_loss(ref_model(ids), tgt, reduction="none")
                loss = (per_tok * Tensor(w)).mean()
                loss.backward()
                ng.nn.clip_grad_norm_(ref_model.parameters(), 0.5)
                opt.step()
                ref.append(float(loss.data)); ref_u.append(float(per_tok.data.mean()))
                tr = t8 if L - 1 <= 8 else t16
                tr.step(*pad_batch(seqs, 8 if L - 1 <= 8 else 16))
        finally:
            ng.set_default_dtype(prev)
        got = np.array(t8.losses())
        got_u = np.array([v[0] for v in t8.tracked()])
        self.assertEqual(len(got), N)
        rel = np.abs(got - ref) / np.array(ref)
        rel_u = np.abs(got_u - ref_u) / np.array(ref_u)
        print(f"\n  shared T8/T16 graphs, {N} steps: loss {ref[0]:.4f} -> {ref[-1]:.4f}, "
              f"max rel diff {rel.max():.2e} (loss), {rel_u.max():.2e} (unweighted)")
        self.assertLess(rel.max(), LOSS_TOL)
        self.assertLess(rel_u.max(), LOSS_TOL)
        named = named_params(ref_model)
        for n, v in t16.param_values().items():
            ref_v = named[n].data
            self.assertLessEqual(np.abs(v - ref_v).max(), 1e-3 * np.abs(ref_v).max(), n)


if __name__ == "__main__":
    unittest.main()
