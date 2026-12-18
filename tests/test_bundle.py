"""Portable bundles (bundle.py, docs/bundle-format.md): save -> load -> run.

CPU only. NAMI_LM_DIR=<nami-lm runs/best> also round-trips the real
checkpoint (read only: its files are hashed before and after).
"""

import hashlib
import json
import os
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import numpy as np

from numpy_grad_compiler import compile_graph, run, trace
from numpy_grad_compiler.bundle import (BundleError, compile_bundle, dump_fusion_map,
                                        export_nami, load_bundle, make_plan, save_bundle,
                                        write_plan)
from numpy_grad_compiler.device import DeviceGraph
from numpy_grad_compiler.fuse import fuse
from numpy_grad_compiler.models import nami_shaped
from numpy_grad_compiler._ng import ng

Tensor = ng.Tensor
nn = ng.nn


# ------------------------------------------------------------------ a reader from the spec alone
# Only json, hashlib, numpy and numpy_grad.ops: what docs/bundle-format.md
# says a reader does. If this needs the compiler, the spec is incomplete.
SPEC_OPS = {   # op -> (numpy_grad.ops function, edge parameter names in order)
    "add": ("add", ["a", "b"]), "sub": ("sub", ["a", "b"]), "mul": ("mul", ["a", "b"]),
    "div": ("div", ["a", "b"]), "neg": ("neg", ["a"]), "pow_scalar": ("pow_scalar", ["a"]),
    "matmul": ("matmul", ["a", "b"]), "sum": ("sum_op", ["a"]), "mean": ("mean_op", ["a"]),
    "exp": ("exp", ["a"]), "log": ("log", ["a"]), "relu": ("relu", ["a"]),
    "gelu": ("gelu", ["a"]), "silu": ("silu", ["a"]), "sqrt": ("sqrt", ["a"]),
    "softmax": ("softmax", ["a"]), "transpose": ("transpose", ["a"]),
    "reshape": ("reshape", ["a"]), "embedding": ("embedding", ["table", "indices"]),
    "masked_fill": ("masked_fill", ["a", "mask"]), "dropout": ("dropout", ["a"]),
    "layer_norm": ("layer_norm", ["x", "gamma", "beta"]),
    "cross_entropy": ("cross_entropy_loss", ["logits", "targets"]),
}
ARRAY_EDGES = {"indices", "mask", "targets"}


def spec_reader_run(path, inputs):
    path = Path(path)
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert man["format"] == "ng-bundle" and man["format_version"] == 1
    for f, meta in man["files"].items():
        if hashlib.sha256((path / f).read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"{f} was changed")
    g = json.loads((path / "graph.json").read_text(encoding="utf-8"))
    with np.load(path / "weights.npz", allow_pickle=False) as z:
        env = {k: z[k] for k in z.files}
    for d, x in zip(g["inputs"], inputs):
        assert list(x.shape) == d["shape"] and x.dtype.name == d["dtype"]
        env[d["id"]] = x
    prev = ng.set_default_dtype(np.dtype(g["dtype"]))
    try:
        for n in g["nodes"]:
            fname, edges = SPEC_OPS[n["op"]]
            kw = {k: tuple(v) if isinstance(v, list) else v       # JSON arrays -> tuples
                  for k, v in n.get("attr", {}).items()}
            for pname, i in zip(edges, n["in"]):
                kw[pname] = env[i] if pname in ARRAY_EDGES else Tensor(env[i])
            env[n["id"]] = getattr(ng.ops, fname)(**kw).data
    finally:
        ng.set_default_dtype(prev)
    return [env[o] for o in g["outputs"]]


# ------------------------------------------------------------------ models
class Toy(nn.Module):
    """Touches most ops: layer_norm with beta, softmax, reshape/transpose,
    sum/mean, pow/sqrt/div/neg/exp/log/relu/silu, masked_fill, embedding."""

    def __init__(self):
        rng = np.random.default_rng(1)
        self.emb = nn.Embedding(11, 8)
        self.ln = nn.LayerNorm(8)
        self.W = Tensor(rng.standard_normal((8, 12)) * 0.3, requires_grad=True)
        self.b = Tensor(rng.standard_normal(12) * 0.1, requires_grad=True)

    def forward(self, ids, x):
        from numpy_grad.ops import masked_fill
        h = self.ln(self.emb(ids) + x)                        # (2, 5, 8)
        y = (h @ self.W + self.b).gelu()                      # (2, 5, 12)
        y = y.reshape((2, 5, 3, 4)).transpose((0, 2, 1, 3))   # (2, 3, 5, 4)
        mask = np.triu(np.ones((5, 4), dtype=bool), k=1)
        y = masked_fill(y, mask, -1e9).softmax(axis=-1)
        z = y.relu() + (y * y + 1.0).sqrt() / 2.0 - (-y).exp().log()
        z = z.silu() + z ** 2
        return z.sum(axis=-1), z.mean(axis=(1, 2), keepdims=True)


def toy_graph(dtype=np.float32):
    prev = ng.set_default_dtype(dtype)
    try:
        m = Toy()
        rng = np.random.default_rng(2)
        ids = rng.integers(0, 11, size=(2, 5), dtype=np.int64)
        x = Tensor(rng.standard_normal((2, 5, 8)))
        g = trace(m, [ids, x], params=m)
        return g, [ids, x.data]
    finally:
        ng.set_default_dtype(prev)


def tiny_nami(dtype=np.float32):
    prev = ng.set_default_dtype(dtype)
    try:
        m, ids = nami_shaped(num_layers=2, batch=2, max_seq_len=8, vocab_size=30,
                             d_model=16, d_ff=32, num_heads=2)
        if dtype != np.float32:
            for p in m.parameters():
                p.data = p.data.astype(dtype)
        return trace(m, [ids], params=m), [ids]
    finally:
        ng.set_default_dtype(prev)


class BundleCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, g, name="b", **kw):
        p = self.dir / name
        save_bundle(g, p, name=name, **kw)
        return p


# ------------------------------------------------------------------ round trips
class TestRoundTrip(BundleCase):
    def check(self, g, inputs):
        p = self.save(g)
        loaded = load_bundle(p)
        self.assertEqual(loaded.ir["nodes"], g.ir["nodes"])
        for want, got in zip(g.outputs, run(loaded.ir, loaded.values, inputs)):
            np.testing.assert_array_equal(got, want)               # bitwise
            self.assertEqual(got.dtype, want.dtype)
        for want, got in zip(g.outputs, spec_reader_run(p, inputs)):
            np.testing.assert_array_equal(got, want)
        for backend in ("numpy", "eager"):
            fast = compile_bundle(p, backend)
            for want, got in zip(g.outputs, fast(*inputs)):
                np.testing.assert_array_equal(got, want, err_msg=backend)
        return p

    def test_toy_float32(self):
        self.check(*toy_graph(np.float32))

    def test_toy_float64(self):
        self.check(*toy_graph(np.float64))

    def test_nami_shaped(self):
        g, inputs = tiny_nami()
        p = self.check(g, inputs)
        man = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man["inputs"], [{"id": "x0", "shape": [2, 8], "dtype": "int64"}])
        self.assertEqual(man["outputs"], [{"id": g.ir["outputs"][0], "shape": [2, 8, 30],
                                           "dtype": "float32"}])
        self.assertEqual(sorted(man["files"]), ["graph.json", "weights.npz"])

    def test_same_graph_same_bytes(self):
        g, _ = tiny_nami()
        a = json.loads((self.save(g, "a") / "manifest.json").read_text())
        b = json.loads((self.save(g, "b") / "manifest.json").read_text())
        self.assertEqual(a["files"], b["files"])

    def test_weights_are_param_names(self):
        g, _ = tiny_nami()
        with np.load(self.save(g) / "weights.npz") as z:
            keys = set(z.files)
        self.assertIn("blocks.0.mha.Wq.W", keys)
        self.assertEqual(keys, {d["id"] for k in ("params", "consts") for d in g.ir[k]})

    def test_refuses_fused_graph(self):
        g, _ = tiny_nami()
        fused = types.SimpleNamespace(ir=fuse(g.ir), values=g.values)
        with self.assertRaisesRegex(BundleError, "not a numpy-grad op"):
            save_bundle(fused, self.dir / "f", name="f")

    def test_refuses_nonempty_dir(self):
        g, _ = tiny_nami()
        p = self.save(g)
        with self.assertRaisesRegex(BundleError, "not empty"):
            save_bundle(g, p, name="again")
        save_bundle(g, p, name="again", overwrite=True)
        self.assertEqual(load_bundle(p).manifest["name"], "again")
        other = self.dir / "not_a_bundle"
        other.mkdir()
        (other / "model_weights.json").write_text("{}")
        with self.assertRaisesRegex(BundleError, "not a bundle"):
            save_bundle(g, other, name="x", overwrite=True)
        self.assertEqual(sorted(os.listdir(other)), ["model_weights.json"])

    def test_extra_files_are_hashed(self):
        g, _ = tiny_nami()
        tok = self.dir / "vocab.json"
        tok.write_text('{"vocab": ["a"]}', encoding="utf-8")
        p = self.save(g, extra_files={"tokenizer_vocab.json": tok})
        load_bundle(p)
        (p / "tokenizer_vocab.json").write_text('{"vocab": ["b"]}', encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "tokenizer_vocab.json sha256"):
            load_bundle(p)


# ------------------------------------------------------------------ tampering
class TestTamper(BundleCase):
    def setUp(self):
        super().setUp()
        self.g, self.inputs = tiny_nami()
        self.p = self.save(self.g)

    def manifest(self):
        return json.loads((self.p / "manifest.json").read_text(encoding="utf-8"))

    def write_manifest(self, m):
        (self.p / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def rehash(self):
        m = self.manifest()
        for f in m["files"]:
            m["files"][f]["sha256"] = hashlib.sha256((self.p / f).read_bytes()).hexdigest()
        self.write_manifest(m)

    def test_weight_byte_flipped(self):
        raw = bytearray((self.p / "weights.npz").read_bytes())
        raw[len(raw) // 2] ^= 1
        (self.p / "weights.npz").write_bytes(bytes(raw))
        with self.assertRaisesRegex(BundleError, "weights.npz sha256"):
            load_bundle(self.p)
        with self.assertRaises(ValueError):
            spec_reader_run(self.p, self.inputs)
        with self.assertRaisesRegex(BundleError, "sha256"):
            compile_bundle(self.p, "numpy")

    def test_graph_edited(self):
        text = (self.p / "graph.json").read_text(encoding="utf-8")
        (self.p / "graph.json").write_text(text.replace('"eps": 1e-05', '"eps": 0.1', 1),
                                           encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "graph.json sha256"):
            load_bundle(self.p)

    def test_file_missing(self):
        (self.p / "weights.npz").unlink()
        with self.assertRaisesRegex(BundleError, "missing"):
            load_bundle(self.p)

    def test_no_manifest(self):
        (self.p / "manifest.json").unlink()
        with self.assertRaisesRegex(BundleError, "no manifest.json"):
            load_bundle(self.p)

    def test_newer_format(self):
        m = self.manifest()
        m["format_version"] = 2
        self.write_manifest(m)
        with self.assertRaisesRegex(BundleError, "not supported"):
            load_bundle(self.p)

    # rehashed edits pass the hash check, so the structural checks must catch them
    def test_rehashed_unknown_op(self):
        text = (self.p / "graph.json").read_text(encoding="utf-8")
        (self.p / "graph.json").write_text(text.replace('"op": "gelu"', '"op": "fused"'),
                                           encoding="utf-8")
        self.rehash()
        with self.assertRaisesRegex(BundleError, "not a numpy-grad op"):
            load_bundle(self.p)

    def test_rehashed_wrong_shape(self):
        arrays = dict(np.load(self.p / "weights.npz"))
        arrays["pos_emb"] = arrays["pos_emb"][:4]
        np.savez(self.p / "weights.npz", **arrays)
        self.rehash()
        with self.assertRaisesRegex(BundleError, "pos_emb"):
            load_bundle(self.p)

    def test_rehashed_extra_weight(self):
        arrays = dict(np.load(self.p / "weights.npz"))
        arrays["sneaky"] = np.zeros(3, np.float32)
        np.savez(self.p / "weights.npz", **arrays)
        self.rehash()
        with self.assertRaisesRegex(BundleError, "unexpected"):
            load_bundle(self.p)

    def test_rehashed_pickle_refused(self):
        with zipfile.ZipFile(self.p / "weights.npz", "a") as z:
            import io
            buf = io.BytesIO()
            np.save(buf, np.array([{"x": 1}], dtype=object), allow_pickle=True)
            z.writestr("obj.npy", buf.getvalue())
        self.rehash()
        with self.assertRaises(BundleError):
            load_bundle(self.p)

    def test_inline_const_disagrees(self):
        text = (self.p / "graph.json").read_text(encoding="utf-8")
        new = text.replace('"value": [0, 1, 2, 3, 4, 5, 6, 7]', '"value": [7, 6, 5, 4, 3, 2, 1, 0]')
        self.assertNotEqual(new, text)
        (self.p / "graph.json").write_text(new, encoding="utf-8")
        self.rehash()
        with self.assertRaisesRegex(BundleError, "inline value"):
            load_bundle(self.p)


# ------------------------------------------------------------------ the compiled plan
def all_members(plan):
    return [m for s in plan["fusion_map"] for m in s["members"]]


class FakeCL:
    """Enough of pyopencl for DeviceGraph to plan (no device)."""

    class mem_flags:
        READ_ONLY = READ_WRITE = COPY_HOST_PTR = 0

    class Buffer:
        def __init__(self, ctx, flags, size=0, hostbuf=None):
            pass

    class Program:
        def __init__(self, ctx, src):
            pass

        def build(self, options=None):
            return self

        def __getattr__(self, name):
            return types.SimpleNamespace(set_args=lambda *a: None, function_name=name)


class TestPlan(BundleCase):
    def test_numpy_plan_covers_every_node_once(self):
        g, inputs = tiny_nami()
        p = self.save(g)
        fast = compile_bundle(p, "numpy")
        plan = json.loads((p / "compiled" / "numpy" / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["bundle"]["graph_sha256"],
                         fast.manifest["files"]["graph.json"]["sha256"])
        orig = [n["id"] for n in g.ir["nodes"]]
        self.assertEqual(sorted(all_members(plan)), sorted(orig))
        kernels = [s for s in plan["fusion_map"] if s["kind"] == "kernel"]
        self.assertEqual(len(kernels), fast.n_fused)
        for s in kernels:
            self.assertGreaterEqual(len(s["members"]), 2)
            self.assertIn(f"def ", (p / "compiled" / "numpy" / "kernels.py").read_text())
        text = dump_fusion_map(plan)
        self.assertIn(":silu + ", text)
        self.assertEqual(text, dump_fusion_map(fast))

    def test_plan_is_a_cache(self):
        g, _ = tiny_nami()
        p = self.save(g)
        d = p / "compiled" / "numpy"
        compile_bundle(p, "numpy")
        fast = compile_bundle(p, "numpy")
        self.assertFalse(write_plan(fast, fast.manifest, d))         # up to date: kept
        plan = json.loads((d / "plan.json").read_text())
        plan["compiler"] = "older"
        (d / "plan.json").write_text(json.dumps(plan))
        self.assertTrue(write_plan(fast, fast.manifest, d))          # stale: rewritten
        (d / "plan.json").write_text("garbage")
        out = compile_bundle(p, "numpy")(*tiny_nami()[1])            # never read back to run
        np.testing.assert_array_equal(out[0], g.outputs[0])
        self.assertEqual(json.loads((d / "plan.json").read_text())["format"], "ng-compiled-plan")
        save_bundle(g, p, name="new", overwrite=True)                # new bundle: cache dropped
        self.assertFalse((p / "compiled").exists())

    def test_device_plan_maps_kernels_to_nodes(self):
        """The OpenCL plan (built against a fake device): GEMM epilogues list
        the matmul and its elementwise chain; every original node appears once."""
        g, _ = tiny_nami()
        fast = compile_graph(g, "numpy")
        backend = types.SimpleNamespace(cl=FakeCL, ctx=None, queue=None)
        fast.device = DeviceGraph(backend, fast.ir, fast.values)
        plan = make_plan(fast)
        self.assertEqual(sorted(all_members(plan)), sorted(n["id"] for n in g.ir["nodes"]))
        ops = {n["id"]: n["op"] for n in g.ir["nodes"]}
        epi = [s for s in plan["fusion_map"]
               if s["kind"] == "kernel" and ops[s["members"][0]] == "matmul"
               and len(s["members"]) > 1]
        self.assertEqual(len(epi), fast.device.n_epilogue)
        self.assertGreater(len(epi), 0)
        self.assertTrue(any([ops[m] for m in s["members"]] == ["matmul", "gelu"] for s in epi))
        self.assertTrue(any(s["kind"] == "folded" for s in plan["fusion_map"]))
        self.assertTrue(any(s["kind"] == "alias" for s in plan["fusion_map"]))
        names = [s["name"] for s in plan["fusion_map"] if s["kind"] == "kernel"]
        self.assertEqual(len(names), len(set(names)))
        for n in names:
            self.assertRegex(fast.device.source, rf"__kernel\b[^;{{]*\bvoid {n}\(")


# ------------------------------------------------------------------ the real checkpoint
def _tree_hash(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.name} {st.st_size} {st.st_mtime_ns}\n".encode())
    return h.hexdigest()


@unittest.skipUnless(os.environ.get("NAMI_LM_DIR"), "set NAMI_LM_DIR to a nami-lm checkpoint dir")
class TestRealCheckpoint(BundleCase):
    def test_runs_best_round_trip(self):
        from numpy_grad_compiler.nami_lm import load_checkpoint
        src = os.environ["NAMI_LM_DIR"]
        before = _tree_hash(src)
        p = self.dir / "nami.bundle"
        export_nami(src, p, batch=2)
        model, tok, cfg = load_checkpoint(src)
        rng = np.random.default_rng(0)
        ids = rng.integers(0, cfg["vocab_size"], size=(2, cfg["max_seq_len"]), dtype=np.int64)
        prev = ng.set_default_dtype(np.float32)
        try:
            want = model(ids).data                       # eager numpy-grad, the Python model
        finally:
            ng.set_default_dtype(prev)
        g = load_bundle(p)
        self.assertEqual(g.manifest["inputs"][0]["shape"], [2, cfg["max_seq_len"]])
        self.assertIn("tokenizer_vocab.json", g.manifest["files"])
        np.testing.assert_array_equal(run(g.ir, g.values, [ids])[0], want)
        np.testing.assert_array_equal(spec_reader_run(p, [ids])[0], want)
        np.testing.assert_array_equal(compile_bundle(p, "numpy")(ids)[0], want)
        self.assertEqual(_tree_hash(src), before)        # runs/best untouched


if __name__ == "__main__":
    unittest.main()
