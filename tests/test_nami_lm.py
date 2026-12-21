"""v0.2/v0.3: nami-lm inference through the compiler (nami_lm.py, nami_serve.py),
with and without the KV cache.

CPU only by default, on a tiny random checkpoint written in nami-lm's JSON
format. NGC_TEST_OPENCL=1 also runs the device graph. NAMI_LM_DIR=<runs/best>
also checks the real checkpoint (cpu backend; GPU too with NGC_TEST_OPENCL=1).
"""

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from numpy_grad_compiler import nami_lm as N
from numpy_grad_compiler import nami_serve as S
from numpy_grad_compiler.models import NamiShaped
from numpy_grad_compiler.opencl import opencl_available
from numpy_grad_compiler._ng import ng

VOCAB = [" ", "？", "。", "∎", "Nami", "Kaspa", "是", "誰", "什", "麼", "妳", "好",
         "我", "海", "學", "的", "12", "一", "年", "有", "幾", "個", "月", "，"]
CFG = dict(vocab_size=len(VOCAB), d_model=16, d_ff=32, num_heads=2, num_layers=2,
           max_seq_len=24)


def write_checkpoint(d, seed=0):
    """A random model in nami-lm's model_weights.json / tokenizer_vocab.json format."""
    prev = ng.set_default_dtype(np.float32)
    try:
        m = NamiShaped(**CFG, seed=seed)
    finally:
        ng.set_default_dtype(prev)
    L = lambda t: t.data.tolist()
    state = {"config": CFG, "token_emb": L(m.token_emb.weight), "pos_emb": L(m.pos_emb),
             "out_proj": None, "head_w1": L(m.head.layers[0].W),
             "head_w2": L(m.head.layers[2].W), "blocks": []}
    for b in m.blocks:
        state["blocks"].append({
            "ln1_g": L(b.ln1.gamma), "ln1_b": None, "ln2_g": L(b.ln2.gamma), "ln2_b": None,
            "Wq": L(b.mha.Wq.W), "Wk": L(b.mha.Wk.W), "Wv": L(b.mha.Wv.W),
            "Wo": L(b.mha.Wo.W), "Wq_b": None, "Wk_b": None, "Wv_b": None, "Wo_b": None,
            "ff_w1": L(b.ff.w1.W), "ff_gate": L(b.ff.gate.W), "ff_w2": L(b.ff.w2.W)})
    Path(d, "model_weights.json").write_text(json.dumps(state), encoding="utf-8")
    Path(d, "tokenizer_vocab.json").write_text(
        json.dumps({"name": "WordTokenizer", "vocab": VOCAB}, ensure_ascii=False), encoding="utf-8")
    rows = [{"q": "Nami 是誰？", "a": "Nami"}, {"q": "Ryan的生日？", "a": "secret"}]
    Path(d, "phase0_qa.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")


QUESTIONS = ["Nami是誰？", "妳好", "Kaspa是什麼", "一年有幾個月？", "我學海的？", "zzz", "nami 是誰啊？"]


class TestTextPipeline(unittest.TestCase):
    def test_tokenizer(self):
        tok = N.WordTokenizer(VOCAB)
        self.assertEqual(tok._tokenize("Nami是12個？ab"), ["Nami", "是", "12", "個", "？", "ab"])
        self.assertEqual(tok.encode("Nami是誰xyz？"), [4, 6, 7, 1])     # unknown dropped
        self.assertEqual(tok.decode([4, 6, 7]), "Nami是誰")

    def test_normalize_and_pick(self):
        self.assertEqual(N.normalize("nami是誰啊？"), "Nami是誰？")
        self.assertEqual(N.normalize("那米是誰呢啊"), "Nami是誰")
        self.assertEqual(N.despace("Nami 是 誰"), "Nami是誰")
        known = {"Nami 是誰？"}
        self.assertEqual(N.pick_prompt("Nami 是誰？", known), "Nami 是誰？")   # spaced form known
        self.assertEqual(N.pick_prompt("Kaspa 是？", known), "Kaspa是？")      # unknown: de-spaced
        self.assertEqual(N.pick_prompt("Nami 是誰？", set()), "Nami是誰？")

    def test_trim(self):
        self.assertEqual(N.trim_answer("我是 nami-lm。後面不要"), "我是 nami-lm。")
        self.assertEqual(N.trim_answer("我喜歡學 — 別的"), "我喜歡學")
        self.assertEqual(N.trim_degen("我喜歡喜歡喜歡海"), "我喜歡喜歡喜歡海")
        self.assertEqual(N.trim_degen("好好好的答案啊"), "")
        self.assertEqual(N.trim_degen("我是海洋小魚小魚在游"), "我是海洋小魚")

    def test_known_questions_skip_private(self):
        with tempfile.TemporaryDirectory() as d:
            write_checkpoint(d)
            self.assertEqual(N.known_questions(d), {"Nami 是誰？"})

    def test_hit_v2_and_score(self):
        self.assertTrue(N.hit_v2("一年有12個月", ["12"]))
        self.assertFalse(N.hit_v2("1142", ["4"]))
        self.assertTrue(N.hit_v2("用 blockdag", ["BlockDAG"]))
        items = [("a", ["x"], "para-k"), ("b", ["y"], "para-j"), ("c", ["z"], "unknown")]
        r = N.score_v2(items, ["x!", "no", "z"])
        self.assertEqual((r["exam2_total"], r["exam2_all"]), (2, 3))
        self.assertEqual(r["by_kind"], {"para": [1, 2], "unknown": [1, 1]})

    def test_exam2_items_read_as_data(self):
        src = ('"""doc"""\n_IDK = ["不知道"]\nPARA = [("para-x", ["k"], ["q1", "q2"]),\n'
               '        ("para-y", _IDK, ["q2", "q3"])]\nSINGLE = [("unknown", _IDK, "q4"),'
               ' ("everyday", ["7"], "q1")]\nimport os\nos.remove("never-run")\n')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "exam2_items.py")
            p.write_text(src, encoding="utf-8")
            self.assertEqual(N.exam2_items(p), [
                ("q1", ["k"], "para-x"), ("q2", ["k"], "para-x"),
                ("q3", ["不知道"], "para-y"), ("q4", ["不知道"], "unknown")])


class TestServerPreprocessing(unittest.TestCase):
    """Cases from nami-lm tests/test_prompt_extract.py (same function, copied)."""
    MAIL = ("──── From: X (question) ────\nSubject: Nami是誰？\n妳是誰？\n"
            "[Payload: {\"a\": 1}]\n[Reply: orca orchestration reply --id msg_c66f --body '...']\n"
            "────────────\n\n[Agent mail. Status never wakes.]")

    def test_user_says(self):
        note = "[Orca: if you asked your owner a question, put it on an item.]"
        for text, want in [
            ("Kaspa是什麼？", "Kaspa是什麼？"),
            (note + "\n\nQQ", "QQ"),
            ("[Orca: items:\n#3 Pick]\n<<<\nchat:abc\n>>>\nRyan是誰？", "Ryan是誰？"),
            ("Kaspa是什麼？\n<system-reminder>\nmode changed\n</system-reminder>", "Kaspa是什麼？"),
            ("Kaspa是什麼？\n\n[Orca: memory.]\n<<<\n# Memory\n>>>", "Kaspa是什麼？"),
            (self.MAIL, "妳是誰？"),
            (note + "\n" + self.MAIL, "妳是誰？"),
        ]:
            self.assertEqual(S.user_says(text), want)

    def test_last_user_only_and_capped(self):
        long_q = "請問" * 60 + "Kaspa是什麼？"
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "old"},
                {"role": "assistant", "content": "a"}, {"role": "user", "content": long_q}]
        self.assertEqual(S.last_user_text(msgs), long_q[-48:])
        self.assertEqual(S.last_user_text([{"role": "user", "content": [
            {"type": "text", "text": "妳好"}, {"type": "image_url", "image_url": {}}]}]), "妳好")
        self.assertEqual(S.last_user_text([{"role": "assistant", "content": "x"}]), "")


class TestGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        write_checkpoint(cls.tmp.name)
        cls.cpu = N.Chat(cls.tmp.name, "cpu", 1)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reference(self, q):
        """web_chat.chat() written out step by step with plain model calls."""
        c = self.cpu
        ids = c.prompt_ids(q)
        if not ids:
            return N.NO_WORDS
        s, out = N.gen_settings(), list(ids)
        for _ in range(s["max_new"]):
            if len(out) >= c.max_seq_len:
                break
            prev = ng.set_default_dtype(np.float32)
            try:
                logits = c.model(np.asarray(out)[None, :]).data[0]
            finally:
                ng.set_default_dtype(prev)
            nxt = N.pick_next(logits[-1].copy(), out, len(ids), s)
            out.append(nxt)
            if nxt == c.eos_id:
                break
        raw = c.tok.decode(out[len(ids):]).replace(N.EOS, "")
        return N.trim_answer(raw) or N.NO_ANSWER

    def test_cpu_matches_reference(self):
        want = [self.reference(q) for q in QUESTIONS]
        self.assertEqual(self.cpu.answers(QUESTIONS), want)
        self.assertGreater(len(set(want)), 2)               # the test model says different things

    def test_batched_slots_same_as_one_by_one(self):
        c = N.Chat(self.tmp.name, "cpu", 3)                 # 3 slots, refilled as items finish
        self.assertEqual(c.answers(QUESTIONS), self.cpu.answers(QUESTIONS))

    def test_padded_selected_graph_matches_exact_length(self):
        """The (B, T) graph with padding + one-hot pick == the exact-length forward."""
        dl = N.DeviceLogits(self.cpu.model, self.cpu.cfg, batch=4, backend="numpy")
        seqs = [[4, 6, 7, 1], [10, 11], [5, 6, 8, 9, 1, 12, 13], list(range(1, 24))]
        got = dl(seqs + seqs[:1])                           # 5 seqs: two calls of 4
        want = self.cpu.logits(seqs + seqs[:1])
        for g, w in zip(got, want):
            np.testing.assert_allclose(g, w, rtol=0, atol=1e-5)

    def test_server_round_trip(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.Server(self.cpu).handler())
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"

            def post(body):
                r = urllib.request.Request(url + "/v1/chat/completions",
                                           json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(r) as resp:
                    return resp.read().decode("utf-8")
            body = {"messages": [{"role": "user", "content": "[Orca: note]\n妳好"}]}
            got = json.loads(post(body))["choices"][0]["message"]["content"]
            self.assertEqual(got, self.reference("妳好").lstrip("？? "))
            sse = post(dict(body, stream=True))
            self.assertTrue(sse.endswith("data: [DONE]\n\n"))
            self.assertIn(json.dumps(got, ensure_ascii=False), sse)
            with urllib.request.urlopen(url + "/v1/models") as resp:
                self.assertEqual(json.load(resp)["data"][0]["id"], "nami-lm")
            with self.assertRaises(urllib.error.HTTPError) as e:
                post({"messages": []})
            self.assertEqual(e.exception.code, 400)
            e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()

    SEQ = [4, 6, 7, 1, 10, 11, 5, 9, 12, 3, 2, 8]

    def kv_rows(self, kv, prefill_len=0):
        """Logits rows of SEQ's prefixes from a KV cache in slot 1 of 3, with
        the other slots busy/idle; the first prefill_len tokens in one call."""
        rows = []
        if prefill_len:
            rows.append(kv.prefill(1, self.SEQ[:prefill_len]))
        for p in range(prefill_len, len(self.SEQ)):
            rows.append(kv([None, self.SEQ[p], 2], [0, p, p])[1])
        return rows

    def test_kv_cache_matches_full_forward(self):
        """numpy backend (BLAS sums differ by M, so close, not bitwise)."""
        full = N.DeviceLogits(self.cpu.model, self.cpu.cfg, batch=1, backend="numpy")
        want = full([self.SEQ[:k + 1] for k in range(len(self.SEQ))])
        for pre in (0, 5):
            kv = N.KVCache(self.cpu.model, self.cpu.cfg, 3, "numpy", prefill=pre > 0)
            for g, w in zip(self.kv_rows(kv, pre), want[max(pre - 1, 0):]):
                np.testing.assert_allclose(g, w, rtol=0, atol=1e-5)

    def test_kv_answers_same_as_no_cache(self):
        want = self.cpu.answers(QUESTIONS)
        want_ids = self.cpu.last_ids
        for batch, prefill in ((1, None), (1, False), (3, False), (3, True)):
            c = N.Chat(self.tmp.name, "numpy", batch, kv=True, prefill=prefill)
            self.assertEqual(c.answers(QUESTIONS), want, (batch, prefill))
            self.assertEqual(c.last_ids, want_ids)

    def test_inplace_needs_a_single_elementwise_consumer(self):
        from numpy_grad_compiler import trace
        from numpy_grad_compiler.device import DeviceGraph
        prev = ng.set_default_dtype(np.float32)
        try:
            x, s = ng.Tensor(np.zeros((2, 3), np.float32)), ng.Tensor(np.ones((2, 3), np.float32))
            g = trace(lambda a, b: [a * b + 1.0, a * 2.0], [x, s])
        finally:
            ng.set_default_dtype(prev)
        from numpy_grad_compiler.fuse import fuse
        ir = fuse(g.ir)                                # a * b + 1.0 is one fused node
        with self.assertRaises(ValueError):           # x0 has two consumers
            DeviceGraph._check_inplace(ir, [(0, 0)])
        with self.assertRaises(ValueError):           # output 1 does not read x1
            DeviceGraph._check_inplace(ir, [(1, 1)])
        self.assertEqual(DeviceGraph._check_inplace(ir, [(0, 1)]), {ir["outputs"][0]: "x1"})

    @unittest.skipUnless(os.environ.get("NGC_TEST_OPENCL") and opencl_available(),
                         "set NGC_TEST_OPENCL=1 (needs pyopencl and a device)")
    def test_opencl_kv_cache_is_bitwise_the_full_graph(self):
        full = N.DeviceLogits(self.cpu.model, self.cpu.cfg, batch=1, backend="opencl")
        want = full([self.SEQ[:k + 1] for k in range(len(self.SEQ))])
        for pre in (0, 5):
            kv = N.KVCache(self.cpu.model, self.cpu.cfg, 3, "opencl", prefill=pre > 0)
            for g, w in zip(self.kv_rows(kv, pre), want[max(pre - 1, 0):]):
                np.testing.assert_array_equal(g, w)
        for batch, prefill in ((1, True), (3, False)):
            gpu = N.Chat(self.tmp.name, "opencl", batch, kv=True, prefill=prefill)
            self.assertEqual(gpu.answers(QUESTIONS), self.cpu.answers(QUESTIONS))

    @unittest.skipUnless(os.environ.get("NGC_TEST_OPENCL") and opencl_available(),
                         "set NGC_TEST_OPENCL=1 (needs pyopencl and a device)")
    def test_opencl_logits_and_answers(self):
        dl = N.DeviceLogits(self.cpu.model, self.cpu.cfg, batch=4, backend="opencl")
        seqs = [[4, 6, 7, 1], [10, 11], list(range(1, 24))]
        for g, w in zip(dl(seqs), self.cpu.logits(seqs)):
            np.testing.assert_allclose(g, w, rtol=0, atol=1e-5 * max(1.0, np.abs(w).max()))
        gpu = N.Chat(self.tmp.name, "opencl", 4)
        self.assertEqual(gpu.answers(QUESTIONS), self.cpu.answers(QUESTIONS))


@unittest.skipUnless(os.environ.get("NAMI_LM_DIR"), "set NAMI_LM_DIR to a nami-lm checkpoint dir")
class TestRealCheckpoint(unittest.TestCase):
    QS = ["妳是誰？", "Nami是誰？", "Kaspa是什麼？", "現在幾點？"]

    def test_backends_agree(self):
        d = os.environ["NAMI_LM_DIR"]
        cpu = N.Chat(d, "cpu", 1).answers(self.QS)
        self.assertTrue(cpu[0].startswith("我是 nami-lm"), cpu[0])
        if os.environ.get("NGC_TEST_OPENCL") and opencl_available():
            self.assertEqual(N.Chat(d, "opencl", 4).answers(self.QS), cpu)
            self.assertEqual(N.Chat(d, "opencl", 1, kv=True).answers(self.QS), cpu)
            self.assertEqual(N.Chat(d, "opencl", 4, kv=True).answers(self.QS), cpu)


if __name__ == "__main__":
    unittest.main()
