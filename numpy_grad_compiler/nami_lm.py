"""nami-lm inference through the compiler (v0.2, KV cache v0.3): greedy generation on the GPU.

    python -m numpy_grad_compiler.nami_lm chat <model_dir> "Nami是誰？" [--no-kv]
    python -m numpy_grad_compiler.nami_lm exam <model_dir> [--exam2 exam2_items.py]
           [--backend opencl|cpu] [--batch 8] [--kv on|off|both] [--prefill auto|on|off]
           [--nami <nami-lm repo>] [--out result.json]
    python -m numpy_grad_compiler.nami_serve <model_dir> --port 18809

<model_dir> holds nami-lm's model_weights.json + tokenizer_vocab.json (+ the
phase0_qa.jsonl it was trained on), e.g. nami-lm/runs/best. Everything is read
as DATA: nami-lm is never imported (the repos stay separate), and nothing in
the model dir is written.

What is copied from nami-lm (and must follow it if nami-lm changes):
  * the model (train.py GPTMini): models.NamiShaped, same numpy_grad.nn layers;
  * the tokenizer (train.py WordTokenizer, ASCII-word / digit-run / char);
  * the serving pipeline (web_chat.chat): _normalize -> _pick_prompt (spaced or
    de-spaced form, whichever the corpus has) -> keep the last 40 tokens ->
    generate(max_new=40, temperature=0.05, rep penalty 1.6 over the last 12
    generated tokens, EOS "∎") -> _trim_answer;
  * privacy.row_is_private (corpus rows never used as known questions);
  * exam v2 scoring (exam.py score_v2 / hit_v2); the items are read from
    nami-lm's exam2_items.py with ast (literals only), not imported.

generate() in nami-lm divides by temperature, softmaxes and takes argmax, so it
is greedy (np.random is never used). We do the same host-side arithmetic on
the logits row, so the only difference between the paths is the logits.

Backends:
  cpu     numpy-grad eager, one sequence at a time at its exact length: the
          same ops in the same order as nami-lm (the reference).
  opencl  the v0.1 DeviceGraph. One graph traced once at (B, 64): sequences are
          padded to 64 (causal attention: padding after the last token cannot
          change earlier positions) and a one-hot `sel` (B, 1, 64) picks each
          sequence's last position before the head, so only (B, 1, vocab)
          logits are computed and read back. B sequences run per call (exam
          mode keeps B slots busy; a finished one is replaced by the next item).
  opencl + KV cache (v0.3, Chat(kv=True); the CLI default): decode_forward,
          one token per slot per call against a cache kept on the device;
          the same logits bits as the full graph (see decode_forward), so
          the same answers. Prompts are fed a token per call alongside the
          other slots, or (batch 1) read in one call by a prefill graph.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from ._ng import ng
from .models import NamiShaped

EOS = "∎"


# ------------------------------------------------------------------ checkpoint
class WordTokenizer:
    """nami-lm's Phase 0 tokenizer: ASCII letter runs and digit runs are one
    token each, everything else one char; unknown tokens are dropped."""

    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.token2id = {t: i for i, t in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)

    @staticmethod
    def _tokenize(text):
        tokens, i = [], 0
        while i < len(text):
            c = text[i]
            if c.isascii() and c.isalpha():
                j = i
                while j < len(text) and text[j].isascii() and text[j].isalpha():
                    j += 1
                tokens.append(text[i:j]); i = j
            elif c.isdigit():
                j = i
                while j < len(text) and text[j].isdigit():
                    j += 1
                tokens.append(text[i:j]); i = j
            else:
                tokens.append(c); i += 1
        return tokens

    def encode(self, text):
        return [self.token2id[t] for t in self._tokenize(text) if t in self.token2id]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if 0 <= i < self.vocab_size)


def load_checkpoint(model_dir):
    """(model, tokenizer, config) from nami-lm's model_weights.json (float32)."""
    d = Path(model_dir)
    with open(d / "model_weights.json", encoding="utf-8") as f:
        state = json.load(f)
    with open(d / "tokenizer_vocab.json", encoding="utf-8") as f:
        tok_state = json.load(f)
    if tok_state.get("name", "WordTokenizer") != "WordTokenizer":
        raise ValueError(f"only WordTokenizer checkpoints are supported, got {tok_state.get('name')}")
    tok = WordTokenizer(tok_state["vocab"])
    cfg = dict(state["config"])
    if cfg["vocab_size"] != tok.vocab_size:
        raise ValueError(f"vocab size mismatch: weights {cfg['vocab_size']}, vocab {tok.vocab_size}")
    if state.get("out_proj") is not None:
        raise ValueError("untied out_proj checkpoints are not supported")
    prev = ng.set_default_dtype(np.float32)
    try:
        m = NamiShaped(**cfg)
    finally:
        ng.set_default_dtype(prev)
    a = lambda v: np.asarray(v, dtype=np.float32)
    m.token_emb.weight.data = a(state["token_emb"])
    m.pos_emb.data = a(state["pos_emb"])
    m.head.layers[0].W.data = a(state["head_w1"])
    m.head.layers[2].W.data = a(state["head_w2"])
    for b, st in zip(m.blocks, state["blocks"], strict=True):
        for key in ("ln1_b", "ln2_b", "Wq_b", "Wk_b", "Wv_b", "Wo_b"):
            if st.get(key) is not None:
                raise ValueError(f"checkpoint has {key}; nami-lm's bias-free blocks expected")
        b.ln1.gamma.data = a(st["ln1_g"])
        b.ln2.gamma.data = a(st["ln2_g"])
        b.mha.Wq.W.data = a(st["Wq"])
        b.mha.Wk.W.data = a(st["Wk"])
        b.mha.Wv.W.data = a(st["Wv"])
        b.mha.Wo.W.data = a(st["Wo"])
        b.ff.w1.W.data = a(st["ff_w1"])
        b.ff.gate.W.data = a(st["ff_gate"])
        b.ff.w2.W.data = a(st["ff_w2"])
    return m, tok, cfg


# ------------------------------------------------------------------ text pipeline (web_chat.py)
_PRIVATE = re.compile(   # privacy.PRIVATE
    r"\.?secrets[/\\.]"
    r"|[\w-]+-auth\.json"
    r"|kaspa(?:test)?:q[0-9a-z]{20,}"
    r"|Ryan\s*(?:的)?\s*(?:生日|出生|住|家住|地址|電話|手機號|身分證|密碼|帳號)",
    re.IGNORECASE)


def row_is_private(d: dict) -> bool:
    return any(isinstance(t, str) and _PRIVATE.search(t) for t in (d.get("q"), d.get("a"), d.get("text")))


def known_questions(model_dir) -> set:
    """Questions of the corpus the checkpoint was trained on (phase0_qa.jsonl)."""
    out = set()
    qa = Path(model_dir) / "phase0_qa.jsonl"
    if not qa.exists():
        return out
    with open(qa, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("q") and not row_is_private(d):
                out.add(d["q"])
    return out


_PAIRS = [
    ("那米", "Nami"), ("娜米", "Nami"), ("納米", "Nami"), ("那咪", "Nami"),
    ("克勞德", "Claude"), ("卡斯巴", "Kaspa"), ("卡斯帕", "Kaspa"),
    ("威士帕", "Whisper"), ("威斯帕", "Whisper"), ("阿夸", "Aqua"),
    ("克勞克斯", "ClawX"), ("瑞恩", "Ryan"), ("萊恩", "Ryan"),
    ("ryan", "Ryan"), ("nami", "Nami"), ("kaspa", "Kaspa"),
    ("whisper", "Whisper"), ("aqua", "Aqua"), ("clawx", "ClawX"),
    ("toccata", "Toccata"), ("claude", "Claude"),
]
_PARTICLES = "啊喔哦喲呀唉呢嗯耶嘿"


def normalize(text: str) -> str:
    out = text
    for src, dst in _PAIRS:
        out = out.replace(src, dst)
    out = out.rstrip()
    while True:
        if out and out[-1] in _PARTICLES:
            out = out[:-1]
        elif len(out) >= 2 and out[-1] in "?？" and out[-2] in _PARTICLES:
            out = out[:-2] + out[-1]
        else:
            return out


def despace(text: str) -> str:
    out = re.sub(r"([A-Za-z0-9一-鿿])\s+([A-Za-z0-9一-鿿])", r"\1\2", text)
    return re.sub(r"([A-Za-z0-9一-鿿])\s+([A-Za-z0-9一-鿿])", r"\1\2", out)


def pick_prompt(q: str, known: set) -> str:
    stripped = despace(q)
    if known and q in known:
        return q
    return stripped


def trim_degen(answer: str) -> str:
    if len(answer) < 6:
        return answer
    for i in range(len(answer) - 2):
        if answer[i] == answer[i + 1] == answer[i + 2]:
            return answer[:i].rstrip()
    head = answer[:40]
    for unit_len in (4, 3, 2):
        for i in range(len(head) - 2 * unit_len):
            unit = head[i:i + unit_len]
            if not re.match(r"^[一-鿿A-Za-z0-9]+$", unit):
                continue
            j = head.find(unit, i + unit_len)
            if j != -1 and j <= i + unit_len + 12 and i >= 4:
                return answer[:j].rstrip()
    return answer.strip()


def trim_answer(answer: str) -> str:
    for sep in [" — ", "——", "─ "]:
        i = answer.find(sep)
        if i > 3:
            return trim_degen(answer[:i].rstrip())
    for stop in ["。", "！", "？", "\n"]:
        i = answer.find(stop)
        if i > 3:
            return trim_degen(answer[:i + 1])
    return trim_degen(answer.strip())


NO_WORDS = "（這個問題的字我還沒學會，問點別的？）"
NO_ANSWER = "（沒答案，再問一次？）"


# ------------------------------------------------------------------ generation
def gen_settings():
    """nami-lm's generate() defaults, with the same env overrides."""
    return dict(max_new=40, temperature=0.05,
                rep_penalty=float(os.environ.get("NAMI_REP_PENALTY", "1.6")),
                rep_window=int(os.environ.get("NAMI_REP_WINDOW", "12")),
                min_answer=int(os.environ.get("NAMI_MIN_ANSWER", "0")))


def pick_next(row, ids, n_prompt, s):
    """nami-lm generate(): one step on a logits row (float32), same arithmetic."""
    next_logits = row / max(s["temperature"], 1e-8)
    rp = s["rep_penalty"]
    if rp and rp != 1.0:
        recent = ids[max(n_prompt, len(ids) - s["rep_window"]):]
        for t in set(recent):
            if next_logits[t] > 0:
                next_logits[t] /= rp
            else:
                next_logits[t] *= rp
    e = np.exp(next_logits - next_logits.max())
    probs = e / e.sum()
    return int(np.argmax(probs))


class CpuLogits:
    """numpy-grad eager at the exact length, one sequence at a time (= nami-lm)."""
    name = "cpu"

    def __init__(self, model, cfg, batch=1):
        self.model, self.batch = model, batch

    def __call__(self, seqs):
        prev = ng.set_default_dtype(np.float32)
        try:
            return [self.model(np.asarray(s, dtype=np.int64)[None, :]).data[0, -1] for s in seqs]
        finally:
            ng.set_default_dtype(prev)


def selected_forward(model):
    """forward(ids (B,T), sel (B,1,T)) -> logits (B,1,V) at the selected position."""
    from numpy_grad.ops import embedding

    def fwd(ids, sel):
        B, T = ids.shape
        x = model.token_emb(ids) + embedding(model.pos_emb, np.arange(T, dtype=np.int64))
        for b in model.blocks:
            x = b(x)
        x = sel @ x                                   # (B,1,T) @ (B,T,d): exact row pick
        x = model.head(x)
        return x @ model.token_emb.weight.transpose(1, 0)
    return fwd


class DeviceLogits:
    """The v0.1 DeviceGraph on one (B, max_seq_len) graph; seqs padded with 0."""
    name = "opencl"

    def __init__(self, model, cfg, batch=8, backend="opencl"):
        from . import compile_graph, trace
        self.batch, self.T, self.V = batch, cfg["max_seq_len"], cfg["vocab_size"]
        ids = np.zeros((batch, self.T), np.int64)
        sel = np.zeros((batch, 1, self.T), np.float32)
        sel[:, 0, -1] = 1
        prev = ng.set_default_dtype(np.float32)
        try:
            g = trace(selected_forward(model), [ids, ng.Tensor(sel)], params=model)
        finally:
            ng.set_default_dtype(prev)
        self.graph = g
        self.compiled = compile_graph(g, backend=backend)
        if backend == "opencl" and self.compiled.device is None:
            raise RuntimeError("the graph could not be planned on the OpenCL device")
        if self.compiled.device is not None:
            self.name = f"opencl ({self.compiled.backend.device.name.strip()})"  # pyright: ignore[reportAttributeAccessIssue]
            if self.compiled.device.n_host:
                raise RuntimeError(f"{self.compiled.device.n_host} node(s) would run on the host")

    def __call__(self, seqs):
        out = []
        for k in range(0, len(seqs), self.batch):
            chunk = seqs[k:k + self.batch]
            ids = np.zeros((self.batch, self.T), np.int64)
            sel = np.zeros((self.batch, 1, self.T), np.float32)
            for r, s in enumerate(chunk):
                ids[r, :len(s)] = s
                sel[r, 0, len(s) - 1] = 1
            (logits,) = self.compiled(ids, sel)
            out += [logits[r, 0] for r in range(len(chunk))]
        return out


def decode_forward(model):
    """One token per sequence against a KV cache (B slots, cache length T):

    forward(ids (B,), pos (B,), write (B,1,1,T), keep (B,1,1,T), mask (B,1,1,T),
            K0 (B,H,hd,T), V0 (B,H,T,hd), K1, V1, ...) -> [logits (B,V), K0', V0', ...]

    The token at position pos is embedded and each layer's k/v is put into
    the cache at pos: K' = K * keep + k * write (keep/write one-hot, so every
    other position keeps its exact bits). K is stored transposed, so q @ K
    needs no transpose. Attention is MultiHeadAttention's own arithmetic over
    all T cache positions with the causal mask as an input (True after pos):
    masked scores become -1e9 as in the full forward, softmax gives them
    exactly 0, and 0 * v adds nothing. Every GEMM output element sums over K
    in the same order whatever M is, so a step gives the same bits as row pos
    of the full (B, T) forward. Activations stay 2-D (B, d) so each weight
    GEMM runs once with M = B. With T = 1 the head split/merge transposes of
    MultiHeadAttention only move data, so they are plain reshapes here."""

    def fwd(ids, pos, write, keep, mask, *cache):
        B = ids.shape[0]
        # looked up at call time: trace() swaps ng.ops functions while it runs,
        # and pos is an input here (not a constant like arange(T) in the full graph)
        x = model.token_emb(ids) + ng.ops.embedding(model.pos_emb, pos)
        T = keep.shape[-1]
        keep_v, write_v = keep.reshape(B, 1, T, 1), write.reshape(B, 1, T, 1)
        new = []
        for li, b in enumerate(model.blocks):
            mha = b.mha
            H, hd, D = mha.n_heads, mha.head_dim, mha.d_model
            h = b.ln1(x)
            q = mha.Wq(h).reshape(B, H, 1, hd)
            k = mha.Wk(h).reshape(B, H, hd, 1)
            v = mha.Wv(h).reshape(B, H, 1, hd)
            K = cache[2 * li] * keep + k * write
            V = cache[2 * li + 1] * keep_v + v * write_v
            scores = (q @ K) * (1.0 / np.sqrt(hd))
            scores = scores.masked_fill(mask, -1e9)
            attn = scores.softmax(axis=-1)
            out = (attn @ V).reshape(B, D)
            x = x + mha.Wo(out)
            x = x + b.ff(b.ln2(x))
            new += [K, V]
        x = model.head(x)
        return [x @ model.token_emb.weight.transpose(1, 0)] + new
    return fwd


def prefill_forward(model):
    """selected_forward() that also returns each layer's cache rows:
    forward(ids (P,T), sel (P,1,T)) -> [logits (P,1,V), K0 (P,H,hd,T), V0 (P,H,T,hd), ...].
    MultiHeadAttention.forward written out with the same ops in the same order
    (so the logits are the full forward's bits) to get at k^T and v."""

    def fwd(ids, sel):
        B, T = ids.shape
        x = model.token_emb(ids) + ng.ops.embedding(model.pos_emb, np.arange(T, dtype=np.int64))
        new = []
        for b in model.blocks:
            mha = b.mha
            H, hd, D = mha.n_heads, mha.head_dim, mha.d_model
            h = b.ln1(x)

            def split_heads(t):
                return t.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            q = split_heads(mha.Wq(h))
            k = split_heads(mha.Wk(h))
            v = split_heads(mha.Wv(h))
            kT = k.transpose(0, 1, 3, 2)
            scores = (q @ kT) * (1.0 / np.sqrt(hd))
            scores = scores.masked_fill(np.triu(np.ones((T, T), dtype=bool), k=1), -1e9)
            attn = scores.softmax(axis=-1)
            out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + mha.Wo(out)
            x = x + b.ff(b.ln2(x))
            new += [kT, v]
        x = sel @ x
        x = model.head(x)
        return [x @ model.token_emb.weight.transpose(1, 0)] + new
    return fwd


class KVCache:
    """decode_forward compiled once for B slots. On the device the cache is
    state: each layer's K', V' are computed in place of the K, V inputs
    (DeviceGraph inplace), are never read back, and the inputs are not
    uploaded again. Without a device (numpy/eager) it is kept on the host.

    __call__(tokens, positions): one entry per slot (None = idle slot); feeds
    each busy slot's token at its position and returns the (B, V) logits."""

    def __init__(self, model, cfg, batch=8, backend="opencl", prefill=False):
        from . import compile_graph, trace
        B, T = batch, cfg["max_seq_len"]
        H = cfg["num_heads"]
        hd = cfg["d_model"] // H
        self.batch, self.T, self.L = B, T, cfg["num_layers"]
        self.cache = []
        for _ in range(self.L):
            self.cache += [np.zeros((B, H, hd, T), np.float32), np.zeros((B, H, T, hd), np.float32)]
        prev = ng.set_default_dtype(np.float32)
        try:
            ex = [np.zeros(B, np.int64), np.zeros(B, np.int64),
                  ng.Tensor(np.zeros((B, 1, 1, T), np.float32)),
                  ng.Tensor(np.ones((B, 1, 1, T), np.float32)),
                  np.zeros((B, 1, 1, T), bool)] + [ng.Tensor(c) for c in self.cache]
            g = trace(decode_forward(model), ex, params=model)
        finally:
            ng.set_default_dtype(prev)
        self.graph = g
        state = [(1 + j, 5 + j) for j in range(2 * self.L)]     # K0' -> K0, V0' -> V0, ...
        self.compiled = compile_graph(g, backend=backend, inplace=state)
        self.dev = self.compiled.device
        self.name = f"{backend} kv"
        if backend == "opencl":
            if self.dev is None:
                raise RuntimeError("the decode graph could not be planned on the OpenCL device")
            if self.dev.n_host:
                raise RuntimeError(f"{self.dev.n_host} node(s) would run on the host")
            self.name = f"opencl kv ({self.compiled.backend.device.name.strip()})"  # pyright: ignore[reportAttributeAccessIssue]
        self.fresh = True                      # the device cache has not been uploaded yet
        self.pre = self._build_prefill(model, backend) if prefill else None
        if self.pre is not None:
            self.name += " + prefill"

    def _build_prefill(self, model, backend):
        """prefill_forward at P = 1, on the decode graph's own OpenCL context
        (so its cache rows can be copied into the decode cache on the device)."""
        from . import compile_graph, trace
        from .device import DeviceGraph
        from .fuse import fuse
        from .validate import validate
        T = self.T
        prev = ng.set_default_dtype(np.float32)
        try:
            sel = np.zeros((1, 1, T), np.float32)
            sel[0, 0, -1] = 1
            g = trace(prefill_forward(model), [np.zeros((1, T), np.int64), ng.Tensor(sel)],
                      params=model)
        finally:
            ng.set_default_dtype(prev)
        if self.dev is None:
            return compile_graph(g, backend=backend)
        validate(g.ir)
        ir = fuse(g.ir)
        validate(ir)
        dg = DeviceGraph(self.compiled.backend, ir, g.values)
        if dg.n_host:
            raise RuntimeError(f"{dg.n_host} prefill node(s) would run on the host")
        return dg

    def prefill(self, slot, prompt):
        """Put the whole prompt into slot's cache rows with one full forward;
        returns the logits row at the prompt's last position."""
        T = self.T
        ids = np.zeros((1, T), np.int64)
        ids[0, :len(prompt)] = prompt
        sel = np.zeros((1, 1, T), np.float32)
        sel[0, 0, len(prompt) - 1] = 1
        if self.dev is None:
            outs = self.pre(ids, sel)
            for j, c in enumerate(outs[1:]):
                self.cache[j][slot] = c[0]
            return np.asarray(outs[0][0, 0], np.float32)
        cl, q = self.dev.cl, self.dev.queue
        bufs = [self.dev.dev[d["id"]] for d in self.dev.ir["inputs"][5:]]
        if self.fresh:                         # the cache buffers' first (zero) contents
            for b, c in zip(bufs, self.cache):
                cl.enqueue_copy(q, b, c)
            self.fresh = False
        (logits,) = self.pre.step([ids, sel], read=[0])  # pyright: ignore[reportAttributeAccessIssue]
        for j, dst in enumerate(bufs):
            src = self.pre.buf(self.pre.ir["outputs"][1 + j])  # pyright: ignore[reportAttributeAccessIssue]
            n = src.size                       # one slot's rows: the whole P = 1 output
            cl.enqueue_copy(q, dst, src, byte_count=n, dst_offset=slot * n)
        return logits[0, 0]

    def __call__(self, tokens, positions):
        B, T = self.batch, self.T
        ids = np.zeros(B, np.int64)
        pos = np.zeros(B, np.int64)
        write = np.zeros((B, 1, 1, T), np.float32)
        mask = np.zeros((B, 1, 1, T), bool)
        for r, (t, p) in enumerate(zip(tokens, positions)):
            if t is None:                      # idle: a harmless step at position 0
                t, p = 0, 0
            ids[r], pos[r] = t, p
            write[r, 0, 0, p] = 1
            mask[r, 0, 0, p + 1:] = True
        keep = 1 - write
        if self.dev is not None:
            cache = self.cache if self.fresh else [None] * len(self.cache)
            self.fresh = False
            (logits,) = self.dev.step([ids, pos, write, keep, mask] + cache, read=[0])
        else:
            outs = self.compiled(ids, pos, write, keep, mask, *self.cache)
            logits, self.cache = outs[0], [np.asarray(c, np.float32) for c in outs[1:]]
        return logits


def generate_kv(kv, prompts, max_seq_len, eos_id, settings=None, on_step=None):
    """generate_many() with a KV cache: each call feeds every busy slot one
    token (a prompt token while the slot is still reading its prompt, then the
    token it generated last), so slot r's cache row holds positions
    0..fed-1. The logits row is used once the whole prompt is in. Same
    results as generate_many: the row at the last position is the same."""
    s = settings or gen_settings()
    results: list = [None] * len(prompts)
    todo = list(range(len(prompts)))[::-1]
    slots = [None] * kv.batch                    # [index, ids, n_prompt, steps, fed]

    def done(slot):
        idx, ids, n_prompt, steps, _ = slot
        if steps >= s["max_new"] or len(ids) >= max_seq_len:
            return True
        return (eos_id is not None and steps > 0 and ids[-1] == eos_id
                and len(ids) - n_prompt >= s["min_answer"])

    while todo or any(slots):
        for r in range(kv.batch):
            while slots[r] is None and todo:
                i = todo.pop()
                slot = [i, list(prompts[i]), len(prompts[i]), 0, 0]
                if done(slot) or not slot[1]:
                    results[i] = slot[1]
                    continue
                if kv.pre is not None:           # whole prompt in one call
                    row = kv.prefill(r, slot[1])
                    slot[4] = len(slot[1])
                    slot[1].append(pick_next(np.array(row, np.float32), slot[1], slot[2], s))
                    slot[3] += 1
                    if on_step:
                        on_step()
                    if done(slot):
                        results[i] = slot[1]
                        continue
                slots[r] = slot
        if not any(slots):
            continue
        rows = kv([sl[1][sl[4]] if sl else None for sl in slots],
                  [sl[4] if sl else 0 for sl in slots])
        for r, sl in enumerate(slots):
            if sl is None:
                continue
            sl[4] += 1
            if sl[4] < len(sl[1]):
                continue                         # still reading the prompt
            sl[1].append(pick_next(np.array(rows[r], np.float32), sl[1], sl[2], s))
            sl[3] += 1
            if done(sl):
                results[sl[0]] = sl[1]
                slots[r] = None
        if on_step:
            on_step()
    return results


def make_logits(model, cfg, backend, batch):
    if backend == "cpu":
        return CpuLogits(model, cfg, batch)
    return DeviceLogits(model, cfg, batch, backend)


def generate_many(logits_fn, prompts, max_seq_len, eos_id, settings=None, on_step=None):
    """Greedy generation for many prompts, keeping logits_fn.batch slots busy.
    Returns the generated ids (prompt included) per prompt, like generate()."""
    s = settings or gen_settings()
    results: list = [None] * len(prompts)
    todo = list(range(len(prompts)))[::-1]
    active = []                                   # [index, ids, n_prompt, steps]

    def done(slot):
        idx, ids, n_prompt, steps = slot
        if steps >= s["max_new"] or len(ids) >= max_seq_len:
            return True
        return (eos_id is not None and steps > 0 and ids[-1] == eos_id
                and len(ids) - n_prompt >= s["min_answer"])

    while todo or active:
        while todo and len(active) < logits_fn.batch:
            i = todo.pop()
            slot = [i, list(prompts[i]), len(prompts[i]), 0]
            if done(slot):
                results[i] = slot[1]
            else:
                active.append(slot)
        if not active:
            continue
        rows = logits_fn([a[1] for a in active])
        keep = []
        for slot, row in zip(active, rows):
            slot[1].append(pick_next(np.array(row, np.float32), slot[1], slot[2], s))
            slot[3] += 1
            if done(slot):
                results[slot[0]] = slot[1]
            else:
                keep.append(slot)
        active = keep
        if on_step:
            on_step()
    return results


class Chat:
    """web_chat.chat() over a logits backend."""

    def __init__(self, model_dir, backend="opencl", batch=1, kv=False, prefill=None):
        t0 = time.perf_counter()
        self.model, self.tok, self.cfg = load_checkpoint(model_dir)
        self.known = known_questions(model_dir)
        self.t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.kv = kv and backend != "cpu"
        if self.kv:
            self.logits = KVCache(self.model, self.cfg, batch, backend,
                                  prefill=batch == 1 if prefill is None else prefill)
        else:
            self.logits = make_logits(self.model, self.cfg, backend, batch)
        self.t_compile = time.perf_counter() - t0
        self.eos_id = self.tok.token2id.get(EOS)
        self.max_seq_len = self.cfg["max_seq_len"]

    def prompt_ids(self, question: str):
        q = pick_prompt(normalize(question).rstrip("?？") + "？", self.known)
        ids = self.tok.encode(q)
        room = max(self.max_seq_len - 24, 8)
        return ids[-room:] if len(ids) > room else ids

    def answers(self, questions, on_step=None):
        prompts = [self.prompt_ids(q) for q in questions]
        live = [i for i, p in enumerate(prompts) if p]
        gen = generate_kv if self.kv else generate_many
        calls = [0]

        def step():
            calls[0] += 1
            if on_step:
                on_step()
        gens = gen(self.logits, [prompts[i] for i in live], self.max_seq_len,
                   self.eos_id, on_step=step)
        self.last_ids = {i: g for i, g in zip(live, gens)}
        self.last_stats = dict(calls=calls[0], prompt_tokens=sum(len(prompts[i]) for i in live),
                               new_tokens=sum(len(g) - len(prompts[i]) for i, g in zip(live, gens)))
        out = [NO_WORDS] * len(questions)
        for i, g in zip(live, gens):
            raw = self.tok.decode(g[len(prompts[i]):]).replace(EOS, "")
            out[i] = trim_answer(raw) or NO_ANSWER
        return out

    def __call__(self, question: str) -> str:
        return self.answers([question])[0]


# ------------------------------------------------------------------ exam v2 (exam.py)
def _literal(node, names):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        vals = [_literal(e, names) for e in node.elts]
        return vals if isinstance(node, ast.List) else tuple(vals)
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    raise ValueError(f"not a literal: {ast.dump(node)[:80]}")


def exam2_items(path):
    """exam2_items.all_items(), read from the file's literal assignments."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = {}
    for st in tree.body:
        if (isinstance(st, ast.Assign) and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id in ("_IDK", "PARA", "SINGLE")):
            names[st.targets[0].id] = _literal(st.value, names)
    out, seen = [], set()
    for kind, kws, qs in names["PARA"]:
        for q in qs:
            if q not in seen:
                seen.add(q)
                out.append((q, kws, kind))
    for kind, kws, q in names["SINGLE"]:
        if q not in seen:
            seen.add(q)
            out.append((q, kws, kind))
    return out


def hit_v2(answer: str, keywords) -> bool:
    low = answer.lower()
    for k in keywords:
        if k.isdigit() and k.isascii():
            if re.search(rf"(?<!\d){k}(?!\d)", low):
                return True
        elif k.lower() in low:
            return True
    return False


def score_v2(items, answers):
    res = {"exam2_total": 0, "exam2_all": 0, "by_kind": {}, "answers": {}}
    for (q, kws, kind), ans in zip(items, answers):
        ok = hit_v2(ans, kws)
        res["exam2_total"] += ok
        res["exam2_all"] += 1
        k = res["by_kind"].setdefault(kind.split("-")[0], [0, 0])
        k[0] += ok
        k[1] += 1
        res["answers"][q] = ans
    return res


def find_exam2(model_dir):
    for p in [Path(model_dir).resolve(), *Path(model_dir).resolve().parents]:
        if (p / "exam2_items.py").is_file():
            return p / "exam2_items.py"
    raise FileNotFoundError("exam2_items.py not found above the model dir; pass --exam2")


class TempGuard:
    """Stop if the last row of a temps.csv log says CPU or GPU >= limit (C)."""

    def __init__(self, path, limit=95.0, every=2.0):
        self.path, self.limit, self.every, self.last, self.peak = path, limit, every, 0.0, {}

    def __call__(self):
        if not self.path or time.time() - self.last < self.every:
            return
        self.last = time.time()
        try:
            with open(self.path, "rb") as f:
                f.seek(max(0, os.path.getsize(self.path) - 600))
                lines = f.read().decode("utf-8", "replace").splitlines()
            with open(self.path, encoding="utf-8") as f:
                header = f.readline().strip().split(",")
            row = dict(zip(header, lines[-1].split(",")))
        except (OSError, IndexError):
            return
        for col in ("cpu_pkg_c", "cpu_core_max_c", "gpu_core_c", "gpu_hot_c"):
            try:
                v = float(row.get(col, "nan"))
            except ValueError:
                continue
            self.peak[col] = max(self.peak.get(col, v), v)
            if v >= self.limit:
                raise SystemExit(f"temperature guard: {col}={v} >= {self.limit} C, stopping")


def run_nami_exam(nami_repo, model_dir):
    """nami-lm's own `exam.py --v2 --quiet` (its numpy path), in a subprocess
    with nami-lm's venv. Returns (summary dict, wall seconds)."""
    import subprocess
    repo = Path(nami_repo)
    py = repo / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        py = repo / ".venv" / "bin" / "python"
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    t0 = time.perf_counter()
    p = subprocess.run([str(py), "exam.py", "--v2", "--quiet", str(model_dir)], cwd=repo,
                       env=env, capture_output=True, text=True, encoding="utf-8")
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"nami-lm exam failed:\n{p.stderr[-2000:]}")
    line = next(ln for ln in p.stdout.splitlines() if ln.startswith("exam2_summary="))
    return json.loads(line.split("=", 1)[1]), wall


def _one_exam(a, items, guard, kv):
    t0 = time.perf_counter()
    chat = Chat(a.model_dir, a.backend, a.batch, kv=kv,
                prefill=None if a.prefill == "auto" else a.prefill == "on")
    t_ready = time.perf_counter() - t0
    print(f"backend {chat.logits.name}, batch {a.batch}: load {chat.t_load:.1f} s, "
          f"compile {chat.t_compile:.1f} s, {len(items)} items", flush=True)
    t1 = time.perf_counter()
    answers = chat.answers([q for q, _, _ in items], on_step=guard)
    t_gen = time.perf_counter() - t1
    st = chat.last_stats
    res = score_v2(items, answers)
    kinds = ", ".join(f"{k} {x}/{y}" for k, (x, y) in res["by_kind"].items())
    print(f"Exam v2 ({chat.logits.name}): {res['exam2_total']}/{res['exam2_all']} ({kinds})")
    print(f"time: generate {t_gen:.2f} s, whole exam incl. load+compile {t_ready + t_gen:.2f} s; "
          f"{st['calls']} calls ({1e3 * t_gen / max(st['calls'], 1):.2f} ms each), "
          f"{st['new_tokens']} new tokens ({1e3 * t_gen / max(st['new_tokens'], 1):.2f} ms/token)")
    res.update(backend=chat.logits.name, batch=a.batch, kv=chat.kv, t_load=chat.t_load,
               t_compile=chat.t_compile, t_generate=t_gen, t_total=t_ready + t_gen,
               ms_per_call=1e3 * t_gen / max(st["calls"], 1),
               ms_per_token=1e3 * t_gen / max(st["new_tokens"], 1), **st)
    return res, chat.last_ids


def exam_main(a):
    items = exam2_items(a.exam2 or find_exam2(a.model_dir))
    guard = TempGuard(a.temps)
    if a.kv == "both":
        res, ids = _one_exam(a, items, guard, kv=False)
        res_kv, ids_kv = _one_exam(a, items, guard, kv=True)
        same = sum(res["answers"][q] == res_kv["answers"][q] for q in res["answers"])
        print(f"KV cache vs no cache: same answer on {same}/{len(items)} items, "
              f"same token ids on {sum(ids[i] == ids_kv.get(i) for i in ids)}/{len(ids)}; "
              f"generate {res['t_generate']:.2f} s -> {res_kv['t_generate']:.2f} s, "
              f"{res['ms_per_token']:.2f} -> {res_kv['ms_per_token']:.2f} ms/token")
        res["kv_run"] = {k: v for k, v in res_kv.items() if k != "answers"}
        res["kv_run"].update(same_answers=same,
                             diff={q: [res["answers"][q], res_kv["answers"][q]]
                                   for q in res["answers"] if res["answers"][q] != res_kv["answers"][q]})
    else:
        res, _ = _one_exam(a, items, guard, kv=a.kv == "on")
    res["temps_peak"] = guard.peak
    if a.nami:
        ref, wall = run_nami_exam(a.nami, a.model_dir)
        same = [q for q in res["answers"] if res["answers"][q] == ref["answers"].get(q)]
        diff = [q for q in res["answers"] if q not in same]
        print(f"nami-lm exam.py --v2: {ref['exam2_total']}/{ref['exam2_all']}, wall {wall:.1f} s")
        print(f"same answer on {len(same)}/{len(res['answers'])} items")
        kw = {q: k for q, k, _ in items}
        for q in diff:
            print(f"  DIFF {q!r}\n    nami-lm: {ref['answers'].get(q)!r} "
                  f"{hit_v2(ref['answers'].get(q, ''), kw[q])}\n"
                  f"    here:    {res['answers'][q]!r} {hit_v2(res['answers'][q], kw[q])}")
        res["nami"] = {"exam2_total": ref["exam2_total"], "exam2_all": ref["exam2_all"],
                       "by_kind": ref["by_kind"], "wall": wall, "same": len(same),
                       "diff": {q: [ref["answers"].get(q), res["answers"][q]] for q in diff}}
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("exam", "chat"):
        p = sub.add_parser(name)
        p.add_argument("model_dir")
        p.add_argument("--backend", default="opencl", choices=["opencl", "cpu", "numpy"])
        p.add_argument("--batch", type=int, default=8 if name == "exam" else 1)
        if name == "chat":
            p.add_argument("question", nargs="+")
            p.add_argument("--no-kv", action="store_true", help="recompute the whole prefix each step")
        else:
            p.add_argument("--exam2", help="nami-lm's exam2_items.py (default: found above model_dir)")
            p.add_argument("--nami", help="nami-lm repo: also run its exam.py --v2 and compare")
            p.add_argument("--temps", help="temps.csv to watch (stop at >= 95 C)")
            p.add_argument("--out", help="write the result JSON here")
            p.add_argument("--kv", default="on", choices=["on", "off", "both"],
                           help="KV cache (both: run without, then with, and compare)")
            p.add_argument("--prefill", default="auto", choices=["auto", "on", "off"],
                           help="KV: read each prompt with one full forward (auto: when batch is 1)")
    a = ap.parse_args(argv)
    if a.cmd == "exam":
        return exam_main(a)
    chat = Chat(a.model_dir, a.backend, max(a.batch, 1), kv=not a.no_kv)
    for q, ans in zip(a.question, chat.answers(a.question)):
        print(f"{q} -> {ans}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
