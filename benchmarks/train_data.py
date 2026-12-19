"""Real training data and nami-lm's model, read as data (nami-lm is not imported).

  vocab:  <model_dir>/tokenizer_vocab.json (runs/best: 5715 tokens), nami-lm's
          WordTokenizer rule (copied in numpy_grad_compiler.nami_lm)
  text:   a jsonl with "text" (or "q"/"a") rows, e.g. nami-lm's
          data/tinystories_zh/stories_zh_tw.jsonl (11.06M characters);
          each row + EOS "∎", concatenated, cut into windows of seq+1 tokens
  model:  models.NamiShaped (nami-lm's GPTMini layers) with GPTMini's init
          (np.random.seed(seed); Linear weights re-drawn as Xavier, train.py
          _apply_xavier_init_to_linears)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from numpy_grad_compiler._ng import ng
from numpy_grad_compiler.models import NamiShaped
from numpy_grad_compiler.nami_lm import WordTokenizer

EOS = "∎"


def load_vocab(model_dir):
    with open(Path(model_dir) / "tokenizer_vocab.json", encoding="utf-8") as f:
        v = json.load(f)
    return WordTokenizer(v["vocab"] if isinstance(v, dict) else v)


def windows(jsonl, tok, seq, max_chars=None, cache=None):
    """int32 array (n, seq + 1): the corpus as consecutive token windows."""
    if cache and Path(cache).exists():
        return np.load(cache)
    ids, chars = [], 0
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            text = d.get("text") or f"{d.get('q', '')}？{d.get('a', '')}"
            text = text.strip() + EOS
            ids.extend(tok.encode(text))
            chars += len(text)
            if max_chars and chars >= max_chars:
                break
    arr = np.asarray(ids, np.int32)
    n = len(arr) // (seq + 1)
    out = arr[:n * (seq + 1)].reshape(n, seq + 1)
    if cache:
        np.save(cache, out)
    return out


def nami_model(vocab_size, seed=42, d_model=128, d_ff=256, num_heads=8, num_layers=4, seq=64):
    """NamiShaped with GPTMini's init order: seed, build, Xavier re-draw of each Linear."""
    prev = ng.set_default_dtype(np.float32)
    try:
        np.random.seed(seed)
        m = NamiShaped(vocab_size, d_model, d_ff, num_heads, num_layers, seq, seed=seed)

        def reinit(lin):
            i, o = lin.W.data.shape
            lin.W.data = (np.random.randn(i, o) * np.sqrt(2.0 / (i + o))).astype(np.float32)
        reinit(m.head.layers[0]); reinit(m.head.layers[2])
        for b in m.blocks:
            for lin in (b.mha.Wq, b.mha.Wk, b.mha.Wv, b.mha.Wo, b.ff.w1, b.ff.gate, b.ff.w2):
                reinit(lin)
    finally:
        ng.set_default_dtype(prev)
    return m


def batches(win, batch, seed=0):
    """Shuffled batches of windows: (inputs (B, T), targets (B, T)) forever."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(win))
        for i in range(0, len(order) - batch + 1, batch):
            w = win[order[i:i + batch]]
            yield w[:, :-1], w[:, 1:]
