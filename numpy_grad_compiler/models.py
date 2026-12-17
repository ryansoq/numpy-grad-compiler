"""A model with nami-lm's shapes, built from numpy_grad.nn only.

This mirrors nami-lm's GPTMini (train.py) so we can test and time a real
forward WITHOUT importing nami-lm (the repos stay separate):
  token + position embedding -> N pre-norm blocks
  (LayerNorm(bias=False) -> MHA(bias=False) ; LayerNorm -> SwiGLU)
  -> head Linear -> GELU -> Linear -> logits = x @ token_emb.T (tied)
Defaults are nami-lm's current training config.
"""

from __future__ import annotations

import numpy as np

from ._ng import ng

Tensor = ng.Tensor
nn = ng.nn

NAMI_SHAPE = dict(vocab_size=5715, d_model=128, d_ff=256, num_heads=8,
                  num_layers=4, max_seq_len=64, batch=8)


class Block(nn.Module):
    def __init__(self, d_model, d_ff, num_heads):
        self.ln1 = nn.LayerNorm(d_model, bias=False)
        self.mha = nn.MultiHeadAttention(d_model, num_heads, bias=False)
        self.ln2 = nn.LayerNorm(d_model, bias=False)
        self.ff = nn.SwiGLU(d_model, d_ff)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class NamiShaped(nn.Module):
    def __init__(self, vocab_size, d_model, d_ff, num_heads, num_layers, max_seq_len,
                 seed=0):
        np.random.seed(seed)
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = Tensor(np.random.randn(max_seq_len, d_model) * 0.02,
                              requires_grad=True)
        self.blocks = [Block(d_model, d_ff, num_heads) for _ in range(num_layers)]
        self.head = nn.Sequential(nn.Linear(d_model, d_ff, bias=False), nn.GELU(),
                                  nn.Linear(d_ff, d_model, bias=False))

    def forward(self, ids):
        from numpy_grad.ops import embedding
        B, T = ids.shape
        x = self.token_emb(ids) + embedding(self.pos_emb, np.arange(T, dtype=np.int64))
        for b in self.blocks:
            x = b(x)
        x = self.head(x)
        return x @ self.token_emb.weight.transpose(1, 0)


def nami_shaped(seed=0, **overrides):
    """(model, example token ids) in float32 with nami-lm's shapes."""
    cfg = dict(NAMI_SHAPE, **overrides)
    batch = cfg.pop("batch")
    prev = ng.set_default_dtype(np.float32)
    try:
        model = NamiShaped(**cfg, seed=seed)
    finally:
        ng.set_default_dtype(prev)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, cfg["vocab_size"], size=(batch, cfg["max_seq_len"]), dtype=np.int64)
    return model, ids
