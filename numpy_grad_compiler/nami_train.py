"""Train nami-lm's real model with the compiler's GPU trainer (v1b).

    cd <a nami-lm checkout>          # its train.py, data/, runs/ are used as they are
    python -m numpy_grad_compiler.nami_train [--epochs N]

A drop-in for `python train.py --auto` (what nightly.py runs): same env
(NAMI_INIT, NAMI_VOCAB, NAMI_LR, NAMI_SEED, NAMI_COSINE_EPOCHS,
NAMI_TIME_BUDGET_MIN, NAMI_CORPUS, NAMI_D_MODEL, NAMI_HEADS, NAMI_MAX_SEQ_LEN),
same corpus, tokenizer, model (nami-lm's own GPTMini class, imported from the
checkout's train.py), same init, same lr schedule (2 warm-up epochs, cosine,
floor lr * 1e-4), AdamW(wd 0.02), clip 0.5, batch 8 from length buckets, and
the SAME np.random calls in the same order, so the batches are the same
sequences in the same order as train.py's. It writes what train.py writes:
model_weights.json, tokenizer_vocab.json (in the checkout), one row of
experiments.jsonl, and the log lines nightly.py parses ("🔁 init from",
"Vocab: N tokens", "Total: ...s | loss=... | bpb=...").

What differs is only the step: forward + backward + clip + AdamW run as one
compiled graph on the GPU (train_device.TrainStep) instead of numpy-grad's
eager ops. Variable lengths: a batch of length T is padded to the next of
8 graphs (T = 8, 16, ..., 64) and up to 8 rows, with weight 0 on the padding
and the real weights scaled so the loss and gradients are the length-T,
b-row batch's (causal attention: padding after a token never changes it;
tests.test_autodiff padding test). The 8 graphs share one set of weights and
one AdamW state (TrainStep share=). The logged loss (unweighted mean CE per
batch, train.py's bpb basis) is a second graph output kept on the device and
read once per epoch (every LOG // 2 = 2048 steps in longer epochs).

--epochs N stops after N epochs (the A/B gives both arms the same tokens);
the time budget still applies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from ._ng import ng                      # first: the compiler's numpy-grad wins
from .training import GPUTrainer, TrainGraph

GRAPH_T = (8, 16, 24, 32, 40, 48, 56, 64)
BATCH = 8


def graph_len(T, max_t):
    for g in GRAPH_T:
        if g >= T:
            return min(g, max_t)
    raise ValueError(f"sequence length {T} > {GRAPH_T[-1]}")


class EpochLosses:
    """The tracked per-step values (unweighted mean CE) of one epoch.

    The device keeps only the last trainer.LOG (4096) steps in its loss ring,
    so an epoch longer than that must be read part-way: stepped() drains the
    ring every LOG // 2 steps, done() drains the rest. Epochs of at most
    LOG // 2 steps still read it once, at the end."""

    def __init__(self, trainer: GPUTrainer):
        self.trainer = trainer
        self.every = max(1, trainer.LOG // 2)
        self.values, self.pending = [], 0

    def _drain(self):
        self.trainer.losses()
        self.values += [v[0] for v in self.trainer.tracked()]
        self.pending = 0

    def stepped(self):
        self.pending += 1
        if self.pending >= self.every:
            self._drain()

    def done(self, n_steps):
        if self.pending or not self.values:
            self._drain()
        if len(self.values) != n_steps:
            raise RuntimeError(f"tracked {len(self.values)} losses for {n_steps} steps")
        return self.values


def pad_batch(batch, Tg, B=BATCH):
    """(ids, targets, w, u) for one train.py batch [(ids, w)] of equal length,
    padded to (B, Tg). w: weighted loss over the real tokens (train.py's
    mean_bt(w_b * CE_bt)); u: 1/n on the real tokens (plain mean CE)."""
    b, T = len(batch), len(batch[0][0]) - 1
    ids = np.zeros((B, Tg), np.int64)
    tg = np.zeros((B, Tg), np.int64)
    w = np.zeros((B, Tg), np.float32)
    u = np.zeros((B, Tg), np.float32)
    scale = (B * Tg) / (b * T)
    for r, (s, wt) in enumerate(batch):
        ids[r, :T] = s[:-1]
        tg[r, :T] = s[1:]
        w[r, :T] = wt * scale
        u[r, :T] = 1.0 / (b * T)
    return ids, tg, w, u


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=9999)
    ap.add_argument("--repo", default=".", help="nami-lm checkout (default: cwd)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))
    import train as nami                  # nami-lm's train.py (module only; not run)

    if os.environ.get("NAMI_CURRICULUM") == "1":
        raise SystemExit("nami_train: NAMI_CURRICULUM is not supported")
    if nami.USE_BPE:
        raise SystemExit("nami_train: BPE is not supported")
    time_budget = nami.TIME_BUDGET
    epochs, lr = a.epochs, 0.002
    np.random.seed(int(os.environ.get("NAMI_SEED", "42")))

    print("=" * 60)
    print("🌊 nami-lm trainer: numpy-grad-compiler GPU step (nami_train.py)")
    print(f"🔧 numpy_grad: {Path(ng.__file__).parent.parent}")
    print("=" * 60)
    corpus, corpus_weights = nami.load_corpus()
    print(f"📝 Corpus: {len(corpus)} chunks, "
          f"{sum(len(c.encode('utf-8')) for c in corpus):,} bytes")
    tokenizer = nami.make_tokenizer(corpus)
    print(f"📊 Vocab: {tokenizer.vocab_size} tokens (WordTokenizer — phase 0)")
    encoded_w = [(tokenizer.encode(c), w) for c, w in zip(corpus, corpus_weights)]
    encoded_w = [(ids, w) for ids, w in encoded_w if len(ids) >= 2]
    max_len = max(len(ids) for ids, _ in encoded_w)
    max_seq_len = min(max(max_len, 32), 64)
    if os.environ.get("NAMI_MAX_SEQ_LEN"):
        max_seq_len = int(os.environ["NAMI_MAX_SEQ_LEN"])
    d_model, d_ff, num_heads, num_layers = 128, 256, 8, 4
    d_model = int(os.environ.get("NAMI_D_MODEL", d_model))
    num_heads = int(os.environ.get("NAMI_HEADS", num_heads))
    model = nami.GPTMini(vocab_size=tokenizer.vocab_size, d_model=d_model, d_ff=d_ff,
                         num_heads=num_heads, num_layers=num_layers, max_seq_len=max_seq_len)
    if os.environ.get("NAMI_INIT"):
        init = nami.GPTMini.load(os.environ["NAMI_INIT"])
        mine = (tokenizer.vocab_size, d_model, d_ff, num_heads, num_layers, max_seq_len)
        theirs = (init.vocab_size, init.d_model, init.d_ff, init.num_heads,
                  init.num_layers, init.max_seq_len)
        if mine != theirs:
            raise SystemExit(f"NAMI_INIT config {theirs} != this run {mine}")
        fp = (init.tokenizer_meta or {}).get("fingerprint")
        if fp and fp != nami.vocab_fingerprint(tokenizer):
            raise SystemExit("NAMI_INIT weights were trained with a different vocab order")
        model = init
        print(f"🔁 init from {os.environ['NAMI_INIT']}")
    if os.environ.get("NAMI_LR"):
        lr = float(os.environ["NAMI_LR"])
    print(f"⚙️  d_model={d_model} d_ff={d_ff} heads={num_heads} layers={num_layers} lr={lr}")
    print(f"📊 Params: {model.param_count:,}")
    avg_bpt = sum(len(c.encode("utf-8")) for c in corpus) \
        / max(sum(len(ids) for ids, _ in encoded_w), 1)

    encoded_w = [(ids[:max_seq_len], w) for ids, w in encoded_w if len(ids) >= 2]
    buckets = {}
    for ids, w in encoded_w:
        buckets.setdefault(len(ids), []).append((ids, w))
    keys = sorted(buckets)
    n_batches = sum((len(buckets[L]) + BATCH - 1) // BATCH for L in keys)
    print(f"📦 batched: {len(keys)} length buckets, ~{n_batches} batches/epoch (size {BATCH})")

    # one graph per padded length, all sharing the weights and AdamW state
    t0 = time.time()
    need = sorted({graph_len(L - 1, max_seq_len) for L in keys})
    trainers, first = {}, None
    for Tg in need:
        tg = TrainGraph(model, BATCH, Tg, unweighted=True)
        trainers[Tg] = tg.gpu_trainer(share=first, lr=lr, weight_decay=0.02, max_norm=0.5)
        first = first or trainers[Tg]
    names = first.tg.param_order
    print(f"🖥️  device: compiler GPU step, graphs T={need}, "
          f"{first.dev.n_kernels} kernels/step at T={need[-1]}, built in {time.time() - t0:.1f}s")

    print("🏋️  Training...")
    start = time.time()
    warmup_epochs = 2
    expected_epochs = (min(epochs, max(20, int(time_budget / 240))) if time_budget else epochs)
    if os.environ.get("NAMI_COSINE_EPOCHS"):
        expected_epochs = min(epochs, int(os.environ["NAMI_COSINE_EPOCHS"]))
    print(f"📐 cosine target: {expected_epochs} epochs")
    avg_loss, epoch, curve = float("inf"), 0, []
    steps = 0
    for epoch in range(epochs):
        if epoch < warmup_epochs:
            cur_lr = lr * (epoch + 1) / warmup_epochs
        else:
            progress = min((epoch - warmup_epochs) / max(expected_epochs - warmup_epochs, 1), 1.0)
            cur_lr = lr * 0.5 * (1 + np.cos(np.pi * progress))
        cur_lr = max(cur_lr, lr * 0.0001)
        sizes, log = [], EpochLosses(first)  # pyright: ignore[reportArgumentType]  (None only with no batches)
        epoch_buckets = sorted(buckets.keys())
        np.random.shuffle(epoch_buckets)
        for L in epoch_buckets:
            seqs = buckets[L][:]
            np.random.shuffle(seqs)
            for i in range(0, len(seqs), BATCH):
                batch = seqs[i:i + BATCH]
                Tg = graph_len(L - 1, max_seq_len)
                trainers[Tg].step(*pad_batch(batch, Tg), lr=float(cur_lr))
                sizes.append(len(batch))
                steps += 1
                log.stepped()                   # drains the ring before it wraps
        unweighted = log.done(len(sizes))
        total = sum(x * n for x, n in zip(unweighted, sizes))
        avg_loss = total / max(sum(sizes), 1)
        if not math.isfinite(avg_loss):
            raise SystemExit(f"loss is {avg_loss} at epoch {epoch}")
        curve.append(round(avg_loss, 6))
        if epoch % 10 == 0 or epoch == epochs - 1:
            bpb = avg_loss / math.log(2) / avg_bpt
            print(f"  ep {epoch:4d} | loss={avg_loss:.4f} | bpb={bpb:.4f} | "
                  f"lr={cur_lr:.5f} | {time.time() - start:.1f}s", flush=True)
        if time_budget and (time.time() - start) >= time_budget:
            print(f"\n⏱️  Time budget reached ({time_budget}s)")
            break

    elapsed = time.time() - start
    print(f"⚡ compiler-gpu: {epoch + 1} epochs, {1000 * elapsed / max(steps, 1):.2f} ms/step "
          f"({steps} steps)")
    values = first.param_values()
    params = dict(zip(names, (None,) * len(names)))
    from .trace import named_params
    for n, t in named_params(model).items():
        if n in params:
            t.data = np.array(values[n], dtype=np.float32)
    final_bpb = avg_loss / math.log(2) / avg_bpt
    print(f"\n⏱️  Total: {elapsed:.1f}s | loss={avg_loss:.4f} | bpb={final_bpb:.4f}")

    print("\n🔮 Persona probe (Phase 0 gate):")
    persona_pass = 0
    for q, expected_prefix in nami.PERSONA_PROBES:
        ids = tokenizer.encode(q)
        if not ids:
            continue
        gen = model.generate(ids, max_new=20, temperature=0.01)
        completion = tokenizer.decode(gen[len(ids):])[:40]
        ok = expected_prefix in completion[:len(expected_prefix) + 4]
        persona_pass += ok
        print(f"  {'✅' if ok else '❌'} {q!r} → {completion!r}  (expect prefix '{expected_prefix}')")
    print(f"\n📊 Persona: {persona_pass}/{len(nami.PERSONA_PROBES)} pass")

    model.save(str(nami.HERE / "model_weights.json"), tokenizer=tokenizer)
    nami.save_vocab(tokenizer, nami.HERE / "tokenizer_vocab.json")
    row = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": 0, "epochs": epoch + 1,
        "elapsed_s": round(elapsed, 1), "final_loss": round(float(avg_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "trainer": "numpy-grad-compiler nami_train (GPU)", "steps": steps,
        "loss_curve": curve,
        "config": {"d_model": d_model, "d_ff": d_ff, "num_heads": num_heads,
                   "num_layers": num_layers, "max_seq_len": max_seq_len, "lr": lr,
                   "vocab_size": tokenizer.vocab_size, "params": model.param_count,
                   "tokenizer": tokenizer.name, "corpus_chunks": len(corpus),
                   "BATCH_SIZE": BATCH, "dtype": "float32", "graphs_T": need},
    }
    with open(nami.HERE / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("📝 Experiment logged")


if __name__ == "__main__":
    main()
