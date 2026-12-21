"""v1: a short real run, compiler trainer vs numpy-grad's trainer, equal steps.

    python benchmarks/train_compare.py run --impl numpy-grad --steps 600 --out runs/v1/ng_cpu.json ...
    python benchmarks/train_compare.py run --impl compiler-gpu --steps 600 --out runs/v1/gpu.json ...
    python benchmarks/train_compare.py compare runs/v1/ng_cpu.json runs/v1/gpu.json

Same init (train_data.nami_model, seed 42: GPTMini's init), same batches (seed 1,
B=8 windows of 64 tokens from the stories corpus, runs/best vocab), nami-lm's
step: weighted CE (w = 1), clip_grad_norm_ 0.5, AdamW(betas 0.9/0.999, eps
1e-8, wd 0.02), lr 2e-3 with a linear warmup over the first 100 steps.

  numpy-grad     numpy-grad eager on the CPU: the reference trainer
  numpy-grad-cl  numpy-grad's own OpenCL trainer (nami-lm NAMI_DEVICE=cl)
  compiler-cpu   training IR on the CPU (bit-for-bit numpy-grad, slower)
  compiler-gpu   the v1 device trainer
GPU impls take D:/gpu-train.lock (gpu_session.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from train_data import batches, load_vocab, nami_model, windows  # noqa: E402

HP = dict(lr=2e-3, weight_decay=0.02, max_norm=0.5)
WARMUP = 100


def lr_at(k):
    return HP["lr"] * min(1.0, (k + 1) / WARMUP)


def run(a):
    from numpy_grad_compiler._ng import ng
    from numpy_grad_compiler.training import TrainGraph, numpy_grad_step
    tok = load_vocab(a.model_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    win = windows(a.data, tok, a.seq, max_chars=2e6,
                  cache=Path(a.out).parent / f"windows_{a.seq}_2M.npy")
    held = win[-64:]                         # a fixed held-out set (never in the batches)
    win = win[:-64]
    B, T = a.batch, a.seq
    model = nami_model(tok.vocab_size, seq=T)
    w = np.ones((B, T), np.float32)
    it = batches(win, B, seed=1)
    losses = []
    session = None
    if a.impl in ("compiler-gpu", "numpy-grad-cl"):
        from gpu_session import GpuSession
        session = GpuSession(f"numpy-grad-compiler v1 worker (task_aa38d80330a6): "
                             f"train_compare {a.impl}", minutes=a.minutes).__enter__()
    try:
        t0 = time.perf_counter()
        if a.impl.startswith("compiler"):
            tg = TrainGraph(model, B, T)
            tr = tg.gpu_trainer(**HP) if a.impl == "compiler-gpu" else tg.cpu_trainer(**HP)
            for k in range(a.steps):
                x, y = next(it)
                r = tr.step(x, y, w, lr=lr_at(k))
                if a.impl == "compiler-cpu":
                    losses.append(r)
                if session and k % 50 == 49:
                    session.check()
            if a.impl == "compiler-gpu":
                losses = tr.losses()  # pyright: ignore[reportAttributeAccessIssue]
            params = tr.param_values()
        else:
            prev = ng.set_default_dtype(np.float32)
            try:
                if a.impl == "numpy-grad-cl":
                    ng.cl.enable("all")
                    model.to("cl")
                opt = ng.nn.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
                for k in range(a.steps):
                    x, y = next(it)
                    losses.append(numpy_grad_step(model, opt, x, y, w, max_norm=HP["max_norm"],
                                                  lr=lr_at(k)))
                    if session and k % 50 == 49:
                        session.check()
                    if k % 100 == 99:
                        print(f"  step {k + 1}: {np.mean(losses[-100:]):.4f}", flush=True)
                if a.impl == "numpy-grad-cl":
                    model.to("cpu")
                    ng.cl.disable()
            finally:
                ng.set_default_dtype(prev)
            from numpy_grad_compiler.trace import named_params
            params = {k: v.data for k, v in named_params(model).items()}
        dt = time.perf_counter() - t0
    finally:
        if session:
            session.__exit__(None, None, None)
    # held-out loss with the final weights, on the CPU with numpy-grad (same code for every impl)
    held_loss = eval_loss(params, tok.vocab_size, T, held)
    res = {"impl": a.impl, "steps": a.steps, "batch": B, "seq": T, "hp": HP, "warmup": WARMUP,
           "seconds": round(dt, 2), "tokens_per_s": round(a.steps * B * T / dt, 1),
           "held_out_loss": held_loss, "losses": [round(float(v), 6) for v in losses]}
    Path(a.out).write_text(json.dumps(res), encoding="utf-8")
    print(f"{a.impl}: {a.steps} steps in {dt:.1f} s, loss {np.mean(losses[:20]):.4f} -> "
          f"{np.mean(losses[-50:]):.4f} (last 50), held-out {held_loss:.4f}")


def eval_loss(params, V, T, held):
    from numpy_grad_compiler._ng import ng
    from numpy_grad_compiler.trace import named_params
    m = nami_model(V, seq=T)
    named = named_params(m)
    for k, v in params.items():
        named[k].data = np.asarray(v, np.float32).reshape(named[k].shape).copy()
    prev = ng.set_default_dtype(np.float32)
    try:
        tot = []
        for i in range(0, len(held), 8):
            x, y = held[i:i + 8, :-1], held[i:i + 8, 1:]
            tot.append(float(ng.ops.cross_entropy_loss(m(x), y).data))
        return round(float(np.mean(tot)), 5)
    finally:
        ng.set_default_dtype(prev)


def compare(paths):
    rs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    n = min(len(r["losses"]) for r in rs)
    base = np.array(rs[0]["losses"][:n])
    print(f"{'impl':16s} {'s':>8s} {'tok/s':>9s} {'loss@1-20':>10s} {'last 50':>9s} "
          f"{'held-out':>9s} {'max |d| vs 1st':>15s} {'mean |d| last 100':>18s}")
    for r in rs:
        L = np.array(r["losses"][:n])
        d = np.abs(L - base)
        print(f"{r['impl']:16s} {r['seconds']:8.1f} {r['tokens_per_s']:9.1f} {L[:20].mean():10.4f} "
              f"{L[-50:].mean():9.4f} {r['held_out_loss']:9.4f} {d.max():15.2e} {d[-100:].mean():18.2e}")
    for k in (0, 1, 9, 99, n // 2, n - 1):
        if k < n:
            print(f"  step {k + 1:5d}: " + "  ".join(f"{r['impl']}={r['losses'][k]:.5f}" for r in rs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--impl", required=True,
                   choices=["numpy-grad", "numpy-grad-cl", "compiler-cpu", "compiler-gpu"])
    r.add_argument("--model-dir", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--steps", type=int, default=600)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--seq", type=int, default=64)
    r.add_argument("--minutes", type=float, default=15)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("paths", nargs="+")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a.paths)


if __name__ == "__main__":
    main()
