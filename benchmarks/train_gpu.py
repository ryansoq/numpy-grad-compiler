"""v1: tokens/s of a whole nami-lm training step on the GPU, and per-kernel times.

    python benchmarks/train_gpu.py --model-dir <nami-lm runs/best> \
        --data <nami-lm>/data/tinystories_zh/stories_zh_tw.jsonl --out runs/v1

Takes D:/gpu-train.lock for the whole run (gpu_session.py: 09:00-18:30 only,
<= --minutes, stop at 95 C). For each --batch: build the step (trace ->
backward -> fuse -> plan), --warmup steps, then --steps timed steps on real
windows of 64 tokens (forward + backward + clip 0.5 + AdamW wd 0.02, nami-lm's
settings), waiting for the queue at the end. tokens/s counts the B*T predicted
tokens per step. Then one profiled step (OpenCL events, median of --profile-runs)
-> timings.json (bundle-format.md appendix A, "device": "gpu").
--ng-cl-steps N also times numpy-grad's own OpenCL trainer (what nami-lm's
train.py runs with NAMI_DEVICE=cl) on the same batches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from gpu_session import GpuSession  # noqa: E402
from train_data import batches, load_vocab, nami_model, windows  # noqa: E402

HP = dict(lr=2e-3, weight_decay=0.02, max_norm=0.5)


def compiler_hash():
    h = hashlib.sha256()
    for p in sorted((HERE.parent / "numpy_grad_compiler").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()


def phase_of(members):
    if any(m.startswith("g") for m in members):
        return "backward"
    return "forward"


def timings_json(dev, tg, prof_runs, tokens_per_s, batch, seq):
    """bundle-format appendix A, device profiling. members: training-IR ids
    (forward t*, backward g*); steps of the optimizer have no members."""
    body = {n["id"]: [m["id"] for m in n["attr"]["body"]] for n in tg.fused["nodes"]
            if n["op"] == "fused"}
    per = {}
    for run in prof_runs:
        for k, (name, ms) in enumerate(run):
            per.setdefault((k, name), []).append(ms)
    fusion = [f for f in dev.fusion if f["kind"] not in ("view",)]
    steps = []
    for (k, name), ms in sorted(per.items()):
        if k < len(fusion):
            f = fusion[k]
            members = [m for c in f["covers"] for m in body.get(c, [c])]
            kind, phase = f["kind"], phase_of(members)
        else:
            members, kind, phase = [], "kernel", "optimizer"
        steps.append({"step": k, "kind": kind, "name": name, "phase": phase,
                      "members": members, "ms": round(statistics.median(ms), 4)})
    total = sum(s["ms"] for s in steps)
    by_phase = {}
    for s in steps:
        by_phase[s["phase"]] = round(by_phase.get(s["phase"], 0) + s["ms"], 4)
    return {"format": "ng-timings", "timings_version": 1,
            "graph": "train", "bundle": None, "compiler": compiler_hash(),
            "backend": "opencl-train", "device": "gpu", "clock": "opencl-events",
            "stat": "median", "runs": len(prof_runs), "unit": "ms",
            "batch": batch, "seq": seq, "total_ms": round(total, 4), "by_phase": by_phase,
            "n_kernels": len(steps), "tokens_per_s": round(tokens_per_s, 1), "steps": steps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, nargs="+", default=[8])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--profile-runs", type=int, default=5)
    ap.add_argument("--ng-cl-steps", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--chars", type=float, default=22e6, help="corpus size for the estimate")
    ap.add_argument("--out", default="runs/v1")
    a = ap.parse_args()

    from numpy_grad_compiler.opencl import OpenCLBackend
    from numpy_grad_compiler.training import TrainGraph
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_vocab(a.model_dir)
    win = windows(a.data, tok, a.seq, max_chars=2e6, cache=out / f"windows_{a.seq}_2M.npy")
    print(f"vocab {tok.vocab_size}, {len(win)} windows of {a.seq + 1} tokens")
    results = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "hp": HP, "seq": a.seq, "runs": []}
    graphs = {}
    for B in a.batch:                      # trace + backward + fuse on the CPU, before the lock
        model = nami_model(tok.vocab_size, seq=a.seq)
        t0 = time.perf_counter()
        graphs[B] = (model, TrainGraph(model, B, a.seq), time.perf_counter() - t0)
    with GpuSession("numpy-grad-compiler v1 worker (task_aa38d80330a6): train_gpu.py",
                    minutes=a.minutes) as s:
        backend = OpenCLBackend()
        for B in a.batch:
            model, tg, t_trace = graphs[B]
            t0 = time.perf_counter()
            gpu = tg.gpu_trainer(backend=backend, profile=True, **HP)
            t_build = time.perf_counter() - t0
            dev = gpu.dev
            it = batches(win, B, seed=1)
            w = np.ones((B, a.seq), np.float32)
            for _ in range(a.warmup):
                x, y = next(it)
                gpu.step(x, y, w)
            dev.losses()
            s.check()
            t0 = time.perf_counter()
            for k in range(a.steps):
                x, y = next(it)
                gpu.step(x, y, w)
                if k % 50 == 49:
                    s.check()
            losses = gpu.losses()              # waits for the queue
            dt_ = time.perf_counter() - t0
            tps = a.steps * B * a.seq / dt_
            # host side alone: time to enqueue one step with an idle queue
            enq, full = [], []
            for _ in range(30):
                x, y = next(it)
                dev.queue.finish()
                t1 = time.perf_counter()
                gpu.step(x, y, w)
                t2 = time.perf_counter()
                dev.queue.finish()
                enq.append(t2 - t1); full.append(time.perf_counter() - t1)
            prof = []
            for _ in range(a.profile_runs):
                x, y = next(it)
                prof.append(dev.profile([x, y, w]))
            tj = timings_json(dev, tg, prof, tps, B, a.seq)
            iso = dev.profile_isolated([x, y, w], repeat=10)
            for st, (nm_, ms_, wall_) in zip(tj["steps"], iso):
                assert st["name"] == nm_
                st["isolated_ms"], st["isolated_wall_ms"] = round(ms_, 4), round(wall_, 4)
            tj["isolated_total_ms"] = round(sum(m for _, m, _ in iso), 4)
            tj["isolated_wall_total_ms"] = round(sum(w_ for _, _, w_ in iso), 4)
            (out / f"timings_b{B}.json").write_text(json.dumps(tj, indent=1), encoding="utf-8")
            r = {"impl": "compiler", "batch": B, "trace_backward_fuse_s": round(t_trace, 2),
                 "build_s": round(t_build, 2), "kernels_per_step": dev.n_kernels,
                 "steps": a.steps, "ms_per_step": round(1000 * dt_ / a.steps, 3),
                 "tokens_per_s": round(tps, 1),
                 "est_min_for_chars": round(a.chars / tps / 60, 2),
                 "device_ms_per_step": tj["total_ms"], "by_phase": tj["by_phase"],
                 "isolated_device_ms": tj["isolated_total_ms"],
                 "isolated_wall_ms": tj["isolated_wall_total_ms"],
                 "host_enqueue_ms_per_step": round(1000 * statistics.median(enq), 3),
                 "one_step_wall_ms_idle_queue": round(1000 * statistics.median(full), 3),
                 "loss_first_last": [round(losses[0], 4), round(losses[-1], 4)]}
            print(json.dumps(r), flush=True)
            results["runs"].append(r)
            top = sorted(tj["steps"], key=lambda st: -st["ms"])[:12]
            for st in top:
                print(f"   {st['ms']:8.3f} ms  {st['phase']:9s} {st['name']}")
            s.check()
        if a.ng_cl_steps:
            import numpy_grad as ngm
            from numpy_grad_compiler.training import numpy_grad_step
            B = a.batch[0]
            ngm.cl.enable("all")
            model = nami_model(tok.vocab_size, seq=a.seq)
            prev = ngm.set_default_dtype(np.float32)
            try:
                model.to("cl")
                opt = ngm.nn.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
                it = batches(win, B, seed=1)
                w = np.ones((B, a.seq), np.float32)
                for _ in range(10):
                    x, y = next(it)
                    numpy_grad_step(model, opt, x, y, w, max_norm=HP["max_norm"])
                t0 = time.perf_counter()
                for k in range(a.ng_cl_steps):
                    x, y = next(it)
                    numpy_grad_step(model, opt, x, y, w, max_norm=HP["max_norm"])
                    if k % 20 == 19:
                        s.check()
                dt_ = time.perf_counter() - t0
            finally:
                ngm.set_default_dtype(prev)
                ngm.cl.disable()
            tps = a.ng_cl_steps * B * a.seq / dt_
            r = {"impl": "numpy-grad cl", "batch": B, "steps": a.ng_cl_steps,
                 "ms_per_step": round(1000 * dt_ / a.ng_cl_steps, 3), "tokens_per_s": round(tps, 1),
                 "est_min_for_chars": round(a.chars / tps / 60, 2)}
            print(json.dumps(r), flush=True)
            results["runs"].append(r)
    (out / "train_gpu.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
