"""Time one nami-lm-shaped forward: eager vs fused.

    python benchmarks/nami_forward.py            # CPU: eager / IR replay / fused NumPy
    NGC_BACKEND=opencl python benchmarks/nami_forward.py   # also the whole graph on OpenCL
    NGC_BACKEND=opencl python benchmarks/nami_forward.py --steps --kernels 12
        # v0.1 step by step (v0 kernels -> data on device -> GEMM -> epilogue)
        # and where the device time goes

Prints median ms over --reps runs, the max |x - eager| difference, and the
max |x - float64| error (eager float32 itself is ~1.6e-5 off; see design.md).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from numpy_grad_compiler import compile_graph, run, trace          # noqa: E402
from numpy_grad_compiler.models import NAMI_SHAPE, nami_shaped     # noqa: E402
from numpy_grad_compiler._ng import ng                              # noqa: E402


def median_ms(fn, reps):
    fn()                                      # warm-up (kernel compile, caches)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def profile(g, ids, reps):
    """Eager time per op type: shows how much of a forward fusion can touch."""
    from numpy_grad_compiler.runtime import _default_dtype, _env, eager_node
    from numpy_grad_compiler.fuse import ELEMENTWISE
    per_op = {}
    with _default_dtype(g.ir):
        for _ in range(reps):
            env = _env(g.ir, g.values, [ids])
            for node in g.ir["nodes"]:
                t0 = time.perf_counter()
                env[node["id"]] = eager_node(node, env)
                per_op[node["op"]] = per_op.get(node["op"], 0.0) + time.perf_counter() - t0
    total = sum(per_op.values())
    ew = sum(v for k, v in per_op.items() if k in ELEMENTWISE)
    print(f"  eager time by op (elementwise = {100 * ew / total:.0f}% of the forward):")
    for op, t in sorted(per_op.items(), key=lambda kv: -kv[1]):
        print(f"    {op:<12} {1e3 * t / reps:7.2f} ms  {100 * t / total:4.1f}%")


def chain_micro(reps, rows=8 * 64, d_in=128, d_out=256):
    """(x @ W + b).gelu() alone: the textbook fusion case."""
    rng = np.random.default_rng(0)
    prev = ng.set_default_dtype(np.float32)
    try:
        W = ng.Tensor(rng.standard_normal((d_in, d_out)), requires_grad=True)
        b = ng.Tensor(rng.standard_normal(d_out), requires_grad=True)
        x = rng.standard_normal((rows, d_in)).astype(np.float32)
        g = trace(lambda x: (x @ W + b).gelu(), [ng.Tensor(x)], params={"W": W, "b": b})
    finally:
        ng.set_default_dtype(prev)
    return g, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--steps", action="store_true", help="OpenCL v0.1 step by step")
    ap.add_argument("--kernels", type=int, default=0, help="show the N slowest kernels")
    args = ap.parse_args()
    backends = ["eager", "numpy"]
    if os.environ.get("NGC_BACKEND") in ("opencl", "auto"):
        backends.append(os.environ["NGC_BACKEND"])

    model, ids = nami_shaped()
    prev = ng.set_default_dtype(np.float32)
    try:
        g = trace(model, [ids], params=model)
        t_direct = median_ms(lambda: model(ids), args.reps)
        ng.set_default_dtype(np.float64)
        y64 = model(ids).data                     # the "true" answer
    finally:
        ng.set_default_dtype(prev)
    (ref,) = run(g.ir, g.values, [ids])

    def line(label, ms, y):
        print(f"  {label:<34} {ms:8.2f} ms   max|diff| {np.abs(y - ref).max():.2e}"
              f"   vs f64 {np.abs(y - y64).max():.2e}")

    print(f"nami-lm shape {NAMI_SHAPE}, float32, {len(g.ir['nodes'])} IR nodes")
    line("numpy-grad eager (model(ids))", t_direct, ref)
    compiled = {}
    for name in backends:
        c = compiled[name] = compile_graph(g, backend=name)
        ms = median_ms(lambda: c(ids), args.reps)
        line(f"IR on {c.backend_name} ({c.n_fused} fused)", ms, c(ids)[0])

    c = compiled.get("opencl") or compiled.get("auto")
    if c is not None and getattr(c, "device", None) is not None and args.steps:
        from numpy_grad_compiler.device import DeviceGraph
        print("  OpenCL, v0.1 step by step:")
        dev = c.device
        c.device = None                           # v0: one kernel per fused node, copies each time
        line("v0: fused nodes only", median_ms(lambda: c(ids), args.reps), c(ids)[0])
        c.device = dev
        for label, kw in [("1: data on device, matmul on CPU", dict(matmul="host")),
                          ("2: + matmul as OpenCL GEMM", dict(epilogue=False)),
                          ("2b: + epilogue fused into GEMM", dict()),
                          ("2b with double accumulator", dict(acc="double"))]:
            d = DeviceGraph(c.backend, c.ir, c.values, **kw)
            line(label, median_ms(lambda: d(ids), args.reps), d(ids)[0])
    if c is not None and getattr(c, "device", None) is not None and args.kernels:
        import pyopencl as cl
        from numpy_grad_compiler.device import DeviceGraph
        be = c.backend
        be.queue = cl.CommandQueue(be.ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        d = DeviceGraph(be, c.ir, c.values)
        d(ids)
        runs = [d.profile(ids) for _ in range(5)]
        per = {}
        for r in runs:
            for name, ms in r:
                per.setdefault(name, []).append(ms)
        rows = sorted(((float(np.median(v)), k) for k, v in per.items()), reverse=True)
        total = sum(ms for ms, _ in rows)
        print(f"  device time per call {total:.2f} ms over {len(rows)} kernels; slowest:")
        for ms, k in rows[:args.kernels]:
            print(f"    {k:<28} {ms:6.3f} ms")

    profile(g, ids, max(1, args.reps // 4))

    g2, x = chain_micro(args.reps)
    (ref2,) = run(g2.ir, g2.values, [x])
    print(f"(x @ W + b).gelu()  x {list(x.shape)}  W {g2.ir['params'][0]['shape']}")
    for name in backends:
        c = compile_graph(g2, backend=name)
        ms = median_ms(lambda: c(x), args.reps * 5)
        diff = float(np.abs(c(x)[0] - ref2).max())
        print(f"  IR on {c.backend_name:<7} ({c.n_fused:2d} fused)   {ms:8.3f} ms   "
              f"max|diff| {diff:.2e}")


if __name__ == "__main__":
    main()
