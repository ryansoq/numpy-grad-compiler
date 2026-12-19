"""A/B: nami-lm's nightly with numpy-grad's trainer (arm A) vs the compiler's GPU trainer (arm B).

    python benchmarks/nami_ab.py setup --src <nami-lm checkout> --out D:/nami-lm-compiler-runs/ab-20261219
    <nami-lm venv python> benchmarks/nami_ab.py run --arm A --out ...  [--budget-min 17]
    <nami-lm venv python> benchmarks/nami_ab.py run --arm B --out ... --epochs <arm A's epochs>

setup copies the checkout (code, data, .deps, runs/best, runs/stage1, runs/floor.json,
experiments.jsonl; not .git / .venv / logs / other runs / STOP) once per arm, and
puts runs/best/phase0_qa.jsonl in data/ as the frozen QA corpus. The source is
only read.

run imports the arm copy's own nightly.py and calls its main() with
--no-synth --stage1 runs/stage1: the same corpus filter, cool-down, eval.py,
exam v1/v2 for new and runs/best, fluency, decide() and history as the real
nightly. The one change is nightly.sh for the train.py command: it runs under
gpu_run.py (D:/gpu-train.lock, <= --gpu-minutes, temperature stop) and, in arm B,
is replaced by `python -m numpy_grad_compiler.nami_train --epochs N` (same env,
same outputs). Everything is written inside the arm copy.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPILER_PY = ROOT / ".venv" / "Scripts" / "python.exe"
SKIP = {".git", ".venv", "logs", "runs", "__pycache__", ".pytest_cache", "STOP", "paused",
        "model_weights.json", "tokenizer_vocab.json"}


def setup(src: Path, out: Path):
    for arm in ("A", "B"):
        d = out / f"arm{arm}"
        if d.exists():
            raise SystemExit(f"{d} exists")
        d.mkdir(parents=True)
        for p in src.iterdir():
            if p.name in SKIP:
                continue
            if p.is_dir():
                shutil.copytree(p, d / p.name, ignore=shutil.ignore_patterns(
                    "__pycache__", ".git"))
            else:
                shutil.copy2(p, d / p.name)
        (d / "runs").mkdir()
        (d / "logs").mkdir()
        for r in ("best", "stage1"):
            shutil.copytree(src / "runs" / r, d / "runs" / r)
        shutil.copy2(src / "runs" / "floor.json", d / "runs" / "floor.json")
        shutil.copy2(src / "runs" / "best" / "phase0_qa.jsonl", d / "data" / "phase0_qa.jsonl")
        # the repo root holds runs/best (what nightly leaves there)
        for f in ("model_weights.json", "tokenizer_vocab.json"):
            shutil.copy2(src / "runs" / "best" / f, d / f)
        print(f"set up {d}")


def run(out: Path, arm: str, budget_min: float, epochs: int | None, gpu_minutes: float,
        label: str | None):
    d = (out / f"arm{arm}").resolve()
    os.chdir(d)
    sys.path.insert(0, str(d))
    import nightly                                       # the arm copy's nightly.py
    assert Path(nightly.__file__).resolve().parent == d, nightly.__file__
    real_sh = nightly.sh

    def sh(cmd, log, env, timeout=None):
        if "train.py" not in [Path(str(c)).name for c in cmd]:
            return real_sh(cmd, log, env, timeout)
        env = dict(env, NGC_WORKER=os.environ.get(
            "NGC_WORKER", "numpy-grad-compiler v1b worker (task_3593514213a5)") + f" nami A/B arm {arm}")
        if arm == "B":
            if epochs is None:
                raise SystemExit("arm B needs --epochs")
            cmd = [str(COMPILER_PY), "-u", "-m", "numpy_grad_compiler.nami_train",
                   "--epochs", str(epochs)]
            env["PYTHONPATH"] = str(ROOT)
        wrapped = [str(COMPILER_PY), "-u", str(HERE / "gpu_run.py"), "--minutes",
                   str(gpu_minutes), "--"] + [str(c) for c in cmd]
        return real_sh(wrapped, log, env, timeout)

    nightly.sh = sh
    sys.argv = ["nightly.py", "--no-synth", "--stage1", "runs/stage1", "--budget-min",
                str(budget_min), "--label", label or f"ab-{arm}", "--save-run", f"ab-{arm}"]
    rc = nightly.main()
    print(json.dumps({"arm": arm, "rc": rc}))
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "run"])
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=["A", "B"])
    ap.add_argument("--budget-min", type=float, default=17.0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--gpu-minutes", type=float, default=19.5)
    ap.add_argument("--label")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup(a.src.resolve(), a.out)
    else:
        sys.exit(run(a.out, a.arm, a.budget_min, a.epochs, a.gpu_minutes, a.label))


if __name__ == "__main__":
    main()
