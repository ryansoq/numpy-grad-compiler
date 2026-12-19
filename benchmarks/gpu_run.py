"""Run commands while holding the GPU lock (gpu_session.py), one after another.

    python benchmarks/gpu_run.py --minutes 15 -- python -m unittest tests.test_autodiff ";;" python ...

Commands are separated by ";;". Each child gets NGC_GPU_LOCK_HELD=1 so scripts
that take the lock themselves skip it. The deadline and the temperature guard
are checked every 2 s; on either the running child is terminated (it is ours).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_session import GpuSession  # noqa: E402


def main():
    args = sys.argv[1:]
    minutes = 15.0
    if args[:1] == ["--minutes"]:
        minutes, args = float(args[1]), args[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    cmds, cur = [], []
    for x in args:
        if x == ";;":
            cmds.append(cur); cur = []
        else:
            cur.append(x)
    if cur:
        cmds.append(cur)
    rc = 0
    with GpuSession(os.environ.get("NGC_WORKER", "numpy-grad-compiler worker") + ": gpu_run.py",
                    minutes=minutes) as s:
        env = dict(os.environ, NGC_GPU_LOCK_HELD="1")
        for c in cmds:
            print(f"[gpu_run] {' '.join(c)}", flush=True)
            p = subprocess.Popen(c, env=env)
            try:
                while p.poll() is None:
                    time.sleep(2)
                    s.check()
            except BaseException:
                p.terminate()
                p.wait()
                raise
            rc = rc or p.returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
