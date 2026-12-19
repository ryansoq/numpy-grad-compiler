"""Shared-GPU etiquette for benchmark / training runs on this machine.

    with GpuSession("numpy-grad-compiler v1 worker", minutes=18) as s:
        ...            # call s.check() often: raises SystemExit at the deadline or >= 95 C

- only 09:00-18:30 local time;
- waits while D:/gpu-train.lock exists (someone else is on the GPU), then
  writes it with our name, start time and pid, and always deletes it (also on
  failure or Ctrl-C), but only if it is still ours;
- a deadline (each run <= 20 min) and the temperature guard of nami_lm.TempGuard
  (last row of D:/Nami/logs/temps.csv, stop at >= 95 C).
"""

from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOCK = Path(os.environ.get("NGC_GPU_LOCK", "D:/gpu-train.lock"))
COOL_S = 300          # >= 5 min between GPU runs
LAST = Path(__file__).resolve().parent.parent / ".gpu_last_release"     # our own last run
TEMPS = os.environ.get("NGC_TEMPS", "D:/Nami/logs/temps.csv")


class GpuSession:
    def __init__(self, name, minutes=18.0, wait=True, poll=20.0):
        self.name, self.minutes, self.wait, self.poll = name, minutes, wait, poll
        self.mine = None

    @staticmethod
    def window_ok(now=None):
        now = now or dt.datetime.now()
        return dt.time(9, 0) <= now.time() <= dt.time(18, 30)

    def __enter__(self):
        self.start = time.time()
        if os.environ.get("NGC_GPU_LOCK_HELD") == "1":     # gpu_run.py holds it for us
            from numpy_grad_compiler.nami_lm import TempGuard
            self.guard = TempGuard(TEMPS if Path(TEMPS).exists() else None)
            return self
        if not self.window_ok():
            raise SystemExit("GPU runs only 09:00-18:30")
        waited_on_other = False
        while True:
            # cool-down: 5 min after our own last run, and after a lock we waited on
            last = float(LAST.read_text()) if LAST.exists() else 0.0
            if waited_on_other and not LOCK.exists():
                last, waited_on_other = max(last, time.time()), False
                LAST.write_text(str(last))
            if time.time() - last < COOL_S:
                left = COOL_S - (time.time() - last)
                print(f"[gpu] cool-down: {left:.0f} s left", flush=True)
                time.sleep(min(left, self.poll))
                continue
            mine = (f"{self.name}\nstart {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n"
                    f"pid {os.getpid()}\n")
            try:                                   # create only if absent (no race)
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if not self.wait:
                    raise SystemExit(f"{LOCK} exists: {LOCK.read_text(errors='replace')!r}")
                waited_on_other = True
                try:
                    who = LOCK.read_text(errors="replace").splitlines()[:1]
                except OSError:
                    who = "?"
                print(f"[gpu] waiting: {LOCK} held by {who}", flush=True)
                time.sleep(self.poll)
                continue
            with os.fdopen(fd, "w") as f:
                f.write(mine)
            self.mine = mine
            break
        self.start = time.time()
        from numpy_grad_compiler.nami_lm import TempGuard
        self.guard = TempGuard(TEMPS if Path(TEMPS).exists() else None)
        print(f"[gpu] lock taken {dt.datetime.now():%H:%M:%S}, deadline {self.minutes:.0f} min",
              flush=True)
        return self

    def check(self):
        if time.time() - self.start > self.minutes * 60:
            raise SystemExit(f"[gpu] deadline: {self.minutes} min")
        if not self.window_ok():
            raise SystemExit("[gpu] past 18:30")
        self.guard()

    def elapsed(self):
        return time.time() - self.start

    def __exit__(self, *exc):
        try:
            if LOCK.exists() and LOCK.read_text(errors="replace") == self.mine:
                LOCK.unlink()
                LAST.write_text(str(time.time()))
                print(f"[gpu] lock released {dt.datetime.now():%H:%M:%S} "
                      f"after {self.elapsed():.0f} s; peak temps {self.guard.peak}", flush=True)
        except OSError as e:
            print(f"[gpu] could not remove {LOCK}: {e}", flush=True)
        return False
