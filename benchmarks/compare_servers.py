"""Send the same requests to two running OpenAI-compatible nami-lm servers
(default: nami-lm's 18808 and the compiler's 18809) and compare the responses
with ids/timestamps blanked. Read-only: only POSTs chat completions; a mail
request gets a tool call back, nothing is run.

    python benchmarks/compare_servers.py [--a http://127.0.0.1:18808] [--b http://127.0.0.1:18809]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.test_nami_serve_parity import _normal, _post, _requests  # noqa: E402

QS = ["Nami是誰？", "妳是誰？", "Kaspa是什麼？", "現在幾點？", "妳喜歡大海嗎？", "一年有幾個月？"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # pyright: ignore[reportAttributeAccessIssue]
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="http://127.0.0.1:18808")
    ap.add_argument("--b", default="http://127.0.0.1:18809")
    a = ap.parse_args()
    reqs = [(q, {"model": "nami-lm", "messages": [{"role": "user", "content": q}]}) for q in QS]
    reqs += _requests()
    same = 0
    for name, body in reqs:
        t0 = time.perf_counter()
        ra = _post(a.a, body)
        t1 = time.perf_counter()
        rb = _post(a.b, body)
        t2 = time.perf_counter()
        ok = ra[0] == rb[0] and _normal(ra[2]) == _normal(rb[2])
        same += ok
        print(f"{'SAME' if ok else 'DIFF'} {name}: {1e3 * (t1 - t0):.0f} ms vs {1e3 * (t2 - t1):.0f} ms")
        if not ok:
            print(f"   a: {ra[2][:300]}\n   b: {rb[2][:300]}")
    print(f"{same}/{len(reqs)} same")
    return 0 if same == len(reqs) else 1


if __name__ == "__main__":
    sys.exit(main())
