"""A one-file HTML view of a bundle (viewer: tools/viz/bundle_viewer.html).

    python -m numpy_grad_compiler.viz <bundle> -o out.html
    python -m numpy_grad_compiler.viz <bundle> -o out.html --compile numpy --profile

The viewer is a static page with inline JS (no CDN, works offline). Opened on
its own it loads graph.json / manifest.json / plan.json / timings.json by file
picker or drag-drop. This CLI copies it and embeds the bundle's JSON so the
result opens with one click: graph.json, manifest.json, and every
compiled/<backend>/plan.json with the timings.json next to it.

Only JSON goes in (never weights.npz), so the page stays small. The bundle is
read, not written, unless --compile / --profile ask for the compiled cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .bundle import COMPILED_DIR, GRAPH, BundleError, read_manifest

TEMPLATE = Path(__file__).resolve().parent.parent / "tools" / "viz" / "bundle_viewer.html"
DATA_TAG = '<script id="bundle-data" type="application/json">null</script>'


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise BundleError(f"{path}: cannot read JSON ({e})") from None


def collect(bundle, backend=None, plans=(), timings=(), verify=True) -> dict:
    """The JSON the viewer embeds: {"graph", "manifest", "plans": [{"label",
    "plan", "timings"}]}. backend: only compiled/<backend>/ (default all).
    plans / timings: extra plan.json / timings.json files; an extra timings
    goes with the plan of the same backend, else the first plan."""
    path = Path(bundle)
    manifest = read_manifest(path, verify)          # format, version, hashes
    data = {"graph": _read_json(path / GRAPH), "manifest": manifest, "plans": []}
    for p in sorted((path / COMPILED_DIR).glob("*/plan.json")):
        if backend and p.parent.name != backend:
            continue
        t = p.parent / "timings.json"
        data["plans"].append({"label": f"{COMPILED_DIR}/{p.parent.name}",
                              "plan": _read_json(p),
                              "timings": _read_json(t) if t.is_file() else None})
    for p in plans:
        data["plans"].append({"label": str(p), "plan": _read_json(p), "timings": None})
    for p in timings:
        t = _read_json(p)
        same = [e for e in data["plans"] if e["plan"].get("backend") == t.get("backend")]
        target = (same or data["plans"] or [None])[0]
        if target is None:
            data["plans"].append({"label": str(p), "plan": None, "timings": t})
        else:
            target["timings"] = t
    return data


def render(data, template=TEMPLATE) -> str:
    """The viewer HTML with `data` embedded. '<' is written as \\u003c so no
    string in the graph can close the <script> element."""
    html = Path(template).read_text(encoding="utf-8")
    if html.count(DATA_TAG) != 1:
        raise ValueError(f"{template}: expected exactly one {DATA_TAG!r}")
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    js = js.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return html.replace(DATA_TAG, DATA_TAG.replace(">null<", ">" + js + "<"))


def embedded_data(html: str):
    """The JSON a rendered page carries (None for the bare template)."""
    head = DATA_TAG[:-len("null</script>")]
    start = html.index(head) + len(head)
    end = html.index("</script>", start)
    return json.loads(html[start:end])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m numpy_grad_compiler.viz",
                                 description="Write a self-contained HTML view of a bundle.")
    ap.add_argument("bundle")
    ap.add_argument("-o", "--out", help="output .html (default <bundle name>.html here)")
    ap.add_argument("--backend", help="embed only compiled/<backend>/ (default: all)")
    ap.add_argument("--plan", action="append", default=[], help="an extra plan.json")
    ap.add_argument("--timings", action="append", default=[], help="an extra timings.json")
    ap.add_argument("--compile", metavar="BACKEND",
                    help="compile_bundle first (writes compiled/<BACKEND>/plan.json)")
    ap.add_argument("--profile", action="store_true",
                    help="with --compile: also time every step on the CPU (timings.json)")
    ap.add_argument("--runs", type=int, default=10, help="--profile runs (median)")
    ap.add_argument("--no-verify", action="store_true", help="skip the sha256 checks")
    a = ap.parse_args(argv)
    if a.profile and not a.compile:
        ap.error("--profile needs --compile BACKEND")
    if a.compile:
        from .bundle import compile_bundle, profile_bundle
        if a.profile:
            profile_bundle(a.bundle, a.compile, a.runs)
        else:
            compile_bundle(a.bundle, a.compile)
    data = collect(a.bundle, a.backend, a.plan, a.timings, verify=not a.no_verify)
    out = Path(a.out or (Path(a.bundle).resolve().name + ".html"))
    out.write_bytes(render(data).encode("utf-8"))
    g = data["graph"]
    print(f"{out}: {data['manifest'].get('name')}, {len(g['nodes'])} nodes, "
          f"{len(data['plans'])} plan(s), {out.stat().st_size // 1024} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
