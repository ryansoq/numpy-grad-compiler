"""Portable model bundles (spec: docs/bundle-format.md).

A bundle is a directory that both numpy-grad (eager) and this compiler can run,
without the Python code that built the model:

    <bundle>/manifest.json   format version, sha256 of every file, model name,
                             input/output shapes and dtypes
    <bundle>/graph.json      the UNFUSED traced graph: only numpy-grad ops
    <bundle>/weights.npz     every param and const, keyed by its graph id

The compiled result is separate and only ours: a cache derived from the bundle,
never a replacement for it, regenerated whenever it is missing or stale:

    <bundle>/compiled/<backend>/plan.json     fused graph + fusion map (which
                                              original node ids each kernel runs)
    <bundle>/compiled/<backend>/kernels.cl    (opencl) or kernels.py (numpy)

    from numpy_grad_compiler.bundle import save_bundle, load_bundle, compile_bundle
    save_bundle(trace(model, [ids], params=model), "nami.bundle", name="nami-lm")
    g = load_bundle("nami.bundle")              # hashes checked; a Graph
    fast = compile_bundle("nami.bundle")        # Compiled + compiled/<backend>/plan.json
    print(dump_fusion_map(fast.plan))

CLI:
    python -m numpy_grad_compiler.bundle export-nami <nami model_dir> <out> [--batch 1]
    python -m numpy_grad_compiler.bundle check <bundle>
    python -m numpy_grad_compiler.bundle fusion-map <bundle> [--backend numpy]
    python -m numpy_grad_compiler.bundle profile <bundle> [--backend numpy] [--runs 10]
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np

from .trace import OPS, Graph, ir_to_json
from .validate import IRError, validate

FORMAT = "ng-bundle"
FORMAT_VERSION = 1            # see "Versioning" in docs/bundle-format.md
PLAN_FORMAT = "ng-compiled-plan"
PLAN_VERSION = 1
TIMINGS_FORMAT = "ng-timings"
TIMINGS_VERSION = 1
IR_VERSION = 0                # the graph's own "version" (validate.py)

MANIFEST, GRAPH, WEIGHTS = "manifest.json", "graph.json", "weights.npz"
COMPILED_DIR = "compiled"
DTYPES = {"float32", "float64", "int32", "int64", "bool"}
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)     # fixed, so the same weights give the same bytes


class BundleError(ValueError):
    pass


# ------------------------------------------------------------------ helpers
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_npz(path, arrays: dict):
    """An .npz (a zip of .npy files, stored) with fixed timestamps and sorted
    keys, so its sha256 depends only on the arrays. np.load reads it."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for key in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.array(arrays[key], order="C", copy=True),
                                      allow_pickle=False)
            z.writestr(zipfile.ZipInfo(key + ".npy", _ZIP_TIME), buf.getvalue())


def _read_npz(path) -> dict:
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:                    # bad zip, pickled object, ...
        raise BundleError(f"{path}: cannot read weights ({e})") from None


def _desc_dtype(ir, i):
    for key in ("inputs", "params", "consts"):
        for d in ir[key]:
            if d["id"] == i:
                return d["dtype"], d["shape"]
    return None


def _outputs_desc(ir):
    nodes = {n["id"]: n for n in ir["nodes"]}
    out = []
    for o in ir["outputs"]:
        if o in nodes:      # every op result is a float in the graph's dtype
            out.append({"id": o, "shape": list(nodes[o]["shape"]), "dtype": ir["dtype"]})
        else:
            dtype, shape = _desc_dtype(ir, o)  # pyright: ignore[reportGeneralTypeIssues]
            out.append({"id": o, "shape": list(shape), "dtype": dtype})
    return out


def _graph_dtype(ir):
    if ir.get("dtype"):
        return ir["dtype"]
    floats = [d["dtype"] for k in ("params", "inputs") for d in ir[k]
              if d["dtype"].startswith("float")]
    return floats[0] if floats else "float64"


def check_portable(ir):
    """Raise BundleError unless ir can go into a bundle: valid, numpy-grad ops
    only (no "fused"), known dtypes, ids usable as .npz keys."""
    for n in ir["nodes"]:
        if n["op"] not in OPS:
            raise BundleError(f"{n['id']}: op {n['op']!r} is not a numpy-grad op "
                              "(save the unfused traced graph, not a compiled one)")
    for key in ("inputs", "params", "consts"):
        for d in ir[key]:
            if d["dtype"] not in DTYPES:
                raise BundleError(f"{d['id']}: dtype {d['dtype']} is not one of {sorted(DTYPES)}")
            if not d["id"] or any(c in d["id"] for c in "/\\\0"):
                raise BundleError(f"id {d['id']!r} cannot be a weights.npz key")
    if ir.get("dtype") not in ("float32", "float64"):
        raise BundleError(f"graph dtype must be float32 or float64, got {ir.get('dtype')!r}")
    try:
        validate(ir)
    except IRError as e:
        raise BundleError(f"invalid graph: {e}") from None


# ------------------------------------------------------------------ save
def save_bundle(graph: Graph, path, name: str, extra_files=None, overwrite=False) -> dict:
    """Write graph (from trace(), unfused) as a bundle directory at `path`.

    extra_files: {name in the bundle: source path}, copied in and hashed
    (e.g. a tokenizer). Returns the manifest. The manifest is written last,
    so a bundle cut short by a crash has none and does not load."""
    path = Path(path)
    ir = dict(graph.ir)
    ir["version"] = ir.get("version", IR_VERSION)
    ir["dtype"] = _graph_dtype(ir)
    check_portable(ir)
    ids = [d["id"] for k in ("params", "consts") for d in ir[k]]
    missing = [i for i in ids if i not in graph.values]
    if missing:
        raise BundleError(f"no values for {missing[:5]}")
    arrays = {}
    for k in ("params", "consts"):
        for d in ir[k]:
            a = np.asarray(graph.values[d["id"]])
            if list(a.shape) != list(d["shape"]) or a.dtype.name != d["dtype"]:
                raise BundleError(f"{d['id']}: value is {a.dtype.name}{list(a.shape)}, "
                                  f"graph says {d['dtype']}{d['shape']}")
            arrays[d["id"]] = a

    if path.exists():
        if any(path.iterdir()) and not overwrite:
            raise BundleError(f"{path} exists and is not empty (overwrite=True to replace)")
        if any(path.iterdir()) and not (path / MANIFEST).exists():
            raise BundleError(f"{path} is not empty and not a bundle: refusing to write into it")
        if (path / MANIFEST).exists():
            (path / MANIFEST).unlink()                  # invalid until rewritten
    path.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(path / COMPILED_DIR, ignore_errors=True)   # derived from the old bundle

    header = {"format": FORMAT, "format_version": FORMAT_VERSION}
    (path / GRAPH).write_bytes(ir_to_json(ir, header).encode("utf-8"))
    _write_npz(path / WEIGHTS, arrays)
    files = [GRAPH, WEIGHTS]
    for fname, src in (extra_files or {}).items():
        if fname in (MANIFEST, GRAPH, WEIGHTS, COMPILED_DIR) or "/" in fname or "\\" in fname:
            raise BundleError(f"extra file name {fname!r} is not allowed")
        shutil.copyfile(src, path / fname)
        files.append(fname)

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "name": name,
        "dtype": ir["dtype"],
        "inputs": [dict(d) for d in ir["inputs"]],
        "outputs": _outputs_desc(ir),
        "files": {f: {"sha256": sha256_file(path / f), "bytes": (path / f).stat().st_size}
                  for f in files},
    }
    (path / MANIFEST).write_bytes(
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


# ------------------------------------------------------------------ load
def read_manifest(path, verify=True) -> dict:
    """The manifest, after checking format, version and (verify) every file hash."""
    path = Path(path)
    try:
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BundleError(f"{path}: no {MANIFEST} (not a bundle, or saving was cut short)") from None
    except json.JSONDecodeError as e:
        raise BundleError(f"{path / MANIFEST}: not JSON ({e})") from None
    if manifest.get("format") != FORMAT:
        raise BundleError(f"{path}: format is {manifest.get('format')!r}, want {FORMAT!r}")
    v = manifest.get("format_version")
    if not isinstance(v, int) or not 1 <= v <= FORMAT_VERSION:
        raise BundleError(f"{path}: format_version {v!r} is not supported "
                          f"(this reader knows 1..{FORMAT_VERSION})")
    files = manifest.get("files", {})
    for f in (GRAPH, WEIGHTS):
        if f not in files:
            raise BundleError(f"{path}: manifest does not list {f}")
    if verify:
        for f, meta in files.items():
            if f != Path(f).name:
                raise BundleError(f"{path}: file name {f!r} must not contain a directory")
            p = path / f
            if not p.is_file():
                raise BundleError(f"{path}: {f} is missing")
            got = sha256_file(p)
            if got != meta.get("sha256"):
                raise BundleError(f"{path}: {f} sha256 {got} does not match the manifest "
                                  f"({meta.get('sha256')}): file changed or corrupt")
    return manifest


def load_bundle(path, verify=True) -> Graph:
    """A Graph (ir, values) from a bundle, without the Python model.

    Checks: manifest format/version, sha256 of every listed file (verify),
    graph format version, numpy-grad ops only, validate() (shapes), every
    param/const present in weights.npz with its shape and dtype, inline const
    values equal to the stored ones, manifest inputs == graph inputs.
    The Graph also gets .manifest and .path. Its .outputs is empty (no eager
    run happened); run it with runtime.run or compile_graph."""
    path = Path(path)
    manifest = read_manifest(path, verify)
    try:
        doc = json.loads((path / GRAPH).read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise BundleError(f"{path / GRAPH}: not JSON ({e})") from None
    if doc.get("format") != FORMAT or doc.get("format_version") != manifest["format_version"]:
        raise BundleError(f"{path / GRAPH}: format {doc.get('format')!r} version "
                          f"{doc.get('format_version')!r} does not match the manifest")
    ir = {k: v for k, v in doc.items() if k not in ("format", "format_version")}
    for key in ("inputs", "params", "consts", "nodes", "outputs"):
        if not isinstance(ir.get(key), list):
            raise BundleError(f"{path / GRAPH}: missing list {key!r}")
    check_portable(ir)
    if manifest.get("dtype") != ir["dtype"]:
        raise BundleError(f"{path}: manifest dtype {manifest.get('dtype')} != graph {ir['dtype']}")
    if manifest.get("inputs") != ir["inputs"]:
        raise BundleError(f"{path}: manifest inputs do not match graph.json")

    arrays = _read_npz(path / WEIGHTS)
    want = {d["id"]: d for k in ("params", "consts") for d in ir[k]}
    if set(arrays) != set(want):
        extra, miss = sorted(set(arrays) - set(want)), sorted(set(want) - set(arrays))
        raise BundleError(f"{path / WEIGHTS}: keys differ from graph.json "
                          f"(missing {miss[:5]}, unexpected {extra[:5]})")
    for i, d in want.items():
        a = arrays[i]
        if list(a.shape) != list(d["shape"]) or a.dtype.name != d["dtype"]:
            raise BundleError(f"{i}: weights.npz has {a.dtype.name}{list(a.shape)}, "
                              f"graph says {d['dtype']}{d['shape']}")
        if "value" in d and not np.array_equal(np.asarray(d["value"], dtype=a.dtype), a):
            raise BundleError(f"{i}: inline value in graph.json differs from weights.npz")
    g = Graph(ir, arrays, [])
    g.manifest, g.path = manifest, path
    return g


# ------------------------------------------------------------------ compiled plan (cache)
def compiler_fingerprint() -> str:
    """sha256 over this package's source: a plan made by other code is stale."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def fusion_steps(compiled) -> list:
    """[{"kind", "name", "covers": [fused-IR node ids]}] in run order.

    kind: "kernel" (one generated kernel / NumPy function), "eager" (one
    numpy-grad op), "folded" (computed once at build from params/consts),
    "alias" (reshape: same buffer), "host" (device graph: runs on the CPU)."""
    if compiled.device is not None:
        return [dict(s, covers=list(s["covers"])) for s in compiled.device.fusion]
    out = []
    for n in compiled.ir["nodes"]:
        if n["op"] == "fused" and compiled.backend is not None:
            out.append({"kind": "kernel", "name": f"fused_{n['id']}", "covers": [n["id"]]})
        else:
            out.append({"kind": "eager", "name": None, "covers": [n["id"]]})
    return out


def _members(ir):
    """fused-IR node id -> the original node ids it stands for."""
    out = {}
    for n in ir["nodes"]:
        out[n["id"]] = ([m["id"] for m in n["attr"]["body"]] if n["op"] == "fused"
                        else [n["id"]])
    return out


def make_plan(compiled, manifest=None) -> dict:
    """The compiled result as JSON data: fused graph + fusion map."""
    members = _members(compiled.ir)
    steps = []
    for s in fusion_steps(compiled):
        s["members"] = [m for c in s["covers"] for m in members[c]]
        steps.append(s)
    files = (manifest or {}).get("files", {})
    return {
        "format": PLAN_FORMAT,
        "plan_version": PLAN_VERSION,
        "bundle": {"name": (manifest or {}).get("name"),
                   "format_version": (manifest or {}).get("format_version"),
                   "graph_sha256": files.get(GRAPH, {}).get("sha256"),
                   "weights_sha256": files.get(WEIGHTS, {}).get("sha256")},
        "compiler": compiler_fingerprint(),
        "backend": compiled.backend_name,
        "fusion_map": steps,
        "graph": compiled.ir,
    }


def kernel_source(compiled):
    """(file name, text) of the generated kernels, or None (eager)."""
    if compiled.device is not None:
        return "kernels.cl", compiled.device.source
    if compiled.backend is None:
        return None
    from .runtime import numpy_source
    parts = [f"# kernel fused_{n['id']}\n" + numpy_source(n)
             for n in compiled.ir["nodes"] if n["op"] == "fused"]
    return "kernels.py", "import numpy as np\n\n\n" + "\n\n".join(parts)


def _same_key(a, b):
    return all(a.get(k) == b.get(k) for k in ("format", "plan_version", "bundle",
                                              "compiler", "backend"))


def write_plan(compiled, manifest, plan_dir) -> bool:
    """Write plan.json (+ kernels) to plan_dir unless an up-to-date one is
    there. Returns True if written. The plan is never read back to run:
    rebuilding it from the bundle is cheap, so a stale or edited cache
    cannot change results; it is there to inspect (and for a visualizer)."""
    plan_dir = Path(plan_dir)
    plan = make_plan(compiled, manifest)
    old = plan_dir / "plan.json"
    if old.exists():
        try:
            if _same_key(json.loads(old.read_text(encoding="utf-8")), plan):
                return False
        except (OSError, json.JSONDecodeError):
            pass
    plan_dir.mkdir(parents=True, exist_ok=True)
    src = kernel_source(compiled)
    for stale in ("kernels.cl", "kernels.py"):
        if (plan_dir / stale).exists() and (src is None or src[0] != stale):
            (plan_dir / stale).unlink()
    if src is not None:
        (plan_dir / src[0]).write_bytes(src[1].encode("utf-8"))
    (plan_dir / "plan.json").write_bytes(
        (json.dumps(plan, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return True


def compile_bundle(path, backend=None, plan_dir=None, write=True, inplace=()):
    """load_bundle -> compile_graph, then write the compiled plan to
    plan_dir (default <bundle>/compiled/<backend>/). The result has .plan
    (the fusion map etc.) and .manifest. A read-only bundle dir only warns."""
    from .runtime import compile_graph
    g = load_bundle(path)
    compiled = compile_graph(g, backend, inplace)
    compiled.manifest = g.manifest
    compiled.plan = make_plan(compiled, g.manifest)
    if write:
        d = Path(plan_dir) if plan_dir else Path(path) / COMPILED_DIR / compiled.backend_name
        try:
            write_plan(compiled, g.manifest, d)
        except OSError as e:
            warnings.warn(f"could not write the compiled plan to {d} ({e})")
    return compiled


def dump_fusion_map(plan) -> str:
    """One line per step: kernel name, kind, then each original node as id:op."""
    if not isinstance(plan, dict):
        plan = plan.plan if hasattr(plan, "plan") else make_plan(plan)
    ops = {}
    for n in plan["graph"]["nodes"]:
        ops[n["id"]] = n["op"]
        for m in n.get("attr", {}).get("body", []) if n["op"] == "fused" else []:
            ops[m["id"]] = m["op"]
    b = plan.get("bundle") or {}
    n_orig = sum(len(s["members"]) for s in plan["fusion_map"])
    n_k = sum(s["kind"] == "kernel" for s in plan["fusion_map"])
    lines = [f"# {b.get('name') or 'graph'} on {plan['backend']}: "
             f"{n_orig} original nodes -> {n_k} kernels, {len(plan['fusion_map'])} steps"]
    width = max([len(s["name"] or "-") for s in plan["fusion_map"]] + [4])
    for s in plan["fusion_map"]:
        body = " + ".join(f"{m}:{ops.get(m, '?')}" for m in s["members"])
        lines.append(f"{(s['name'] or '-'):<{width}}  {s['kind']:<6}  {body}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ CPU profile (timings.json)
def profile_steps(compiled, inputs=None, runs=10, warmup=1) -> dict:
    """Wall-clock time of every fusion step on the CPU: timings.json data
    (docs/bundle-format.md, appendix A). Works for the numpy and eager
    backends; a graph planned on the OpenCL device is refused (device timing
    needs GPU profiling events, not a CPU clock). inputs default to zeros of
    the declared shapes and dtypes (token id 0 is valid for embedding).
    Each fused-IR node is timed on its own; a step's ms is the sum of the
    median over `runs` of the nodes it covers."""
    from .runtime import _default_dtype, _env, eager_node
    if compiled.device is not None:
        raise BundleError("this graph runs on the OpenCL device: CPU timing would not "
                          "measure it (profile a numpy or eager compile instead)")
    plan = getattr(compiled, "plan", None) or make_plan(compiled, getattr(compiled, "manifest", None))
    ir = compiled.ir
    if inputs is None:
        inputs = [np.zeros(d["shape"], dtype=d["dtype"]) for d in ir["inputs"]]
    samples = {n["id"]: [] for n in ir["nodes"]}
    clock = time.perf_counter
    with _default_dtype(ir):
        for r in range(warmup + runs):
            env = _env(ir, compiled.values, inputs)
            for node in ir["nodes"]:
                t0 = clock()
                env[node["id"]] = (compiled._fused(node, env) if node["op"] == "fused"
                                   else eager_node(node, env))
                if r >= warmup:
                    samples[node["id"]].append(clock() - t0)
    steps = []
    for i, s in enumerate(plan["fusion_map"]):
        ms = sum(float(np.median(samples[c])) for c in s["covers"]) * 1e3
        steps.append({"step": i, "kind": s["kind"], "name": s["name"],
                      "members": list(s["members"]), "ms": round(ms, 6)})
    return {
        "format": TIMINGS_FORMAT,
        "timings_version": TIMINGS_VERSION,
        "bundle": plan["bundle"],
        "compiler": plan["compiler"],
        "backend": plan["backend"],
        "device": "cpu",
        "clock": "wall",
        "stat": "median",
        "runs": runs,
        "unit": "ms",
        "total_ms": round(sum(s["ms"] for s in steps), 6),
        "steps": steps,
    }


def profile_bundle(path, backend="numpy", runs=10, out=None, inputs=None) -> dict:
    """compile_bundle + profile_steps; writes timings.json next to the plan
    (default <bundle>/compiled/<backend>/timings.json, or `out`)."""
    compiled = compile_bundle(path, backend)
    t = profile_steps(compiled, inputs, runs)
    out = Path(out) if out else Path(path) / COMPILED_DIR / compiled.backend_name / "timings.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(t, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return t


# ------------------------------------------------------------------ nami-lm export
def export_nami(model_dir, out, batch=1, name=None, overwrite=False) -> dict:
    """A bundle of nami-lm's forward at (batch, max_seq_len) token ids -> logits,
    from a nami-lm checkpoint dir (read only; nami-lm is not imported). The
    tokenizer vocab goes in as an extra file."""
    from ._ng import ng
    from .nami_lm import load_checkpoint
    from .trace import trace
    model, tok, cfg = load_checkpoint(model_dir)
    ids = np.zeros((batch, cfg["max_seq_len"]), np.int64)
    prev = ng.set_default_dtype(np.float32)
    try:
        g = trace(model, [ids], params=model)
    finally:
        ng.set_default_dtype(prev)
    extra = {"tokenizer_vocab.json": Path(model_dir) / "tokenizer_vocab.json"}
    return save_bundle(g, out, name or f"nami-lm:{Path(model_dir).resolve().name}",
                       extra_files=extra, overwrite=overwrite)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m numpy_grad_compiler.bundle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-nami", help="bundle a nami-lm checkpoint dir")
    e.add_argument("model_dir"); e.add_argument("out")
    e.add_argument("--batch", type=int, default=1); e.add_argument("--name")
    e.add_argument("--overwrite", action="store_true")
    c = sub.add_parser("check", help="verify hashes and the graph")
    c.add_argument("bundle")
    f = sub.add_parser("fusion-map", help="compile and print which nodes each kernel runs")
    f.add_argument("bundle"); f.add_argument("--backend", default="numpy")
    f.add_argument("--plan-dir")
    pr = sub.add_parser("profile", help="CPU time of every fusion step -> timings.json")
    pr.add_argument("bundle"); pr.add_argument("--backend", default="numpy")
    pr.add_argument("--runs", type=int, default=10); pr.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    if a.cmd == "export-nami":
        m = export_nami(a.model_dir, a.out, a.batch, a.name, a.overwrite)
        print(json.dumps(m, indent=2, ensure_ascii=False))
    elif a.cmd == "check":
        g = load_bundle(a.bundle)
        print(f"ok: {g.manifest['name']}, {len(g.ir['nodes'])} nodes, "
              f"{len(g.values)} arrays, inputs {g.manifest['inputs']}")
    elif a.cmd == "profile":
        t = profile_bundle(a.bundle, a.backend, a.runs, a.out)
        top = sorted(t["steps"], key=lambda s: -s["ms"])[:10]
        print(f"# {t['bundle'].get('name')} on {t['backend']} (cpu, median of {t['runs']}): "
              f"{t['total_ms']:.3f} ms over {len(t['steps'])} steps; slowest:")
        for s in top:
            print(f"{s['ms']:9.3f} ms  {s['kind']:<6}  {s['name'] or '-'}  {' + '.join(s['members'])}")
    else:
        compiled = compile_bundle(a.bundle, a.backend, a.plan_dir)
        sys.stdout.write(dump_fusion_map(compiled.plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
