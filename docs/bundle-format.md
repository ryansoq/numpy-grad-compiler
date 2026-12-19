# Model bundle format, version 1

Status: agreed with Ryan on 2026-12-18. Written by numpy-grad-compiler (`bundle.py`).
Meant to be read by numpy-grad (eager) and by numpy-grad-compiler.

A **bundle** is a directory that holds a model's forward pass as data: a graph of
numpy-grad ops plus its weights. You can run it without the Python code that
built the model. You should be able to write a reader from this page alone;
`tests/test_bundle.py::spec_reader_run` is such a reader (about 30 lines: json,
hashlib, numpy, `numpy_grad.ops`).

```
<bundle>/
  manifest.json        format version, sha256 of every file, model name, inputs/outputs
  graph.json           the unfused traced graph (numpy-grad ops only)
  weights.npz          every param and const array, keyed by its graph id
  <extra files>        optional, listed and hashed in the manifest (e.g. tokenizer_vocab.json)
  compiled/<backend>/  optional, compiler-only cache; NOT part of the bundle (see "Compiled plan")
```

Dependency rule: numpy-grad and nami-lm never import numpy-grad-compiler. A
numpy-grad reader needs only `json`, `hashlib`, `numpy` and its own `ops`.

---

## 1. manifest.json

```json
{
  "format": "ng-bundle",
  "format_version": 1,
  "name": "nami-lm:best",
  "dtype": "float32",
  "inputs":  [{"id": "x0", "shape": [1, 64], "dtype": "int64"}],
  "outputs": [{"id": "t140", "shape": [1, 64, 5715], "dtype": "float32"}],
  "files": {
    "graph.json":  {"sha256": "<64 hex chars>", "bytes": 41234},
    "weights.npz": {"sha256": "<64 hex chars>", "bytes": 9876543},
    "tokenizer_vocab.json": {"sha256": "...", "bytes": 46197}
  }
}
```

| key | meaning |
|---|---|
| `format` | always `"ng-bundle"` |
| `format_version` | integer, see "Versioning" |
| `name` | free text, for people (e.g. `nami-lm:<run dir name>`) |
| `dtype` | the float dtype the graph runs in: `float32` or `float64`; equals graph.json `dtype` |
| `inputs` | the same list as graph.json `inputs`: what the caller passes, in order |
| `outputs` | one entry per graph output, in order: id, shape, dtype |
| `files` | every file of the bundle except manifest.json itself: lower-case hex sha256 of its bytes, and its size. Must contain `graph.json` and `weights.npz`. Names have no directory part. |

The manifest is written last, so a bundle cut short by a crash has no
manifest and is not a bundle.

### Loading checks (a reader MUST do these, in this order)
1. `manifest.json` exists, `format == "ng-bundle"`, `format_version` is one the reader knows.
2. For **every** file in `files`: it exists and the sha256 of its bytes equals the
   manifest's. Otherwise refuse the bundle ("file changed or corrupt"). This is
   what catches tampering or a half-copied bundle.
3. graph.json has `format`/`format_version` equal to the manifest's; its
   `inputs` equal the manifest's `inputs`; its `dtype` equals the manifest's.
4. Every node `op` is in the op table below. Anything else (e.g. `"fused"`) is refused.
5. The keys of weights.npz are exactly the ids of `params` + `consts`; each array has
   the dtype and shape its graph entry declares. Load it with `allow_pickle=False`.
6. A const with an inline `value` must equal its weights.npz array.

Optional (numpy-grad-compiler does it): re-infer every node's shape from its
inputs (NumPy broadcasting etc.) and compare with the node's `shape`.

The hash only proves the files match the manifest. Someone who edits a file and
rewrites the manifest gets past step 2; steps 3–6 still catch broken edits. A
bundle carries no signature, so only load bundles from a source you trust.

---

## 2. graph.json

UTF-8 JSON. The writer puts one item per line so the file reads like a
program, but a reader must accept any JSON layout.

```json
{
  "format": "ng-bundle",
  "format_version": 1,
  "version": 0,
  "dtype": "float32",
  "inputs": [
    {"id": "x0", "shape": [1, 64], "dtype": "int64"}
  ],
  "params": [
    {"id": "token_emb.weight", "shape": [5715, 128], "dtype": "float32"},
    {"id": "blocks.0.ln1.gamma", "shape": [128], "dtype": "float32"}
  ],
  "consts": [
    {"id": "c0", "shape": [64], "dtype": "int64", "value": [0, 1, 2, 3]},
    {"id": "c1", "shape": [], "dtype": "float64", "value": 0.35355339059327373},
    {"id": "c2", "shape": [64, 64], "dtype": "bool"}
  ],
  "nodes": [
    {"id": "t1", "op": "embedding", "in": ["token_emb.weight", "x0"], "shape": [1, 64, 128]},
    {"id": "t4", "op": "layer_norm", "in": ["t3", "blocks.0.ln1.gamma"], "shape": [1, 64, 128], "attr": {"eps": 1e-05}}
  ],
  "outputs": ["t140"]
}
```

| key | meaning |
|---|---|
| `version` | the IR node schema version, `0` (separate from `format_version`; unchanged since the v0 IR) |
| `dtype` | numpy-grad's default dtype when the graph was traced. Run the graph with this as the default dtype (`numpy_grad.set_default_dtype`). |
| `inputs` | values the caller passes at run time, in this order. Shapes are fixed (see "Shapes"). |
| `params` | learned arrays; values in weights.npz. Ids are the module path (`blocks.0.mha.Wq.W`) when known, else `p0, p1, ...` |
| `consts` | arrays the forward made itself (`x * 0.5`, a causal mask, `np.arange(T)`); ids `c0, c1, ...`. Values in weights.npz. Small ones (≤ 64 elements) also have an inline `value` (nested lists) for people to read. |
| `nodes` | the ops, in an order where every input is defined before use (run them top to bottom) |
| `outputs` | ids the graph returns, in order. Usually node ids; may be any defined id. |

Every id (`inputs`, `params`, `consts`, `nodes`) is unique across the whole graph.
Ids never contain `/`, `\` or NUL (they are weights.npz member names).

### Node

```json
{"id": "t17", "op": "masked_fill", "in": ["t16", "c2"], "shape": [1, 8, 64, 64], "attr": {"value": -1000000000.0}}
```

- `in`: ids of the op's **edge** arguments, in the order of the table below.
- `attr`: the op's other keyword arguments, by their numpy-grad parameter name.
  Missing `attr` means none. **JSON arrays in `attr` are tuples**: pass
  `axis: [1, 2]` as `axis=(1, 2)` (NumPy refuses a list there).
- `shape`: the output shape. Its dtype is always the graph `dtype` (every op returns a float tensor).

### Values and dtypes

| dtype string | NumPy | where |
|---|---|---|
| `float32`, `float64` | same | params, float consts, float inputs; every node output |
| `int64`, `int32` | same | token ids (inputs), `embedding` indices, `cross_entropy` targets, `arange` consts |
| `bool` | `bool_` | masks (`masked_fill`) |

How an id's value reaches an op depends on the argument kind:
- **tensor edge** (`a`, `b`, `x`, `table`, `logits`, `gamma`, `beta`): wrap as
  `Tensor(value)`. numpy-grad casts it to the graph dtype. (So a `float64` const
  like `c1` above becomes float32 in a float32 graph; that is how the traced
  forward computed it too.)
- **array edge** (`indices`, `mask`, `targets`): pass the array unchanged.

Run:
```
set default dtype = graph.dtype
env = weights.npz arrays + {input id: caller array}
for node in nodes: env[node.id] = ops.<fn>(**edges, **attr).data
return [env[o] for o in outputs]
```
Done this way, numpy-grad gives **bit-for-bit** the same outputs as the Python
model that was traced (tests check this for nami-lm runs/best).

### Shapes

All shapes are static: the graph was traced at one input shape and only runs at
that shape (the manifest says which). Reshape attrs hold the concrete shape.
For a causal LM, trace at `(batch, max_seq_len)` and pad: padding after the
last real token does not change earlier positions, so read the logits of the
last real position.

---

## 3. Ops

The op names are numpy-grad's (`numpy_grad/ops.py`). Edge order is the order of
`in`. "Same as" means the exact NumPy expression numpy-grad uses; follow it to
get the same bits.

| op | numpy-grad fn | edges (`in`) | attrs | semantics |
|---|---|---|---|---|
| `add` | `add` | a, b | — | `a + b` (NumPy broadcasting) |
| `sub` | `sub` | a, b | — | `a - b` |
| `mul` | `mul` | a, b | — | `a * b` |
| `div` | `div` | a, b | — | `a / b` |
| `neg` | `neg` | a | — | `-a` |
| `pow_scalar` | `pow_scalar` | a | `p`: number | `a ** p` |
| `matmul` | `matmul` | a, b | — | `a @ b` (NumPy matmul: batch dims broadcast, 1-D operands promoted) |
| `sum` | `sum_op` | a | `axis`: int, list or null; `keepdims`: bool | `a.sum(axis, keepdims=)` |
| `mean` | `mean_op` | a | `axis`, `keepdims` | `a.mean(axis, keepdims=)` |
| `exp` | `exp` | a | — | `np.exp(a)` |
| `log` | `log` | a | — | `np.log(a)` |
| `sqrt` | `sqrt` | a | — | `np.sqrt(a)` |
| `relu` | `relu` | a | — | `np.where(a > 0, a, 0.0)` |
| `gelu` | `gelu` | a | — | tanh form: `c = float(np.sqrt(2/np.pi))`; `0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x ** 3)))` |
| `silu` | `silu` | a | — | `x * (1.0 / (1.0 + np.exp(-np.clip(x, -20, 20))))` |
| `softmax` | `softmax` | a | `axis`: int (default -1) | `s = a - a.max(axis, keepdims=True); s = exp(s); s / s.sum(axis, keepdims=True)` |
| `transpose` | `transpose` | a | `axes`: list or null | `a.transpose(axes)`; null or empty: reverse all axes (`a.T`). Negative axes allowed. |
| `reshape` | `reshape` | a | `shape`: list | `a.reshape(shape)` (C order) |
| `embedding` | `embedding` | table, indices | — | `table[indices]`; indices integers in `[0, table.shape[0])`, else error (no wrap-around). Output shape `indices.shape + table.shape[1:]` |
| `masked_fill` | `masked_fill` | a, mask | `value`: number | `np.where(mask, value, a)`; mask is bool and broadcasts to `a` |
| `layer_norm` | `layer_norm` | x, gamma[, beta] | `eps`: number (default 1e-5) | over the last axis: `mu = x.mean(-1, keepdims)`; `xc = x - mu`; `rstd = 1 / np.sqrt((xc*xc).mean(-1, keepdims) + eps)`; `y = (xc * rstd) * gamma`, then `y + beta` when there is a third edge. gamma/beta shape `(x.shape[-1],)` |
| `dropout` | `dropout` | a | `p`: number in (0, 1) | random (`np.random`): `a * keep / (1 - p)`. Only appears if the model was traced in training mode; not deterministic. With p = 0 dropout returns its input and is never recorded. |
| `cross_entropy` | `cross_entropy_loss` | logits, targets | — | mean over all positions of `logsumexp(logits) - logits[target]` (stable form, see ops.py); targets integers in `[0, V)`; output shape `[]` |

Arity: `layer_norm` has 2 or 3 edges, every other op exactly as listed. An
op not in this table is an error; the reader must refuse the bundle, not skip
the node.

---

## 4. weights.npz

A standard NumPy `.npz` (a zip of `.npy` files, `np.load` reads it) with one
member `<id>.npy` per param and per const, nothing else. Arrays are stored in
their declared dtype and shape (0-d arrays stay 0-d). No object arrays: load with
`allow_pickle=False`. The writer stores members uncompressed, sorted by id, with
a fixed timestamp, so the same weights always give the same bytes and sha256.

---

## 5. Versioning

- `format_version` (manifest and graph.json, always equal) is one integer.
  The current version is **1**.
- A reader accepts the versions it knows and refuses anything higher.
- Without a version bump, a writer may only **add** things a reader can safely
  ignore: new top-level keys in manifest.json or graph.json, new keys in a
  value descriptor, extra files (listed and hashed). Readers ignore unknown keys.
- **New ops** do not bump the version: a reader that meets an op it does not know
  refuses the bundle (check 4), which is the safe answer.
- Bump `format_version` when the meaning of something that exists changes:
  an op's semantics, edge order or attr names, the dtype rules, the file names,
  the hash algorithm, or making a new key required.
- The IR `version` (0) is the node schema inside graph.json and changes only
  together with a `format_version` bump.

---

## 6. Compiled plan (numpy-grad-compiler only; not part of the bundle)

`compile_bundle(path, backend)` loads and verifies the bundle, fuses and plans it,
and writes `compiled/<backend>/` inside the bundle directory (or `plan_dir`):

```
compiled/<backend>/plan.json     fused graph + fusion map
compiled/<backend>/kernels.cl    generated OpenCL (backend "opencl")
compiled/<backend>/kernels.py    generated NumPy functions (backend "numpy")
compiled/<backend>/timings.json  optional per-step times (appendix A)
```

It is a **cache derived from the bundle, never a replacement**: it is not in
the manifest, readers of the bundle ignore it, `save_bundle` deletes it, and
the compiler never runs from it (it always rebuilds the plan from graph.json +
weights.npz, which takes milliseconds). It is rewritten when its key changes:
bundle hashes, compiler source hash (`compiler`), backend, or plan version.

```json
{
  "format": "ng-compiled-plan",
  "plan_version": 1,
  "bundle": {"name": "...", "format_version": 1, "graph_sha256": "...", "weights_sha256": "..."},
  "compiler": "<sha256 of numpy_grad_compiler/*.py>",
  "backend": "opencl",
  "fusion_map": [
    {"kind": "folded", "name": null,      "covers": ["t2"],          "members": ["t2"]},
    {"kind": "kernel", "name": "k3_t17",  "covers": ["t15", "t17"],  "members": ["t15", "t16", "t17"]},
    {"kind": "alias",  "name": null,      "covers": ["t6"],          "members": ["t6"]}
  ],
  "graph": { "...the fused IR: fused nodes have attr.body = the original nodes..." }
}
```

`fusion_map` lists the run steps in order. `covers` are ids in the fused graph;
`members` are the **original graph.json node ids** that step computes. Every
original node id is in exactly one step's `members`, so a visualizer can map
graph.json (layer 1) to the kernels (layer 2) and back. Kinds:

| kind | meaning |
|---|---|
| `kernel` | one generated kernel (`name` is its function name in kernels.cl / kernels.py). On OpenCL a GEMM with an epilogue lists the matmul and then its elementwise chain. |
| `eager` | one numpy-grad op, unfused (numpy/eager backends) |
| `folded` | depends only on params/consts: computed once when the plan is built (OpenCL) |
| `alias` | `reshape` on the device: same buffer, no work |
| `host` | OpenCL plan, but this node runs on the CPU each call |

`dump_fusion_map(plan)` (or `python -m numpy_grad_compiler.bundle fusion-map <bundle>`)
prints one line per step:

```
# nami-lm:best on numpy: 116 original nodes -> 8 kernels, 108 steps
fused_t17  kernel  t16:mul + t17:masked_fill
-          eager   t18:softmax
```

A `fusion_map` entry may also carry `"ms"` (a number, milliseconds per call).
The compiler does not write it today; a viewer shows it like a timings.json
`ms` (appendix A). Readers that do not know it ignore it.

---

## 7. Writing a bundle (numpy-grad-compiler)

```python
from numpy_grad_compiler import trace, save_bundle, load_bundle, compile_bundle, run
g = trace(model, [ids], params=model)             # eager once, records every op
save_bundle(g, "nami.bundle", name="nami-lm")     # refuses fused graphs
g2 = load_bundle("nami.bundle")                   # all checks above; a Graph
out = run(g2.ir, g2.values, [ids])                # eager, same bits as model(ids)
fast = compile_bundle("nami.bundle", "numpy")     # + compiled/numpy/plan.json
```

```
python -m numpy_grad_compiler.bundle export-nami <nami-lm runs/best> nami.bundle [--batch 1]
python -m numpy_grad_compiler.bundle check nami.bundle
python -m numpy_grad_compiler.bundle fusion-map nami.bundle --backend numpy
```

`export-nami` reads the checkpoint dir as data (nothing there is written),
traces nami-lm's forward at `(batch, max_seq_len)` int64 token ids → float32
logits `(batch, max_seq_len, vocab)`, and adds `tokenizer_vocab.json` as an
extra file.

---

## Appendix A. timings.json (optional, compiler-only)

Per-step run times of one compiled plan, for people and for the viewer
(`tools/viz/bundle_viewer.html`). Like plan.json it is a derived file and not
part of the bundle: not in the manifest, ignored by bundle readers. The
compiler writes it to `compiled/<backend>/timings.json`, next to the plan it
timed:

```
python -m numpy_grad_compiler.bundle profile <bundle> --backend numpy --runs 10
```

```json
{
  "format": "ng-timings",
  "timings_version": 1,
  "bundle": {"name": "nami-lm:best", "format_version": 1, "graph_sha256": "...", "weights_sha256": "..."},
  "compiler": "<sha256 of numpy_grad_compiler/*.py, as in plan.json>",
  "backend": "numpy",
  "device": "cpu",
  "clock": "wall",
  "stat": "median",
  "runs": 10,
  "unit": "ms",
  "total_ms": 30.716,
  "steps": [
    {"step": 0,  "kind": "eager",  "name": null,        "members": ["t1"],         "ms": 0.076},
    {"step": 15, "kind": "kernel", "name": "fused_t17", "members": ["t16", "t17"], "ms": 0.26}
  ]
}
```

| key | meaning |
|---|---|
| `format`, `timings_version` | `"ng-timings"`, `1`. Same versioning rules as the bundle: add keys freely, bump for a change of meaning. |
| `bundle` | the plan's `bundle` block: which graph.json / weights.npz were timed |
| `compiler`, `backend` | as in plan.json. A viewer warns when they differ from the plan it shows (the steps may not match) |
| `device` | where the clock ran: `"cpu"`, or `"gpu"` for device profiling (OpenCL events, v1 training: see below) |
| `clock`, `stat`, `runs` | `"wall"` = `time.perf_counter` around each step; `stat` over `runs` timed calls (after one warm-up call) |
| `unit` | always `"ms"` |
| `total_ms` | sum of the steps' `ms`; the sum of per-step medians, not the time of one whole call |
| `steps` | one entry per timed step. **Required: `members`, `ms`.** `members` are original graph.json node ids, exactly the plan step's `members`; a reader matches steps by them (a timings.json can be read without plan.json). `step` (index in `fusion_map`), `kind` and `name` are copies for people. |

Each step's `ms` is the per-call time of that step alone. On the CPU every
fused-IR node is timed on its own and a step's `ms` is the sum of its covered
nodes' medians; `"kind": "folded"` steps (computed once at build) are not in a
CPU plan. Inputs are zeros of the declared shapes (token id 0), which is fine
for a dense forward whose cost does not depend on the values.

**GPU training step (v1, `benchmarks/train_gpu.py`).** Same format, with
`"device": "gpu"`, `"clock": "opencl-events"` (each kernel's event start..end
in a normal pipelined step), `"backend": "opencl-train"`, and `"graph": "train"`:
`members` are ids of the *training* IR (`autodiff.backward`: forward `t*`
plus backward `g*`), which is not a bundle's graph.json, so `bundle` is null.
Extra keys, ignored by readers that do not know them: per step `phase`
(`forward` / `backward` / `optimizer`; optimizer steps have no members),
`isolated_ms` (median event time with the kernel re-run alone 10 times) and
`isolated_wall_ms` (enqueue + finish around one launch, so it includes the
launch latency); top level `batch`, `seq`, `by_phase`, `n_kernels`,
`tokens_per_s`, `isolated_total_ms`, `isolated_wall_total_ms`.

---

## Appendix B. Viewer

`tools/viz/bundle_viewer.html` is one static file (inline JS, no network).
Open it and drop a bundle folder on it, or pick graph.json, manifest.json,
plan.json and timings.json. Or embed a bundle for one-click viewing:

```
python -m numpy_grad_compiler.viz <bundle> -o nami.html
python -m numpy_grad_compiler.viz <bundle> -o nami.html --compile numpy --profile
```

It draws graph.json top-down (inputs, params, consts and ops styled apart,
outputs marked), groups params named `<name>.<N>.*` (e.g. `blocks.3.*`) with
the ops that use them into collapsible blocks, colors the fusion steps of a
plan.json, and shades steps by `ms`. Only JSON is embedded, never weights.
URL hash options: `#color=kind|fusion|timing&expand=all|blocks.0,blocks.1&select=t17&q=matmul&weights=0`.
