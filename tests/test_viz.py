"""The bundle viewer (tools/viz/bundle_viewer.html) and its CLI (viz.py),
plus the CPU profile hook that writes timings.json (bundle.profile_steps).

CPU only. NAMI_LM_DIR=<nami-lm runs/best> also renders the real export
(runs/best is only read; the bundle goes to a temp dir).
"""

import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from numpy_grad_compiler.bundle import (BundleError, compile_bundle, export_nami, profile_bundle,
                                        profile_steps, save_bundle)
from numpy_grad_compiler.viz import DATA_TAG, TEMPLATE, collect, embedded_data, main, render

from tests.test_bundle import tiny_nami, toy_graph

DOC = Path(__file__).resolve().parent.parent / "docs" / "bundle-format.md"


def run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(argv) == 0
    return out.getvalue()


class VizCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def check_page(self, bundle, html_path):
        """The page embeds exactly graph.json + manifest.json of the bundle."""
        html = html_path.read_text(encoding="utf-8")
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertNotIn(DATA_TAG, html)                 # the placeholder was replaced
        self.assertNotIn("http://", html.replace("http://www.w3.org/2000/svg", ""))
        self.assertNotIn("https://", html)               # offline: no CDN
        data = embedded_data(html)
        graph = json.loads((bundle / "graph.json").read_text(encoding="utf-8"))
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(data["graph"], graph)
        self.assertEqual(data["manifest"], manifest)
        # the embedded JSON is inside one <script>: nothing in it closes the element
        start = html.index('<script id="bundle-data"')
        self.assertEqual(html.count("</script>", start, html.index("</script>", start) + 9), 1)
        return data


# ------------------------------------------------------------------ template smoke test
class TestTemplate(unittest.TestCase):
    def test_template_placeholder_parses(self):
        html = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(html.count(DATA_TAG), 1)
        self.assertIsNone(embedded_data(html))           # "null" is valid JSON
        self.assertNotIn("<script src", html)            # every script inline
        self.assertNotIn("<link", html)
        self.assertNotIn("https://", html)

    def test_render_round_trips_awkward_strings(self):
        data = {"graph": {"nodes": [], "outputs": [], "x": "</script><b>\u2028&'\""}}
        html = render(data)
        self.assertEqual(embedded_data(html), data)
        self.assertNotIn("</script><b>", html)

    def test_doc_json_examples_parse(self):
        """Every ```json block of the spec, appendix A included, is JSON
        (with "..." placeholders inside strings)."""
        text = DOC.read_text(encoding="utf-8")
        blocks = re.findall(r"```json\n(.*?)```", text, re.S)
        self.assertGreaterEqual(len(blocks), 5)
        timings = None
        for b in blocks:
            if '"...the fused IR' in b:                  # the plan example elides the graph
                b = re.sub(r'"graph": \{.*?\}\n', '"graph": {}\n', b, flags=re.S)
            doc = json.loads(b)
            if doc.get("format") == "ng-timings":
                timings = doc
        self.assertIsNotNone(timings)
        for s in timings["steps"]:
            self.assertIn("members", s)
            self.assertIn("ms", s)


# ------------------------------------------------------------------ CLI on the toy bundle
class TestToy(VizCase):
    def make(self):
        g, inputs = toy_graph(np.float32)
        p = self.dir / "toy.bundle"
        save_bundle(g, p, name="toy")
        return p, inputs

    def test_cli_embeds_graph(self):
        p, _ = self.make()
        out = self.dir / "toy.html"
        msg = run_cli([str(p), "-o", str(out)])
        self.assertIn("toy", msg)
        data = self.check_page(p, out)
        self.assertEqual(data["plans"], [])
        self.assertFalse((p / "compiled").exists())     # the bundle was only read

    def test_cli_compile_and_profile(self):
        p, _ = self.make()
        out = self.dir / "toy.html"
        run_cli([str(p), "-o", str(out), "--compile", "numpy", "--profile", "--runs", "2"])
        data = self.check_page(p, out)
        [entry] = data["plans"]
        self.assertEqual(entry["label"], "compiled/numpy")
        plan, t = entry["plan"], entry["timings"]
        self.assertEqual(plan["format"], "ng-compiled-plan")
        self.assertEqual(t["format"], "ng-timings")
        self.assertEqual([s["members"] for s in t["steps"]], [s["members"] for s in plan["fusion_map"]])
        self.assertTrue(any(s["kind"] == "kernel" for s in plan["fusion_map"]))
        # every original node is in exactly one step: the viewer's fusion coloring needs this
        members = [m for s in plan["fusion_map"] for m in s["members"]]
        self.assertEqual(sorted(members), sorted(n["id"] for n in data["graph"]["nodes"]))

    def test_extra_timings_file_goes_with_its_plan(self):
        p, _ = self.make()
        compile_bundle(p, "numpy")
        t = self.dir / "elsewhere.json"
        profile_bundle(p, "numpy", runs=1, out=t)
        data = collect(p, timings=[t])
        self.assertEqual(len(data["plans"]), 1)
        self.assertEqual(data["plans"][0]["timings"]["format"], "ng-timings")

    def test_tampered_bundle_refused(self):
        p, _ = self.make()
        (p / "graph.json").write_bytes((p / "graph.json").read_bytes() + b" ")
        with self.assertRaises(BundleError):
            collect(p)
        self.assertEqual(collect(p, verify=False)["manifest"]["name"], "toy")


# ------------------------------------------------------------------ profile hook
class TestProfile(VizCase):
    def test_steps_cover_plan(self):
        g, inputs = toy_graph(np.float32)
        p = self.dir / "toy.bundle"
        save_bundle(g, p, name="toy")
        for backend in ("numpy", "eager"):
            c = compile_bundle(p, backend, write=False)
            t = profile_steps(c, inputs, runs=2)
            self.assertEqual(t["backend"], backend)
            self.assertEqual(t["device"], "cpu")
            self.assertEqual(len(t["steps"]), len(c.plan["fusion_map"]))
            self.assertTrue(all(s["ms"] >= 0 for s in t["steps"]))
            self.assertAlmostEqual(t["total_ms"], sum(s["ms"] for s in t["steps"]), places=4)
            self.assertEqual(t["bundle"], c.plan["bundle"])
            # the timed run still computes the right thing (zeros are fine inputs)
            np.testing.assert_array_equal(c(*inputs)[0], g.outputs[0])

    def test_device_plan_refused(self):
        class FakeDevice:
            pass
        g, _ = toy_graph(np.float32)
        p = self.dir / "toy.bundle"
        save_bundle(g, p, name="toy")
        c = compile_bundle(p, "numpy", write=False)
        c.device = FakeDevice()  # pyright: ignore[reportAttributeAccessIssue]
        with self.assertRaises(BundleError):
            profile_steps(c)


# ------------------------------------------------------------------ nami-lm shaped
def group_keys(graph):
    """The viewer's block rule (GROUP_RE in bundle_viewer.html), in Python."""
    return sorted({m.group(1) for d in graph["params"]
                   for m in [re.match(r"^([A-Za-z_]\w*\.\d+)\.", d["id"])] if m})


class TestNamiShaped(VizCase):
    def test_cli_embeds_graph_with_blocks(self):
        g, _ = tiny_nami()
        p = self.dir / "nami.bundle"
        save_bundle(g, p, name="nami-shaped")
        compile_bundle(p, "numpy")
        out = self.dir / "nami.html"
        run_cli([str(p), "-o", str(out)])
        data = self.check_page(p, out)
        self.assertEqual(group_keys(data["graph"]), ["blocks.0", "blocks.1"])
        self.assertEqual(data["plans"][0]["timings"], None)
        self.assertEqual(data["plans"][0]["plan"]["backend"], "numpy")


@unittest.skipUnless(os.environ.get("NAMI_LM_DIR"), "set NAMI_LM_DIR to a nami-lm checkpoint dir")
class TestNamiExport(VizCase):
    def test_runs_best_page(self):
        from tests.test_bundle import _tree_hash
        src = os.environ["NAMI_LM_DIR"]
        before = _tree_hash(src)
        p = self.dir / "nami.bundle"
        export_nami(src, p)
        profile_bundle(p, "numpy", runs=1)
        out = self.dir / "nami.html"
        run_cli([str(p), "-o", str(out)])
        data = self.check_page(p, out)
        keys = group_keys(data["graph"])
        self.assertGreaterEqual(len(keys), 2)
        self.assertEqual(keys[0], "blocks.0")
        self.assertIsNotNone(data["plans"][0]["timings"])
        self.assertLess(out.stat().st_size, 2 << 20)     # JSON only, no weights
        self.assertEqual(_tree_hash(src), before)        # runs/best untouched


if __name__ == "__main__":
    unittest.main()
