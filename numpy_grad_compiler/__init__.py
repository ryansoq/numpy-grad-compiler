"""numpy-grad-compiler v0: trace -> JSON IR -> validate -> fuse elementwise ops -> run.

    from numpy_grad_compiler import trace, compile_graph
    g = trace(lambda x: model(x), [x], params=model)   # eager once, records every op
    g.save("step.ir.json")                             # readable JSON, one node per line
    fast = compile_graph(g, backend="auto")            # OpenCL if possible, else NumPy
    logits = fast(x)[0]

    save_bundle(g, "model.bundle", name="m")           # portable: graph.json + weights.npz
    fast = compile_bundle("model.bundle")              # no Python model needed (docs/bundle-format.md)
"""

from .runtime import compile_graph, run
from .trace import Graph, trace

_BUNDLE = ("compile_bundle", "dump_fusion_map", "load_bundle", "save_bundle")


def __getattr__(name):
    # lazy, so `python -m numpy_grad_compiler.bundle` does not import bundle twice
    if name in _BUNDLE:
        from . import bundle
        return getattr(bundle, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Graph", "compile_bundle", "compile_graph", "dump_fusion_map", "load_bundle",
           "run", "save_bundle", "trace"]
