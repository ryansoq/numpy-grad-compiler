"""numpy-grad-compiler v0: trace -> JSON IR -> validate -> fuse elementwise ops -> run.

    from numpy_grad_compiler import trace, compile_graph
    g = trace(lambda x: model(x), [x], params=model)   # eager once, records every op
    g.save("step.ir.json")                             # readable JSON, one node per line
    fast = compile_graph(g, backend="auto")            # OpenCL if possible, else NumPy
    logits = fast(x)[0]
"""

from .runtime import compile_graph, run
from .trace import Graph, trace

__all__ = ["Graph", "compile_graph", "run", "trace"]
