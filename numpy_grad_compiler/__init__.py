"""numpy-grad-compiler v0: trace -> JSON IR -> validate -> fuse elementwise ops -> run.

    from numpy_grad_compiler import trace
    g = trace(lambda x: model(x), [x])     # eager once, records every op
    g.save("step.ir.json")
"""

from .trace import Graph, trace

__all__ = ["Graph", "trace"]
