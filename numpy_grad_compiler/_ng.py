"""Find and import numpy-grad.

numpy-grad is not pip-installable, so (like nami-lm) we look for a checkout:
  1. $NUMPY_GRAD_PATH
  2. ./.deps/numpy-grad   (e.g. `git -C ../numpy-grad archive main | tar -x -C .deps/numpy-grad`)
  3. ../numpy-grad        (a sibling checkout)
If `import numpy_grad` already works (it is on sys.path), nothing is added.

We only READ numpy-grad. Nothing here changes it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _candidates():
    if os.environ.get("NUMPY_GRAD_PATH"):
        yield Path(os.environ["NUMPY_GRAD_PATH"])
    yield _ROOT / ".deps" / "numpy-grad"
    yield _ROOT.parent / "numpy-grad"


def import_numpy_grad():
    # `import numpy_grad.ops`: numpy_grad already imports ops (via nn); naming it
    # here only lets type checkers see `ng.ops`.
    try:
        import numpy_grad.ops
        return numpy_grad
    except ImportError:
        pass
    for p in _candidates():
        if (p / "numpy_grad").is_dir():
            sys.path.insert(0, str(p))
            import numpy_grad.ops
            return numpy_grad
    raise ImportError("numpy_grad not found: set NUMPY_GRAD_PATH to a numpy-grad checkout")


ng = import_numpy_grad()
