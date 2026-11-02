"""Token recovery from llama.cpp slot files, with a verdict per KV cell.

Importing the package puts poc/src on sys.path, since the frozen PoC modules are not a package.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_POC_SRC = os.path.join(REPO, "poc", "src")
if _POC_SRC not in sys.path:
    sys.path.insert(0, _POC_SRC)
