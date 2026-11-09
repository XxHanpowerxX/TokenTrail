"""TokenTrail examiner tool: ingest, recover, report (tokentrail.exe menu, or python -m tokentrail).

acquire.py and extract.py are Josh's acquisition code, kept as written apart from the import.
Ingest needs only the standard library; recover imports recovery/ and the frozen poc/src.
"""

import sys
from pathlib import Path

VERSION = "0.2"

# Where case/ and work/ live: next to tokentrail.exe when frozen, else the repository root.
HOME = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
