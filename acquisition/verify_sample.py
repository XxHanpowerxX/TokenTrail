"""Check a downloaded public sample folder against its manifest.json: python verify_sample.py DIR."""

import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
bad = [name for name, info in manifest["files"].items()
       if not (root / name).is_file()
       or hashlib.sha256((root / name).read_bytes()).hexdigest() != info["sha256"]]
print(f"{len(manifest['files']) - len(bad)}/{len(manifest['files'])} files match")
for name in bad:
    print("FAILED:", name)
sys.exit(1 if bad else 0)
