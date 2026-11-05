"""Build dist/tokentrail.exe with PyInstaller (same steps as build_exe.ps1).

Run from the repository root with Python 3.11+:
    python build_exe.py            # install requirements + PyInstaller, run tests, build
    python build_exe.py --no-tests

PyInstaller builds for the system it runs on: on Windows the result is dist\\tokentrail.exe,
on Linux/macOS dist/tokentrail (no cross-compiling).
"""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*cmd: str) -> None:
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-tests", action="store_true", help="skip the unit tests")
    a = ap.parse_args()
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or later is needed")
    py = sys.executable
    run(py, "-m", "pip", "install", "--quiet", "-r", "poc/requirements.txt", "pyinstaller")
    if not a.no_tests:
        run(py, "-m", "unittest", "discover", "-s", "tests", "-t", ".")
    run(py, "-m", "PyInstaller", "--noconfirm", "--clean", "tokentrail.spec")
    exe = ROOT / "dist" / ("tokentrail.exe" if sys.platform == "win32" else "tokentrail")
    run(str(exe), "--version")
    print(f"\nBuilt {exe}\nSHA-256 {hashlib.sha256(exe.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
