"""Run LangurTrace's src/ without KAPE."""

import argparse
import importlib.util
import os
import runpy
import sys


def check_imports(src):
    """Exit if any top-level package in src/ would be imported from elsewhere."""
    for name in sorted(os.listdir(src)):
        if not os.path.isdir(os.path.join(src, name)) or name.startswith(("_", ".")):
            continue
        # src/ packages have no __init__.py, so an installed package of the same name wins.
        spec = importlib.util.find_spec(name)
        where = list(spec.submodule_search_locations or []) if spec else []
        if not any(os.path.abspath(p).startswith(src + os.sep) for p in where):
            sys.exit(f"'{name}' resolves to {where or spec}, not {src}")


def main():
    """Set the profile variables, then run src/main.py with the remaining arguments."""
    ap = argparse.ArgumentParser(description=__doc__, epilog="Other arguments go to main.py.")
    ap.add_argument("src_dir")
    ap.add_argument(
        "--user",
        default=None,
        help="profile name to impersonate; omit to keep the real environment",
    )
    args, rest = ap.parse_known_args()

    if args.user:
        profile = rf"C:\Users\{args.user}"
        os.environ["USERPROFILE"] = profile
        os.environ["APPDATA"] = rf"{profile}\AppData\Roaming"
        os.environ["LOCALAPPDATA"] = rf"{profile}\AppData\Local"

    src = os.path.abspath(args.src_dir)
    sys.path.append(src)  # append, so src/ cannot shadow the stdlib or installed packages
    check_imports(src)
    sys.argv = [os.path.join(src, "main.py"), *rest]
    runpy.run_path(os.path.join(src, "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
