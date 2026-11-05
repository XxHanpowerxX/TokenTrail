"""Entry point: python -m tokentrail, and tokentrail.exe. No arguments opens the menu."""

import sys

from tokentrail.cli import main
from tokentrail.menu import run

if __name__ == "__main__":
    sys.exit(main() if len(sys.argv) > 1 else run())
