"""Module entry point for `python -m yubi_bond_engine`."""

import sys
from yubi_bond_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
