"""Pointer: do the copy heads fail to retrieve a name, or do they hedge among variables?

Writes results/pointer.json and results/pointer_items.npz.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="pointer"))
