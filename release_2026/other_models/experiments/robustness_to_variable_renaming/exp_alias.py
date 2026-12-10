"""Alias: a wrapper that replaces local variables by aliases chosen from the structure of the
code alone, so that the model never reads or has to start an unfamiliar name.

Writes results/alias.json and results/alias_items.npz.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="alias"))
