"""Conflict: when the name and the structure point at different variables, which one wins?

Writes results/conflict.json and results/conflict_items.npz.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="conflict"))
