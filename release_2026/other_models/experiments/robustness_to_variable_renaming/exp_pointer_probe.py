"""Pointer probe: could a head of this model point at the right variable?

Writes results/pointerprobe.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="pointerprobe"))
