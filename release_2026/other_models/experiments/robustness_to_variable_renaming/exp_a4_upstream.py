"""A4: which earlier components tell a copy head where to look?

Writes results/upstream.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="upstream"))
