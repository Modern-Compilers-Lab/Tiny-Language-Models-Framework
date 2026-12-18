"""Continuation: the heads at the second token of a name, where the name can be matched,
next to the first token, where it cannot.

Writes results/continuation.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="continuation"))
