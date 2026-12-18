"""QK1, QK2, QK3 and QK5: why a copy head attends to the wrong position after renaming.

Writes results/qkfail.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="qkfail"))
