"""Which components build the copy heads' choice, and what they encode.

Writes results/features.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="features"))
