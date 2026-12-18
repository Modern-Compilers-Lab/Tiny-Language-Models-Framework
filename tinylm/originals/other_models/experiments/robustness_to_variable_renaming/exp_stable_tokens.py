"""A3 with unseen names that split into the same tokens everywhere.

Writes results/stabletok.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="stabletok"))
