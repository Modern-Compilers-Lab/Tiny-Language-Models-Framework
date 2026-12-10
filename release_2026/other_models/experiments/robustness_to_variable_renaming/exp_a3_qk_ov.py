"""A3: does a copy head fail to find the earlier name (QK) or to write it (OV)?

Writes results/qkov.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="qkov"))
