"""Does renaming to another training name hurt as much as renaming to an OOD name?

Writes results/idswap.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="idswap"))
