"""Predicted or copied: is a name still produced when its earlier occurrences are hidden?

Writes results/predcopy.json.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="predcopy"))
