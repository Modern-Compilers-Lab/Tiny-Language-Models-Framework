"""Role-matched renaming: frequent names that fit the variable's role.

Writes results/rolematch.json; needs --roles from roles.py.
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], experiment="rolematch"))
