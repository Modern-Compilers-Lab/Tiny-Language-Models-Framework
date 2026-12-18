"""Figure 7A: copy score of the heads ranked on half A, measured on half B.

Writes results/copyscore.json with no ablation sweep (--kmax 0).
"""

import sys

from run import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] + ["--kmax", "0"], experiment="copyscore"))
