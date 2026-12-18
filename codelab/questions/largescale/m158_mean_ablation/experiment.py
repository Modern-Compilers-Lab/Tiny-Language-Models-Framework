"""158M StarCoder: Fig 7B, ICLR-20: first-token accuracy on split B after MEAN-ablating the top-k copy heads (k = 1..15) vs 10 random head sets; gate .214/.298.

Runs the original add_meanablate45.py (poolvar package) unchanged through codelab.legacy, one worker per
(seed, arm), with the environment that produced the printed numbers (meanabl45_env: Python 3.12,
torch 2.11), on a private mirror of runs_rescore/ (the run folders of the poolvar run that wrote
poolvar_results/meanabl45_numbers.md). See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
SCRIPT, RAW, NUMBERS = "add_meanablate45.py", "raw_meanabl45", "meanabl45_numbers.md"


def run(seed, arm):
    L.record_gpu()
    L.worker_cell(SCRIPT, RAW, seed, arm)


def summarize():
    cells = L.cell_outputs()
    rows = L.compare_raw(cells, RAW)
    results.save("check_against_stored.csv", pd.DataFrame(rows))
    # its ZERO-ablation columns are read from add_mech45.py's outputs (question largescale/m158_mech45)
    try:
        mech = L.cell_outputs(question="largescale/m158_mech45")
    except Exception:
        mech = {}
    same = L.plot_only_table(SCRIPT, RAW, NUMBERS, cells, ARMS, extra_raw={"raw_mech45": mech})
    results.save("check_against_paper.csv", pd.DataFrame([dict(table=NUMBERS, identical_to_stored_table=same)]))
    print(pd.DataFrame(rows).to_string())
    print("table identical to the stored", NUMBERS, ":", same)


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS), summarize=summarize, resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
