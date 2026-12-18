"""158M StarCoder: the Python 3.12 add_mech45.py of the poolvar package (copy score, zero ablation of the top-k
copy heads, net first-error decomposition) on plain/halfvar/poolvar: the run behind poolvar_results/mech45_numbers.md
(ICLR-17 mechanism rows, TL-S6) and the zero-ablation columns of meanabl45_numbers.md. Runs the original
script unchanged through codelab.legacy, one worker per (seed, arm), meanabl45_env (Python 3.12, torch 2.11),
on a private mirror of runs_rescore/. NOT the Fig 7A pipeline (that is largescale/m158_copy_score, Python 3.10).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
SCRIPT, RAW, NUMBERS = "add_mech45.py", "raw_mech45", "mech45_numbers.md"


def run(seed, arm):
    L.record_gpu()
    L.worker_cell(SCRIPT, RAW, seed, arm)


def summarize():
    cells = L.cell_outputs()
    rows = L.compare_raw(cells, RAW)
    results.save("check_against_stored.csv", pd.DataFrame(rows))
    same = L.plot_only_table(SCRIPT, RAW, NUMBERS, cells, ARMS)
    results.save("check_against_paper.csv", pd.DataFrame([dict(table=NUMBERS, identical_to_stored_table=same)]))
    print(pd.DataFrame(rows).to_string())
    print("table identical to the stored", NUMBERS, ":", same)


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS), summarize=summarize, resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
