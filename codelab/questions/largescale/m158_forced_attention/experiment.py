"""158M StarCoder: Sec 4.5 + App E.2, ICLR-21/22: forcing the top-k copy heads to attend to the right earlier occurrence repairs 76/78% of renaming failures at k = 12 (random 3/5%), 70/76% at k = 3 (random 19%); Table 6 heads.

Runs the original add_force45.py (poolvar package) unchanged through codelab.legacy, one worker per
(seed, arm), with the environment that produced the printed numbers (meanabl45_env: Python 3.12,
torch 2.11), on a private mirror of runs_rescore/ (the run folders of the poolvar run that wrote
poolvar_results/force45_numbers.md). See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
SCRIPT, RAW, NUMBERS = "add_force45.py", "raw_force45", "force45_numbers.md"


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
    ranked_heads(cells)


def ranked_heads(cells):
    """App E Table 6: the selected copy heads (result['ranked_top16'], rank order) of every model, from the
    cells' outputs (identical to the stored ones, check_against_stored.csv). The paper prints ranks 1-12
    (layer, head) for plain (low) and halfvar (high), seeds 1/2/3 = 1337/1338/1339; no scores."""
    import json
    rows = []
    for (seed, arm), f in sorted(cells.items()):
        for rank, h in enumerate(json.loads(f.read_text())["result"]["ranked_top16"], 1):
            rows.append(dict(arm=arm, seed=seed, rank=rank, layer=h["layer"], head=h["head"], score=h["score"]))
    results.save("ranked_top16.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS), summarize=summarize, resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
