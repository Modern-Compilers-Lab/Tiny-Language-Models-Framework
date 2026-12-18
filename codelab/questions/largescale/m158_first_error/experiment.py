"""158M StarCoder: where does a renaming error first fall inside the renamed name? (ICLR Sec 4.5 +
App E.2, ICLR-18: first token 89.6% plain / 96.9% halfvar; middle 9.7%; end 0.7%.)

Runs the original add_pairedloc45.py (poolvar package, with add_mech45.py's items and first-error
rule) unchanged through codelab.legacy, with the environment that produced the printed numbers
(meanabl45_env: Python 3.12, torch 2.11), on a private mirror of the run directories. See README.md.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar"]


def run(seed):
    L.record_gpu()
    rd = L.mirror([seed], ARMS)
    extra = ["--limit", "40", "--device", "cpu"] if profile.smoke() else []
    L.run_script("add_pairedloc45.py", rd, args=["--out", "pairedloc45_numbers.md"] + extra, arms=ARMS)
    for arm in ARMS:
        new = rd[0] / "results" / "pairedloc45" / f"{arm}_snap100.json"
        if new.exists():
            shutil.copy(new, results.folder() / f"{arm}_snap100.json")


def _cell_outputs():
    out = {}
    for folder in results.run_folders():
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        cfg = json.loads((folder / "config.json").read_text())
        seed = cfg.get("cell", {}).get("seed")
        for arm in ARMS:
            if (folder / f"{arm}_snap100.json").exists():
                out[(seed, arm)] = folder / f"{arm}_snap100.json"
    return out


def summarize():
    cells = _cell_outputs()
    rows = []
    for (seed, arm), f in sorted(cells.items()):
        ref = L.stored(seed, "pairedloc45", f"{arm}_snap100.json")
        a, b = json.loads(f.read_text()), json.loads(ref.read_text())
        a.pop("model", None), b.pop("model", None)
        rows.append(dict(seed=seed, arm=arm, identical_to_stored=a == b, n_functions=a.get("n_functions"),
                         n_items=a.get("n_items"), c2i=a["paired"]["all"]["c2i"],
                         stored_c2i=b["paired"]["all"]["c2i"]))
    results.save("check_against_stored.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string())
    # the printed table: the original script, on a mirror holding the cells' JSONs (no model is run)
    rds = L.mirror(sorted({s for s, _ in cells}), ARMS)
    for (seed, arm), f in cells.items():
        d = rds[sorted({s for s, _ in cells}).index(seed)] / "results" / "pairedloc45"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / f"{arm}_snap100.json")
    L.run_script("add_pairedloc45.py", rds, args=["--out", str(results.folder() / "pairedloc45_numbers.md"),
                                                  "--device", "cpu"], arms=ARMS, name="table")
    ref = profile.path("m158_numbers") / "pairedloc45_numbers.md"
    mine = (results.folder() / "pairedloc45_numbers.md").read_text()
    same = mine == ref.read_text()
    results.save("check_against_paper.csv", pd.DataFrame([dict(table="pairedloc45_numbers.md",
                                                               identical_to_stored_table=same)]))
    print("table identical to the stored pairedloc45_numbers.md:", same)


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS), summarize=summarize, resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
