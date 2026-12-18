"""158M StarCoder: copy score of the first token (ICLR Fig 7A, ICLR-19; App E.3 Table 7, ICLR-23).

The copy score of a model = the largest half-B copy score among its top-5 heads ranked on half A of the
renamed view (ID and OOD views). Runs the STUDENT's add_mech45.py (the Fig 7A pipeline) unchanged
through codelab.legacy, one worker per (seed, arm), under Python 3.10 / torch 2.5.1 (the printed
environment: 1,958 functions, 13,327 queries per seed). See README.md.
"""
import json
import math
import shutil
import statistics as st
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
T2 = 4.302652729911275
PAIRS = [("halfvar", "plain"), ("poolvar", "plain"), ("halfvar", "poolvar")]


def run(seed, arm):
    L.record_gpu()
    rd = L.mirror([seed], [arm], source="m158_runs_py310mech")
    args = ["--worker", arm, "snap100"] + (["--smoke"] if profile.smoke() else [])
    L.run_script(str(profile.path("m158_student_mech_script")), rd, args=args, arms=[arm], python="py310_python",
                 extra_env={"S25_REPRO": str(profile.path("m158_s25_repro")), "PYTHONPATH": ""})
    out = rd[0] / "results" / "raw_mech45" / f"{arm}_snap100.json"
    shutil.copy(out, results.folder() / f"{arm}_snap100.json")
    r = json.loads(out.read_text())["result"]["splitB"]
    results.add("copy_score.csv", seed=seed, arm=arm, n_functions=json.loads(out.read_text())["result"]["n_functions"],
                n_queries=r["id"]["n_score_queries"], copy_id=r["id"]["highest_copy_score"],
                copy_ood=r["ood"]["highest_copy_score"])


def summarize():
    t = results.read("copy_score.csv", which="smoke" if profile.smoke() else "latest")
    # rule R0, per (seed, arm): the raw result equal to the stored py310 run (minus run-specific fields)
    chk = []
    for folder in results.run_folders():
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        for f in folder.glob("*_snap100.json"):
            cell = json.loads((folder / "config.json").read_text()).get("cell", {})
            ref = profile.path("m158_runs_py310mech") / L.RUNS[cell["seed"]] / "results" / "raw_mech45" / f.name
            a, b = json.loads(f.read_text())["result"], json.loads(ref.read_text())["result"]
            for d in (a, b):
                d.pop("model", None), d.pop("minutes", None)
            chk.append(dict(seed=cell["seed"], arm=cell["arm"], identical_to_stored=a == b))
    results.save("check_against_stored.csv", pd.DataFrame(chk))
    stored = pd.DataFrame(json.loads((profile.path("analysis_e4") / "copy_score_per_seed_py310.json").read_text()))
    m = t.merge(stored, on=["seed", "arm"], suffixes=("", "_stored"))
    m["abs_diff"] = (m.copy_id - m.copy_id_stored).abs().combine((m.copy_ood - m.copy_ood_stored).abs(), max)
    results.save("check_against_paper.csv", m[["seed", "arm", "copy_id", "copy_id_stored", "copy_ood", "copy_ood_stored", "abs_diff"]])
    rows = []
    for h, p in PAIRS:
        for col in ("copy_id", "copy_ood"):
            a = t.set_index(["arm", "seed"])[col]
            d = [a[(h, s)] - a[(p, s)] for s in SEEDS if (h, s) in a and (p, s) in a]
            if len(d) == 3:
                mu, sd = st.mean(d), st.stdev(d)
                hw = T2 * sd / math.sqrt(3)
                rows.append(dict(pair=f"{h}-{p}", view=col, mean=mu, lo=mu - hw, hi=mu + hw, per_seed=" ".join("%+.3f" % x for x in d)))
    results.save("paired.csv", pd.DataFrame(rows))                      # Table 7 (ICLR-23)
    print(pd.DataFrame(chk).to_string()); print(m.to_string()); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS), summarize=summarize, resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
