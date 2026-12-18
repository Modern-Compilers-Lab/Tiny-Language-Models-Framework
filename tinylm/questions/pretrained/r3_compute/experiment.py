"""Compute of the continued-pretraining runs (a 0.5B run about 7.3 hours on one A100; a StarCoder2-3B run
34.1--35.0 hours on one A100, 80 GB; 13 runs, about 7.2k tokens/s).
REBUILT FROM STORED OUTPUTS: reads the last JSON progress line of each stored training log
runs/work/logs/r3/<tag>.train.log (written by code/r3_cpt_train.py; elapsed_h excludes the segment lost before a resume).
No model is run.

    $PY experiment.py --all ; $PY experiment.py --summarize
"""
import json
from pathlib import Path

import pandas as pd

from tinylm import cli, profile, results

FAMILIES = {"q05": ["q05lr2_{a}_s{s}".format(a=a, s=s) for a in ("plain", "halfvar") for s in (1337, 1338, 1339)],
            "sc2": ["sc2lr2_{a}_s{s}".format(a=a, s=s) for a in ("plain", "halfvar") for s in (1337, 1338, 1339)]
            + ["sc2lr2m_halfvarmask_s%d" % s for s in (1337, 1338, 1339)]
            + ["sc2lr2q_quartervar_s%d" % s for s in (1337, 1338, 1339)] + ["sc2lr2t_halfvartag_s1337"]}


def run(family, source):
    assert source == "stored"
    logs = Path(profile.path("pretrained_code")).parent / "logs/r3"
    for tag in FAMILIES[family]:
        f = logs / f"{tag}.train.log"
        if not f.exists():
            results.add("train_time.csv", family=family, tag=tag, status="NOT RUN (log missing)", log=str(f))
            continue
        last = None
        for line in open(f):
            if line.startswith("{") and '"elapsed_h"' in line:
                last = json.loads(line)
        results.add("train_time.csv", family=family, tag=tag, status="ok", step=last["step"], tokens=last["tokens"],
                    elapsed_h=last["elapsed_h"], tok_per_s=last["tok_per_s"], log=str(f))


def summarize():
    t = results.read("train_time.csv")
    t = t[t.status == "ok"]
    s = t.groupby("family").agg(runs=("tag", "count"), elapsed_h_min=("elapsed_h", "min"), elapsed_h_max=("elapsed_h", "max"),
                                elapsed_h_mean=("elapsed_h", "mean"), tok_per_s_min=("tok_per_s", "min"),
                                tok_per_s_max=("tok_per_s", "max"), tok_per_s_mean=("tok_per_s", "mean"),
                                tokens_min=("tokens", "min")).reset_index()
    s["ktok_per_s_mean"] = s.tok_per_s_mean / 1000
    results.save("train_time_summary.csv", s)
    print(s.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(family=list(FAMILIES), source=["stored"]), summarize=summarize,
        resources=dict(gpus=0, hours=1, cpus=1, memory="4G"))
