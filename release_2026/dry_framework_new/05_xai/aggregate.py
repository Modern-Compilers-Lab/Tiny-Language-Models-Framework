#!/usr/bin/env python3
"""
Merge the per-model *_summary.csv files of one XAI experiment into a single table.

    python3 aggregate.py copy       RESULTS/xai/copy        -> copy_summary_all.csv
    python3 aggregate.py ablation   RESULTS/xai/ablation    -> ablation_summary_all.csv
    python3 aggregate.py cumulative RESULTS/xai/cumulative  -> cumulative_ablation_all.csv
    python3 aggregate.py force      RESULTS/xai/force       -> force_all.csv

copy_summary_all.csv must exist before ablate_heads.py runs (it reads the selected heads
from it). The other merged tables are what 06_figures/make_figures.py reads.
A short pivot over the "own-seed" rows (model seed == probe seed) is printed as a check.
"""

import glob
import os
import sys

import pandas as pd

KINDS = {
    #  kind        file prefix  merged name                     sort keys after (probe_seed, model_seed, pct)
    "copy":       ("copy",   "copy_summary_all.csv",         []),
    "ablation":   ("ablate", "ablation_summary_all.csv",     []),
    "cumulative": ("cumabl", "cumulative_ablation_all.csv",  ["k"]),
    "force":      ("force",  "force_all.csv",                ["k", "condition", "draw"]),
}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in KINDS:
        raise SystemExit(f"usage: aggregate.py {{{'|'.join(KINDS)}}} DIR")
    kind, out = sys.argv[1], sys.argv[2]
    prefix, merged, extra = KINDS[kind]
    files = sorted(glob.glob(os.path.join(out, f"{prefix}_pct*_summary.csv")))
    if not files:
        raise SystemExit(f"no {prefix}_pct*_summary.csv in {out}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["_p"] = d.model_pct.astype(float)
    d = d.sort_values(["probe_seed", "model_seed", "_p"] + extra).drop(columns="_p")
    path = os.path.join(out, merged)
    d.to_csv(path, index=False)

    own = d[d.model_seed.astype(str) == d.probe_seed.astype(str)]
    fmt = lambda x: f"{x:.3f}"
    if kind == "copy":
        print(own.groupby("model_pct")[["copy_top1_OOD", "copy_top1_ID", "acc_eq_OOD",
                                        "acc_eq_ID"]].mean().to_string(float_format=fmt))
    elif kind == "ablation":
        print(own.groupby("model_pct")[["base_OOD", "drop_OOD", "drop_ID",
                                        "rand_mean_drop_OOD"]].mean().to_string(float_format=fmt))
    elif kind == "cumulative":
        print("'=' accuracy after zeroing the top-k heads (own-seed probes, mean over seeds)")
        print(own.pivot_table(index="model_pct", columns="k",
                              values="topk_OOD").to_string(float_format=fmt))
    elif kind == "force":
        sub = own[own.condition.isin(["copy_this", "random_this", "copy_other"])]
        print("rescue rate (own-seed probes, mean over seeds)")
        print(sub.pivot_table(index=["model_pct", "k"], columns="condition",
                              values="rescue_rate").to_string(float_format=fmt))
    print(f"\n{len(files)} files -> {path}")


if __name__ == "__main__":
    main()
