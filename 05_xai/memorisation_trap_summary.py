#!/usr/bin/env python3
"""
Merge the memorisation-trap results of every model.

    python3 memorisation_trap_summary.py RESULTS/xai/trap

Writes (in the results folder)
    trap_summary_all.csv     every per-model summary row, concatenated
    trap_headline.csv        one row per (pct, name length, is_bait, k-cut, delimiter-cut):
                             mean and sd over the 3 training seeds of the pooled-arm rates,
                             plus the sd over the 3 renaming draws (mean over seeds)
    trap_headline.md         the k = 1 / '=' cut and the all-positions cut, readable
    trap_overruns_all.csv.gz every overrun of every model (name -> what the model wrote)

Reading the headline
    overrun_rate        P(model writes a letter where the name should end)
    gen_in_ID_rate      P(the name it writes is a TRAINING name | overrun)
    chance_gen_in_ID    the same rate for uniformly random extra letters
    gen_in_OOD_rate     P(the name it writes is an unseen held-out name | overrun), with its
                        chance: a plausible-string typist hits both sets at chance
    mass_valid / c_letter   share of the letter probability on letters that lead towards a
                        training name, vs the uniform share (no conditioning on failure)
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

RATES = ["overrun_rate", "gen_in_ID_rate", "chance_gen_in_ID", "gen_in_ID_x_chance",
         "gen_in_OOD_rate", "chance_gen_in_OOD", "first_valid_rate", "chance_first_valid",
         "mass_valid_mean", "c_letter_mean", "p_letter_mean", "too_long_rate"]
KEYS = ["model_pct", "L", "is_bait", "k_cut", "delim_cut"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "../work/results/xai/trap"
    files = sorted(glob.glob(os.path.join(out, "trap_pct*_seed*_summary.csv")))
    if not files:
        raise SystemExit(f"no trap_pct*_summary.csv in {out}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["model_pct"] = d.model_pct.astype(float)
    d.to_csv(os.path.join(out, "trap_summary_all.csv"), index=False)
    for c in RATES:
        if c not in d:
            d[c] = np.nan

    pooled = d[(d.arm == "all") & (d.draw == -1)]
    g = pooled.groupby(KEYS)
    head = g[RATES].agg(["mean", "std"])
    head.columns = [f"{a}_{b}" for a, b in head.columns]
    head["n_seeds"] = g.size()
    head["n_probes"] = g.n_probes.sum()
    head["n_overrun"] = g.n_overrun.sum()

    # renaming randomness: sd across the draws inside one model, then averaged over seeds
    per_draw = d[(d.arm == "all") & (d.draw >= 0)]
    dsd = (per_draw.groupby(KEYS + ["model_seed"])[["overrun_rate", "gen_in_ID_rate"]].std()
           .groupby(KEYS).mean().rename(columns=lambda c: f"{c}_draw_sd"))
    head = head.join(dsd).reset_index()
    head.to_csv(os.path.join(out, "trap_headline.csv"), index=False)

    show = ["model_pct", "L", "is_bait", "n_probes", "n_overrun",
            "overrun_rate_mean", "overrun_rate_std", "overrun_rate_draw_sd",
            "gen_in_ID_rate_mean", "gen_in_ID_rate_std", "chance_gen_in_ID_mean",
            "gen_in_OOD_rate_mean", "chance_gen_in_OOD_mean",
            "mass_valid_mean_mean", "c_letter_mean_mean"]
    fmt = lambda x: f"{x:.4f}"
    with open(os.path.join(out, "trap_headline.md"), "w") as f:
        for kc, dc, title in (("k1", "delim_eq", "first re-print of the name (k = 1), expected '='"),
                              ("k_all", "delim_all", "every name end in the trace")):
            t = head[(head.k_cut == kc) & (head.delim_cut == dc)][show]
            f.write(f"## {title}\n\nmean / sd over 3 training seeds; draw_sd = sd over 3 renamings\n\n")
            f.write(t.to_string(index=False, float_format=fmt))
            f.write("\n\n")
    print(open(os.path.join(out, "trap_headline.md")).read())

    ov = sorted(glob.glob(os.path.join(out, "trap_pct*_seed*_overruns.csv")))
    if ov:
        pd.concat([pd.read_csv(f) for f in ov], ignore_index=True).to_csv(
            os.path.join(out, "trap_overruns_all.csv.gz"), index=False)
    print(f"{len(files)} models -> {out}/trap_headline.csv, trap_summary_all.csv")


if __name__ == "__main__":
    main()
