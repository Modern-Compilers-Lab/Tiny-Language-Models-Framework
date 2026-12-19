"""158M StarCoder: retention and absolute accuracy under renaming (ICLR Fig 6 and Table 4; TinyLM
fig:retention_scores and fig:absacc-large). No model runs of its own: it reads the per-item outputs of
largescale/m158_table4 (the student's decmech scorers, reproduced bitwise) and computes, per arm, seed
and N, accuracy, retained/baseline counts and retention exactly as the student's curves_5tasks.csv.
See README.md.
"""
import json

import numpy as np
import pandas as pd

from tinylm import cli, profile, results

ARMS = ["plain", "halfvar", "poolvar"]
SEEDS = [1337, 1338, 1339]
RUN_DIR = {1337: "s25_run", 1338: "s25_run_s1338", 1339: "s25_run_s1339"}
NS = [0, 1, 2, 4, 8]
SOURCE = "largescale/m158_table4"


def run():
    raise profile.MissingAsset(f"m158_retention has no cells: run {SOURCE} (--all), then --summarize here")


def _latest_outputs():
    """{tag: folder} of the latest finished non-smoke m158_table4 cell runs."""
    out = {}
    for folder in results.run_folders(question=SOURCE):
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        for npz in folder.glob("s13*_*.npz"):
            out[npz.stem] = folder                    # oldest first: later runs replace earlier ones
    return out


def summarize():
    rows = []
    for tag, folder in sorted(_latest_outputs().items()):
        seed, arm = int(tag[1:5]), tag.split("_", 1)[1]
        z = np.load(folder / f"{tag}.npz")
        for task, pre in (("idreproduction", "idrep"), ("vmloc_localization", "vmloc")):
            a0 = z[f"{pre}_N0"]
            for N in NS:
                aN = z[f"{pre}_N{N}"]
                scored = aN >= 0
                base = (a0 == 1) & scored                     # each arm's own N = 0-correct items
                rows.append(dict(task=task, arm=arm, seed=seed, N=N, accuracy=float((aN == 1).sum() / scored.sum()),
                                 correct=int((aN == 1).sum()), n_items=int(scored.sum()),
                                 retained=int((aN[base] == 1).sum()), baseline=int(base.sum()),
                                 retention=float((aN[base] == 1).mean()) if N else 1.0))
        cz = json.load(open(folder / f"{tag}.json"))["cloze_summary"]
        for N in NS:
            if N == 0:
                b = cz["N0_accuracy_safe"]
                rows.append(dict(task="cloze_all", arm=arm, seed=seed, N=0, accuracy=b["rate"], correct=b["k"],
                                 n_items=b["n"], retained=None, baseline=None, retention=1.0))
            else:
                r = cz[f"N{N}"]["retention_safe"]
                rows.append(dict(task="cloze_all", arm=arm, seed=seed, N=N, accuracy=cz[f"N{N}"]["accuracy_safe"],
                                 correct=None, n_items=None, retained=r["k"], baseline=r["n"], retention=r["rate"]))
    if not rows:
        raise results.NoRuns(f"No finished run of {SOURCE}.")
    per_seed = pd.DataFrame(rows)
    results.save("per_seed.csv", per_seed)
    summary = (per_seed.groupby(["task", "arm", "N"])[["accuracy", "retention"]].agg(["mean", "std", "count"])
               .reset_index())
    summary.columns = ["_".join(c).strip("_").replace("_std", "_sd") for c in summary.columns]
    results.save("summary.csv", summary)
    # rule R0: equal to the student's curves_5tasks.csv, per seed (snap100)
    chk = []
    for seed, d in RUN_DIR.items():
        cur = pd.read_csv(profile.path("m158_student_results") / d / "results" / "curves_5tasks.csv")
        cur = cur[(cur.snap == "snap100") & cur.task.isin(["idreproduction", "vmloc_localization", "cloze_all"])]
        for _, c in cur.iterrows():
            m = per_seed[(per_seed.task == c.task) & (per_seed.arm == c.arm) & (per_seed.seed == seed) & (per_seed.N == c.N)]
            if m.empty:
                continue
            m = m.iloc[0]
            chk.append(dict(task=c.task, arm=c.arm, seed=seed, N=c.N, accuracy_tinylm=m.accuracy, accuracy_student=c.accuracy,
                            retention_tinylm=m.retention, retention_student=c.retention,
                            abs_diff=max(abs(m.accuracy - c.accuracy), abs(m.retention - c.retention) if c.N else 0.0)))
    if chk:
        chk = pd.DataFrame(chk)
        results.save("check_against_stored.csv", chk)
        print("rows compared:", len(chk), "max |diff|:", chk.abs_diff.max())
    paired_table(per_seed)
    print(summary.to_string())


def paired_table(per_seed):
    """App D.4 Table 4b: halfvar - plain, same seed, for accuracy (all items) and retention (each arm's own
    N=0-correct items); mean, sample SD, 95% t-interval (df = 2), seeds with a negative difference -- the
    definition of runs/analysis/code/e1_table4_paired.py. per_seed keeps the script's 4-decimal string;
    per_seed_full the unrounded differences. Compared with the stored E1_table4_paired/table4_paired.csv."""
    import math
    import statistics as st
    T2 = 4.302652729911275
    seeds = sorted(RUN_DIR)
    rows = []
    for task in ("idreproduction", "vmloc_localization", "cloze_all"):
        for N in NS:
            for metric, col in (("acc", "accuracy"), ("ret", "retention")):
                if metric == "ret" and N == 0:
                    continue
                v = per_seed[(per_seed.task == task) & (per_seed.N == N)].set_index(["arm", "seed"])[col]
                a = [float(v[("plain", s)]) for s in seeds]
                b = [float(v[("halfvar", s)]) for s in seeds]
                d = [y - x for x, y in zip(a, b)]
                m, sd = st.mean(d), st.stdev(d)
                h = T2 * sd / math.sqrt(len(d))
                rows.append(dict(task=task, N=N, metric=metric, plain_mean=st.mean(a), halfvar_mean=st.mean(b),
                                 mean=m, sd=sd, lo=m - h, hi=m + h, n_neg=sum(x < 0 for x in d),
                                 per_seed=" ".join("%+.4f" % x for x in d),
                                 per_seed_full=" ".join("%+.10f" % x for x in d)))
    t = pd.DataFrame(rows)
    results.save("table4_paired.csv", t)
    ref = pd.read_csv(profile.path("analysis_results") / "E1_table4_paired" / "table4_paired.csv")
    c = t.merge(ref, on=["task", "N", "metric"], suffixes=("", "_stored"))
    num = ["plain_mean", "halfvar_mean", "mean", "sd", "lo", "hi"]
    c["max_abs_diff"] = c[[f"{k}" for k in num]].sub(c[[f"{k}_stored" for k in num]].to_numpy()).abs().max(axis=1)
    c["n_neg_equal"] = c.n_neg == c.n_neg_stored
    c["per_seed_equal"] = c.per_seed == c.per_seed_stored
    results.save("check_table4_paired_against_stored.csv",
                 c[["task", "N", "metric", "max_abs_diff", "n_neg_equal", "per_seed_equal"]])
    print("Table 4b rows:", len(c), "of", len(ref), "| max |diff|", c.max_abs_diff.max(),
          "| n_neg equal", int(c.n_neg_equal.sum()), "| per_seed equal", int(c.per_seed_equal.sum()))


if __name__ == "__main__":
    cli(run, grid={}, summarize=summarize, reads=[SOURCE])
