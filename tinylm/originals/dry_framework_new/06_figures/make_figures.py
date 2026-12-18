#!/usr/bin/env python3
"""
Rebuild the paper's tracing-model figures and tables from the pipeline's CSVs.

    python3 make_figures.py --eval-dir EVAL --results-dir RESULTS --out-dir RESULTS/paper

Writes to --out-dir (each part is skipped with a message if its input is missing):

  fig2_training_curves.{png,pdf}   Sec. 4.1 / Fig. 2  ID and renamed accuracy vs snippets seen
  fig2_training_curves.csv                            mean / std over seeds per (pct, shard)
  sec42_failure_localisation.{csv,md}  Sec. 4.2       share of OOD first failures at a name end
  fig3_copy_score.{png,pdf,csv}    Sec. 4.3 / Fig. 3  top-1 copy score, OOD vs ID
  fig4_ablation.{png,pdf,csv}      Sec. 4.3 / Fig. 4  drop in '=' accuracy, top-3 vs random
  fig5_cumulative.{png,pdf,csv}    Sec. 4.3 / Fig. 5  '=' accuracy after zeroing top-k heads
  table5_forced_attention.{csv,md} Sec. 4.4 / Table 5 (App. E.1) repairs at k = 3

Conventions (they reproduce the numbers printed in the paper from the original runs):
  * "renamed" accuracy in Fig. 2 = mean(id_correct AND ood_correct): only snippets the
    model traced correctly count, divided by the original number of snippets.
  * Figs. 3-5 use the "own-seed" rows: the model of seed S scored on the probes built
    from the failures of the 0.5% model of the SAME seed S. Mean and std over seeds.
  * Sec. 4.2 percentages are pooled over seeds, weighted by the number of analysed
    failures; `pct_name_end` is the paper's number, `pct_expected_eq` the strict '=' share.
  * Table 5 pools the three probe sets per model, then averages the rates over seeds.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED_LABEL = {"2345": 1, "97346": 2, "4089576": 3}


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"  -> {name}.png/.pdf")


def own_seed(d):
    return d[d.model_seed.astype(str) == d.probe_seed.astype(str)].copy()


def pct_axis(ax, pcts):
    ax.set_xticks(range(len(pcts)))
    ax.set_xticklabels([f"{p:g}" for p in pcts])
    ax.set_xlabel("variable-name diversity (%)")


def band(ax, x, mean, std, label, **kw):
    line, = ax.plot(x, mean, marker="o", label=label, **kw)
    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=line.get_color())


# -----------------------------------------------------------------------------
def fig2(eval_dir, out):
    files = glob.glob(os.path.join(eval_dir, "curves", "eval_pct*_seed*_shard*.csv"))
    if not files:
        print("Fig 2: no curve CSVs, skipped")
        return
    rows = []
    for f in files:
        m = re.search(r"eval_pct([0-9.]+)_seed(\d+)_shard(\d+)\.csv$", f)
        d = pd.read_csv(f)
        rows.append({"pct": float(m.group(1)), "seed": m.group(2), "shard": int(m.group(3)),
                     "id_acc": d.id_correct.mean(),
                     "ood_acc": (d.id_correct.astype(bool) & d.ood_correct.astype(bool)).mean()})
    t = pd.DataFrame(rows)
    t["snippets_M"] = t.shard + 1
    g = t.groupby(["pct", "snippets_M"])[["id_acc", "ood_acc"]].agg(["mean", "std", "count"])
    g.columns = ["_".join(c) for c in g.columns]
    g = g.reset_index().fillna(0.0)
    g.to_csv(os.path.join(out, "fig2_training_curves.csv"), index=False)

    pcts = sorted(g.pct.unique())
    ncol = 3
    nrow = int(np.ceil(len(pcts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for ax, p in zip(axes.flat, pcts):
        s = g[g.pct == p]
        band(ax, s.snippets_M.values, s.id_acc_mean.values, s.id_acc_std.values,
             "in-distribution", markersize=2)
        band(ax, s.snippets_M.values, s.ood_acc_mean.values, s.ood_acc_std.values,
             "renamed (unseen names)", markersize=2)
        ax.set_title(f"diversity {p:g}%")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(pcts):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("training snippets seen (M)")
    for ax in axes[:, 0]:
        ax.set_ylabel("exact-match accuracy")
    axes.flat[0].legend(fontsize=8)
    save(fig, out, "fig2_training_curves")


# -----------------------------------------------------------------------------
def sec42(results_dir, out):
    path = os.path.join(results_dir, "failures", "failures_summary.csv")
    if not os.path.exists(path):
        print("Sec 4.2: no failures_summary.csv, skipped")
        return
    d = pd.read_csv(path)
    d = d[d["set"] == "OOD"].copy()
    d["pct"] = d.pct.astype(float)
    rows = []
    for p, g in d.groupby("pct"):
        w = g.analysed
        rows.append({"pct": p, "seeds": len(g), "failures": int(g.failures.sum()),
                     "analysed": int(w.sum()),
                     "name_end_pooled": (g.pct_name_end * w).sum() / max(1, w.sum()),
                     "expected_eq_pooled": (g.pct_expected_eq * w).sum() / max(1, w.sum()),
                     "name_end_per_seed": " / ".join(f"{v:.1f}" for v in g.pct_name_end),
                     "first_step_pooled": (g.pct_step0 * w).sum() / max(1, w.sum())})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "sec42_failure_localisation.csv"), index=False)
    with open(os.path.join(out, "sec42_failure_localisation.md"), "w") as f:
        f.write("Share (%) of first OOD failures where a variable name should have ended\n")
        f.write("(paper: 91.2% at 0.5%, 93.7% at 1%; pooled over seeds)\n\n")
        try:
            f.write(t.to_markdown(index=False, floatfmt=".2f"))
        except ImportError:                       # to_markdown needs `tabulate`
            f.write(t.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        f.write("\n")
    print("  -> sec42_failure_localisation.csv/.md")
    print(t[["pct", "analysed", "name_end_pooled", "expected_eq_pooled"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))


# -----------------------------------------------------------------------------
def fig3(xai, out):
    path = os.path.join(xai, "copy", "copy_summary_all.csv")
    if not os.path.exists(path):
        print("Fig 3: no copy_summary_all.csv, skipped")
        return
    d = own_seed(pd.read_csv(path))
    d["pct"] = d.model_pct.astype(float)
    g = d.groupby("pct")[["copy_top1_OOD", "copy_top1_ID"]].agg(["mean", "std"]).fillna(0.0)
    g.to_csv(os.path.join(out, "fig3_copy_score.csv"))
    pcts = list(g.index)
    x = np.arange(len(pcts))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    band(ax, x, g[("copy_top1_OOD", "mean")].values, g[("copy_top1_OOD", "std")].values,
         "unseen (OOD) names")
    band(ax, x, g[("copy_top1_ID", "mean")].values, g[("copy_top1_ID", "std")].values,
         "training (ID) names")
    pct_axis(ax, pcts)
    ax.set_ylabel("copy score")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out, "fig3_copy_score")


# -----------------------------------------------------------------------------
def fig4(xai, out):
    path = os.path.join(xai, "ablation", "ablation_summary_all.csv")
    if not os.path.exists(path):
        print("Fig 4: no ablation_summary_all.csv, skipped")
        return
    d = own_seed(pd.read_csv(path))
    d["pct"] = d.model_pct.astype(float)
    cols = {"drop_OOD": "top-3 copy heads, OOD", "drop_ID": "top-3 copy heads, ID",
            "rand_mean_drop_OOD": "random 3 heads, OOD"}
    g = d.groupby("pct")[list(cols)].agg(["mean", "std"]).fillna(0.0)
    g.to_csv(os.path.join(out, "fig4_ablation.csv"))
    pcts = list(g.index)
    x = np.arange(len(pcts))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for c, lab in cols.items():
        band(ax, x, g[(c, "mean")].values, g[(c, "std")].values, lab)
    pct_axis(ax, pcts)
    ax.set_ylabel("drop in delimiter accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, out, "fig4_ablation")


# -----------------------------------------------------------------------------
def fig5(xai, out, pcts=(10, 20, 40, 60, 80)):
    path = os.path.join(xai, "cumulative", "cumulative_ablation_all.csv")
    if not os.path.exists(path):
        print("Fig 5: no cumulative_ablation_all.csv, skipped")
        return
    d = own_seed(pd.read_csv(path))
    d["pct"] = d.model_pct.astype(float)
    d = d[d.pct.isin([float(p) for p in pcts])]
    top = d.pivot_table(index="k", columns="pct", values="topk_OOD", aggfunc="mean")
    rnd = d.groupby("k").rand_mean_OOD.mean()
    t = top.copy()
    t["random"] = rnd
    t.to_csv(os.path.join(out, "fig5_cumulative.csv"))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for p in top.columns:
        ax.plot(top.index, top[p], marker="o", markersize=3, label=f"{p:g}%")
    ax.plot(rnd.index, rnd.values, "k--", label="random")
    ax.set_xlabel("number of ablated heads k")
    ax.set_ylabel("delimiter accuracy (OOD)")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(1, int(top.index.max()) + 1, 2))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, out, "fig5_cumulative")


# -----------------------------------------------------------------------------
def merge_heads(head_strings):
    """['L9H12 L9H13 L9H15', 'L9H12 L9H13 L9H14', ...] -> 'L9H12, L9H13, L9H14/15'"""
    per_set = [s.split() for s in head_strings]
    out = []
    for j in range(max(len(h) for h in per_set)):
        uniq = list(dict.fromkeys(h[j] for h in per_set if j < len(h)))
        layers = {u.split("H")[0] for u in uniq}
        if len(uniq) > 1 and len(layers) == 1:
            out.append(uniq[0] + "/" + "/".join(u.split("H")[1] for u in uniq[1:]))
        else:
            out.append("/".join(uniq))
    return ", ".join(out)


def table5(xai, out, k=3, pcts=(0.5, 1)):
    path = os.path.join(xai, "force", "force_all.csv")
    if not os.path.exists(path):
        print("Table 5: no force_all.csv, skipped")
        return
    d = pd.read_csv(path)
    d["pct"] = d.model_pct.astype(float)
    d = d[(d.k == k) & d.pct.isin(pcts)]
    rows = []
    for (p, s), g in d.groupby(["pct", "model_seed"]):
        this = g[g.condition == "copy_this"]
        sub = g[g.condition == "copy_this_sub"]
        oth = g[g.condition == "copy_other"]
        rnd = g[g.condition == "random_this"]
        n_fail = int(this.n_fail.sum())
        rows.append({
            "diversity": f"{p:g}%", "seed": SEED_LABEL.get(str(s), s),
            "selected heads (k=3)": merge_heads(this.sort_values("probe_seed").heads.tolist()),
            "failures": n_fail,
            "matching name": int(this.n_rescued.sum()),
            "matching rate": this.n_rescued.sum() / max(1, n_fail),
            "different name": f"{int(oth.n_rescued.sum())} / {int(sub.n_rescued.sum())} "
                              f"of {int(oth.n_fail.sum())}",
            "different rate": oth.n_rescued.sum() / max(1, oth.n_fail.sum()),
            "random heads": f"{int(rnd.n_rescued.sum())} / {int(rnd.n_fail.sum())}",
            "random rate": rnd.n_rescued.sum() / max(1, rnd.n_fail.sum()),
        })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "table5_forced_attention.csv"), index=False)
    means = t.groupby("diversity", sort=False)[["matching rate", "different rate",
                                                "random rate"]].mean()
    with open(os.path.join(out, "table5_forced_attention.md"), "w") as f:
        f.write("Forced attention, k = 3, repairs over failures pooled over the three probe sets\n")
        f.write("(paper Sec. 4.4: 22% / 37% matching, 15% / 25% different name, "
                "1% / 2% random heads at 0.5% / 1%)\n\n")
        f.write(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        f.write("\n\nMean over seeds\n")
        f.write(means.to_string(float_format=lambda x: f"{x:.3f}"))
        f.write("\n")
    print("  -> table5_forced_attention.csv/.md")
    print(means.to_string(float_format=lambda x: f"{x:.3f}"))


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="../work/eval")
    ap.add_argument("--results-dir", default="../work/results")
    ap.add_argument("--out-dir", default=None, help="default: {results}/paper")
    args = ap.parse_args()
    out = args.out_dir or os.path.join(args.results_dir, "paper")
    os.makedirs(out, exist_ok=True)
    xai = os.path.join(args.results_dir, "xai")

    print("Fig 2");   fig2(args.eval_dir, out)
    print("Sec 4.2"); sec42(args.results_dir, out)
    print("Fig 3");   fig3(xai, out)
    print("Fig 4");   fig4(xai, out)
    print("Fig 5");   fig5(xai, out)
    print("Table 5"); table5(xai, out)
    print(f"\nall outputs in {out}")


if __name__ == "__main__":
    main()
