"""Which attention heads copy the end of a variable name, and do they need diversity? (ICLR Figs 3-5)

For each TinyTracer (diversity pct, training seed): rank heads by copy score on renamed programs,
then zero the top heads (3 heads vs 50 random triples; then the top 1..15 vs 10 random sets) and
measure the accuracy of the name-ending delimiter. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

from codelab import cli, legacy, profile, results
from codelab.interp.methods.ablation import ablation_curve
from codelab.interp.methods.copy_score import copy_score
from codelab.interp.positions import split_by_group
from codelab.interp.readouts import probe_accuracy

sys.path.insert(0, str(Path(__file__).parent))
from aziz_tracers import SEEDS, failure_probes, load_tracer, test_programs  # noqa: E402

PCTS = [0.5, 1, 10, 20, 30, 40, 50, 60, 70, 80]   # trained diversities (%)
IMPLEMENTATIONS = ["reference", "legacy", "native"]
# reference: Aziz's own outputs shipped in the repository (dry_framework_new/reference_results)
# legacy:    his scripts (dry_framework_new/05_xai) re-run on his checkpoints and probe files
# native:    CodeLab's copy_score / ablation_curve on the same checkpoints
TOP_K, N_RANDOM_TOP, MAX_K, N_RANDOM_CUMULATIVE = 3, 50, 15, 10
SPLIT_SEED = 0          # heads are ranked on half A of the programs, measured on half B
DFN = "release_2026/dry_framework_new"
FIG5_PCTS = [10, 20, 40, 60, 80]


def run(pct, seed, implementation):
    if implementation == "native":
        copy, ablation, cumulative = native(pct, seed)
    else:
        folder = legacy.script_path(f"{DFN}/reference_results")
        if implementation == "legacy":
            if profile.smoke():
                print("smoke: the legacy path needs Aziz's checkpoints; skipped")
                return
            folder = run_original_scripts(pct, seed)
        copy, ablation, cumulative = read_dfn_outputs(folder, pct, seed)
    tag = dict(pct=pct, seed=seed, implementation=implementation)
    results.save("copy.csv", copy.assign(**tag))
    results.save("ablation.csv", ablation.assign(**tag))
    results.save("cumulative.csv", cumulative.assign(**tag))


def native(pct, seed):
    """Copy score, top-3 ablation and cumulative ablation with CodeLab methods."""
    n_top, max_k, n_cum = (2, 4, 2) if profile.smoke() else (N_RANDOM_TOP, MAX_K, N_RANDOM_CUMULATIVE)
    probe_model = load_tracer(0.5, seed)          # probes come from this seed's 0.5% model
    ood, idp = failure_probes(probe_model, test_programs(0.5, "id"), test_programs(0.5, "ood"),
                              n=64 if profile.smoke() else 2048)
    model = load_tracer(pct, seed)
    table = copy_score(model, ood, seed=SPLIT_SEED, views={"ID": idp})
    ranking = list(zip(table.layer, table["head"]))
    _, half_b = split_by_group(list(range(len(ood))), SPLIT_SEED, group=lambda i: ood[i].group)
    ood_b, id_b = [ood[i] for i in half_b], [idp[i] for i in half_b]
    acc_ood = lambda edits: probe_accuracy(model, ood_b, edits)
    acc_id = lambda edits: probe_accuracy(model, id_b, edits)
    copy = pd.DataFrame([dict(heads=" ".join(f"L{l}H{h}" for l, h in ranking[:4]),
                              copy_top1_OOD=table.score_B[0], copy_top1_ID=table.score_B_ID[0],
                              n_eval=len(ood_b))])
    top = ablation_curve(acc_ood, ranking, ks=[TOP_K], controls=("unmatched",),
                         n_random=n_top)
    top_id = ablation_curve(acc_id, ranking, ks=[TOP_K], controls=())
    random_sets = top[top.condition == "unmatched"].metric
    base, ablated = top.metric[0], top[top.condition == "top"].metric.iloc[0]
    base_id, ablated_id = top_id.metric[0], top_id.metric.iloc[1]
    ablation = pd.DataFrame([dict(heads=top.heads.iloc[1], base_OOD=base, ablated_OOD=ablated,
                                  drop_OOD=base - ablated, base_ID=base_id, ablated_ID=ablated_id,
                                  drop_ID=base_id - ablated_id,
                                  rand_mean_OOD=random_sets.mean(), rand_sd_OOD=random_sets.std(),
                                  rand_mean_drop_OOD=base - random_sets.mean(),
                                  n_rand=len(random_sets))])
    curve = ablation_curve(acc_ood, ranking, ks=range(1, max_k + 1), controls=("unmatched",),
                           n_random=n_cum)
    cumulative = (curve[curve.k > 0].groupby(["k", "condition"]).metric.mean().unstack()
                  .rename(columns={"top": "topk_OOD", "unmatched": "rand_mean_OOD"})
                  .reset_index().assign(base_OOD=base))
    return copy, ablation, cumulative


def run_original_scripts(pct, seed):
    """Aziz's copy_score.py, ablate_heads.py and cumulative_ablation.py, unchanged."""
    common = ["--pct", f"{pct:g}", "--seed", seed, "--runs-dir", profile.path("aziz_checkpoints"),
              "--probe-dir", profile.path("aziz_copy_probes"), "--probe-seeds", seed,
              "--n-probes", 2048]
    out = results.folder() / "legacy" / "out"        # the scripts run in legacy/dfn/
    tag = f"pct{pct:g}_seed{seed}"
    legacy.run(f"{DFN}/05_xai/copy_score.py", common + ["--out-dir", "../out/copy"], name="dfn")
    legacy.run(f"{DFN}/05_xai/ablate_heads.py", common + [
        "--n-rand", N_RANDOM_TOP, "--copy-summary", out / f"copy/copy_{tag}_summary.csv",
        "--out-dir", "../out/ablation"], name="dfn")
    legacy.run(f"{DFN}/05_xai/cumulative_ablation.py", common + [
        "--max-k", MAX_K, "--n-rand", N_RANDOM_CUMULATIVE, "--copy-dir", "../out/copy",
        "--out-dir", "../out/cumulative"], name="dfn")
    for name, source in [("copy_summary_all.csv", f"copy/copy_{tag}_summary.csv"),
                         ("ablation_summary_all.csv", f"ablation/ablate_{tag}_summary.csv"),
                         ("cumulative_ablation_all.csv", f"cumulative/cumabl_{tag}_summary.csv")]:
        (out / name).write_bytes((out / source).read_bytes())   # the layout of reference_results
    return out


def read_dfn_outputs(folder, pct, seed):
    """Rows of one model (own-seed probes, as Figs 3-5) from Aziz's *_all.csv summaries."""
    def rows(name):
        d = pd.read_csv(Path(folder) / name)
        keep = (d.model_pct.astype(float) == float(pct)) & (d.model_seed == seed) & \
               (d.probe_seed == seed)
        return d[keep].drop(columns=["model_pct", "model_seed"]).reset_index(drop=True)
    copy = rows("copy_summary_all.csv")[["heads", "copy_top1_OOD", "copy_top1_ID", "n_eval"]]
    ablation = rows("ablation_summary_all.csv")
    cumulative = rows("cumulative_ablation_all.csv")[["k", "topk_OOD", "rand_mean_OOD", "base_OOD"]]
    return copy, ablation, cumulative


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    which = "smoke" if profile.smoke() else "latest"
    copy, abl, cum = (results.read(f, which=which) for f in
                      ("copy.csv", "ablation.csv", "cumulative.csv"))
    fig3 = copy.groupby(["implementation", "pct"])[["copy_top1_OOD", "copy_top1_ID"]].agg(["mean", "std"])
    fig4 = abl.groupby(["implementation", "pct"])[["drop_OOD", "drop_ID", "rand_mean_drop_OOD"]].agg(["mean", "std"])
    fig5 = cum.groupby(["implementation", "pct", "k"])[["topk_OOD", "rand_mean_OOD"]].mean()
    for name, table in [("fig3_copy_score.csv", fig3), ("fig4_ablation.csv", fig4),
                        ("fig5_cumulative.csv", fig5)]:
        table.columns = ["_".join(c) if isinstance(c, tuple) else c for c in table.columns]
        results.save(name, table.reset_index())
    for impl in copy.implementation.unique():
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
        g = fig3.loc[impl]
        for col in ("copy_top1_OOD", "copy_top1_ID"):
            axes[0].errorbar(g.index.astype(str), g[f"{col}_mean"], g[f"{col}_std"], label=col, marker="o")
        axes[0].set(xlabel="diversity (%)", ylabel="copy score (top head)", ylim=(0, 1.02))
        g = fig4.loc[impl]
        for col in ("drop_OOD", "drop_ID", "rand_mean_drop_OOD"):
            axes[1].errorbar(g.index.astype(str), g[f"{col}_mean"], g[f"{col}_std"], label=col, marker="o")
        axes[1].set(xlabel="diversity (%)", ylabel="drop in delimiter accuracy")
        g = fig5.loc[impl].reset_index()
        for p, part in g.groupby("pct"):
            if profile.smoke() or p in FIG5_PCTS:
                axes[2].plot(part.k, part.topk_OOD, marker="o", label=f"{p:g}%")
        axes[2].plot(*g.groupby("k").rand_mean_OOD.mean().reset_index().values.T, "k--", label="random")
        axes[2].set(xlabel="ablated heads k", ylabel="delimiter accuracy (OOD)", ylim=(0, 1.02))
        for ax in axes:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results.folder() / f"figs3to5_{impl}.pdf")


if __name__ == "__main__":
    cli(run, grid=dict(pct=PCTS, seed=SEEDS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=1))
