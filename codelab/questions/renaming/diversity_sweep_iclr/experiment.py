"""Accuracy during training on in-distribution vs renamed programs, six diversities (ICLR Fig. 2)

Every 1M-snippet checkpoint of Aziz's TinyTracers (diversity 0.5-70%, 3 seeds) traces 1,024
programs with training-diversity names (ID) and the same programs with unseen names (OOD).
Renamed accuracy = traced correctly in both (shared denominator). See README.md.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from codelab import cli, evaluate, legacy, profile, results

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "copy_heads"))
from aziz_tracers import CURVE_POOL, SEEDS, load_tracer, test_programs  # noqa: E402

PCTS = [0.5, 1, 10, 20, 40, 70]
SHARDS = range(24)                       # one checkpoint per 1M training snippets
IMPLEMENTATIONS = ["legacy", "native"]
# legacy: his eval_checkpoint.py in "curve" mode, unchanged
# native: codelab.evaluate.trace_exact_match(definition="dry")
DFN = "release_2026/dry_framework_new"


def run(pct, seed, implementation):
    shards = [23] if profile.smoke() else SHARDS
    if implementation == "legacy":
        if profile.smoke():
            print("smoke: the legacy path needs Aziz's checkpoints; skipped")
            return
        for shard in shards:
            d = run_original_script(pct, seed, shard)
            results.add("curve.csv", pct=pct, seed=seed, shard=shard, implementation=implementation,
                        n=len(d), id_acc=d.id_correct.mean(),
                        ood_acc=(d.id_correct.astype(bool) & d.ood_correct.astype(bool)).mean(),
                        ood_acc_all=d.ood_correct.mean())
        return
    id_programs = test_programs(pct, "id", pool=CURVE_POOL)
    ood_programs = test_programs(pct, "ood", pool=CURVE_POOL)
    for shard in shards:
        model = load_tracer(pct, seed, shard)
        id_ok = evaluate.trace_exact_match(model, id_programs, definition="dry").per_item.correct.values
        ood_ok = evaluate.trace_exact_match(model, ood_programs, definition="dry").per_item.correct.values
        results.add("curve.csv", pct=pct, seed=seed, shard=shard, implementation=implementation,
                    n=len(id_ok), id_acc=id_ok.mean(), ood_acc=(id_ok & ood_ok).mean(),
                    ood_acc_all=ood_ok.mean())


def run_original_script(pct, seed, shard):
    legacy.run(f"{DFN}/03_evaluation/eval_checkpoint.py", [
        "--pct", f"{pct:g}", "--seed", seed, "--shard", shard,
        "--runs-dir", profile.path("aziz_checkpoints"), "--data-dir", profile.path("aziz_data"),
        "--out-dir", "../out", "--num-test", 1024, "--start", 0, "--end", 1024, "--no-traces"],
        name="dfn")
    return pd.read_csv(results.folder() / "legacy" / "out" / f"eval_pct{pct:g}_seed{seed}_shard{shard:03d}.csv")


def summarize():
    d = results.read("curve.csv", which="smoke" if profile.smoke() else "latest")
    d["snippets_M"] = d.shard + 1
    g = d.groupby(["implementation", "pct", "snippets_M"])[["id_acc", "ood_acc", "ood_acc_all"]]
    t = g.agg(["mean", "std", "count"])
    t.columns = ["_".join(c) for c in t.columns]
    t = t.reset_index().fillna(0.0)
    results.save("fig2_training_curves.csv", t)
    for impl, s in t.groupby("implementation"):
        pcts = sorted(s.pct.unique())
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True, squeeze=False)
        for ax, p in zip(axes.flat, pcts):
            c = s[s.pct == p]
            for col, label in (("id_acc", "in-distribution"), ("ood_acc", "replaced names")):
                ax.plot(c.snippets_M, 100 * c[f"{col}_mean"], marker="o", ms=2, label=label)
                ax.fill_between(c.snippets_M, 100 * (c[f"{col}_mean"] - c[f"{col}_std"]),
                                100 * (c[f"{col}_mean"] + c[f"{col}_std"]), alpha=0.2)
            ax.set_title(f"diversity {p:g}%")
            ax.set_ylim(0, 102)
        axes.flat[0].legend(fontsize=8)
        fig.supxlabel("training snippets (M)")
        fig.supylabel("exact-match accuracy (%)")
        fig.tight_layout()
        fig.savefig(results.folder() / f"fig2_{impl}.pdf")
    print(t.groupby(["implementation", "pct"]).tail(1).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(pct=PCTS, seed=SEEDS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=2))
