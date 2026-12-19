"""Does more name diversity in training remove brittleness to renaming? (TinyLM Fig. percentages_small_scale)

Six TinyTracers trained on 24M programs whose names cover q = 0.1..80% of the name space; each
of the 24 checkpoints traces 1,024 test programs (ID) and, of those it got right, the renamed
copies with names never used in training (RV). See README.md.
"""
import re
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from tinylm import cli, models, profile, results
from tinylm.data import names, tinypy
from tinylm.data.records import Dataset
from tinylm.data.transforms import rename_all

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1].parent / "tracing"))
import tinylm_tracers as tl  # noqa: E402

LEVELS = [0.1, 1, 10, 20, 40, 80]        # % of the name space (rarity = level / 100); "80" measured 70%
SOURCES = ["logs", "stored", "retrain"]
# logs:    hard-accuracy printed by Ibrahim's simple_arch.py runs (asset ibrahim_logs)
# stored:  their checkpoints re-scored by TinyLM (asset ibrahim_checkpoints + ibrahim_datasets)
# retrain: their generator and recipe, retrained by TinyLM (cluster, 4 GPUs per level)
RUN = "checkpoints1_{level:g}"           # under ibrahim_checkpoints (simple_alpha_train; on the original machine a symlink
#   mirror maps level 1 to checkpoints1_1_archive (24 files; checkpoints1_1 has 4) and 80 to checkpoints1_80_backed)
DATA = "data_{level:g}_p/test.txt"       # under ibrahim_datasets
# Under ibrahim_logs (their 3Evaluations): the sweep's eval folders, levels 0.1/1/10 in
# simple_alpha/results_archive (216 per level) and 20/40/80 in simple_alpha/results_extended.
# Not read: simple_alpha_archive/results (same 0.1/1/10 folders again) and simple_alpha/results
# (4 level-10 folders re-run), which would count the same runs twice (checked on the original machine).
LOG_TREES = ["simple_alpha/results_archive", "simple_alpha/results_extended"]
RENAMER_SEED = 564                       # VariableRenamer in indistrebution_perturbator.py
N_PROGRAMS, SEED = 24_000_000, 1


def run(level, source):
    if source == "logs":
        return read_logs(level)
    if source == "stored":
        if profile.smoke():
            test = tl.programs(tl.rq1_script(), 8, rarity=level / 100)
            checkpoints = [models.new("tinytracer-21m", vocab_size=52, seed=0, n_layer=2, n_head=4, n_embd=32).eval()]
        else:
            test = tinypy.read_trace_file(profile.path("ibrahim_datasets") / DATA.format(level=level))
            checkpoints = map(tl.load_checkpoint, tl.stored_checkpoints(profile.path("ibrahim_checkpoints") / RUN.format(level=level),
                                                                    "checkpoint_*.pth"))   # not optimizer_*.pth
    else:
        folder = tl.trained(str(tl.generators.RQ_SCRIPTS["alpha"]), N_PROGRAMS, SEED, rarity=level / 100,
                            smoke=profile.smoke())
        test = tinypy.read_trace_file(folder / "test.txt")
        checkpoints = map(tl.load_snapshot, tl.snapshots(folder))
    for i, model in enumerate(checkpoints, start=1):
        results.add("curve.csv", level=level, source=source, checkpoint=i, **rv_scores(model, test, level))


def rv_scores(model, test, level):
    """ID accuracy, then the RQ2 renamed set: the programs traced correctly, every variable renamed
    with names this coverage never produces (the renamer's state runs on across programs)."""
    test = Dataset(list(test)[:tl.TEST_SIZE])
    ident = tl.score(model, test)
    kept = set(ident.per_item.query("correct").id)
    correct = test.filter(lambda r: r.meta["index"] in kept)
    renamer = names.coverage(level / 100).reserved(seed=RENAMER_SEED)
    rv = tl.score(model, rename_all(correct, renamer)) if len(correct) else None
    rv_correct = rv.correct if rv else 0
    return dict(n=len(test), id_acc=ident.accuracy, id_correct=ident.correct, rv_correct=rv_correct,
                rv_retention=rv_correct / max(1, len(correct)),        # what the paper plots
                rv_shared=rv_correct / len(test))                       # what its text says


def read_logs(level):
    """One row per model-eval.log of a folder eval_jobs1_{checkpoint}_{task}_p_{level} (hard, soft
    in %), checkpoint = round(fraction x 24) (1..24, as the stored / retrain curve)."""
    root = profile.path("ibrahim_logs")
    if not root.exists():
        raise profile.MissingAsset(f"ibrahim_logs not available here ({root}); run on the original machine")
    pattern = re.compile(rf"eval_jobs1_(.+?)_(\w+?)_p_{level:g}$")
    logs = [log for tree in LOG_TREES if (root / tree).exists() for log in sorted((root / tree).rglob("model-eval.log"))]
    for log in logs:
        m = pattern.search(log.parent.name)
        if m:
            hard, soft = tl.log_accuracy(log)
            results.add("logs.csv", level=level, checkpoint=tl.log_folder(log.parent.name, 24)["checkpoint"],
                        checkpoint_file=m.group(1), task=m.group(2), hard=hard, soft=soft, path=str(log))


def logs_curve(logs):
    """logs.csv as curve.csv rows (source "logs"): id_acc = their ID hard accuracy, rv_retention =
    their semantic_preserving_ID hard accuracy. That set is the renamed copies of the ID programs the
    checkpoint traced correctly (its denominator is the ID correct count: level 10, checkpoint
    1.00, 819 / 1,021 = 80.22%, ID 1,021 = 99.71%; checked 17 Dec), i.e. rv_retention."""
    ok = logs.checkpoint.notna() & logs.task.isin(["ID", "semantic_preserving_ID"])
    t = logs[ok].pivot_table(index=["level", "checkpoint"], columns="task", values="hard", aggfunc="first") / 100
    t = t.rename(columns={"ID": "id_acc", "semantic_preserving_ID": "rv_retention"}).reset_index()
    t["checkpoint"] = t.checkpoint.astype(int)
    t.insert(1, "source", "logs")
    return t


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    d = results.read("curve.csv", which=which)
    try:
        logs = results.read("logs.csv", which=which)
        if "checkpoint_file" in logs:                    # logs cells run since 17 Dec
            d = pd.concat([d, logs_curve(logs)], ignore_index=True)
    except FileNotFoundError:
        pass
    results.save("fig_percentages_small_scale.csv", d)
    for source, s in d.groupby("source"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True, squeeze=False)
        for ax, (level, c) in zip(axes.flat, s.groupby("level")):
            ax.plot(c.checkpoint, 100 * c.id_acc, color="k", label="ID data")
            ax.plot(c.checkpoint, 100 * c.rv_retention, "o-", ms=3, label="unseen names (retention)")
            ax.plot(c.checkpoint, 100 * c.rv_shared, ":", label="unseen names (of all 1,024)")
            ax.set_title(f"diversity {level:g}%")
            ax.set_ylim(-5, 105)
        axes.flat[0].legend(fontsize=7)
        fig.supxlabel("training progress (M programs)")
        fig.supylabel("accuracy (%)")
        fig.tight_layout()
        fig.savefig(results.folder() / f"fig_sweep_{source}.pdf")
    try:
        results.save("logs_table.csv", results.read("logs.csv", which=which))
    except Exception as e:  # no log rows (smoke, or not on the original machine)
        print(f"no logs.csv: {e}")
    print(d.groupby(["source", "level"]).tail(1).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(level=LEVELS, source=SOURCES), summarize=summarize,
        resources=dict(gpus=4, hours=3))
