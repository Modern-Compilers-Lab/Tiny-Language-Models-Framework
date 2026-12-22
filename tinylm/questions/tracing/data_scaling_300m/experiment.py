"""Does training on 15x more low-diversity data fix out-of-distribution tracing? (TinyLM fig:alpha_300,
fig:beta_300; ICLR App. C.2)

A TinyTracer trained on 300M Tiny-alpha (or beta) programs, 30 checkpoints (one per 10M programs),
each scored on ID and the five OOD sets. See README.md.
"""
import os
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from tinylm import cli, profile, results
from tinylm.data import tinypy

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1]))
import tinylm_tracers as tl  # noqa: E402

LANGUAGES = ["alpha", "beta"]
SOURCES = ["logs", "stored", "retrain"]
# logs: Ibrahim's eval logs (Q1/evaluation/exp2_*); stored: their exp2 checkpoints; retrain: TinyLM
N_PROGRAMS, SNAPSHOTS = 300_000_000, 30
CHECKPOINTS = "experiment_reboot/exp2_{language}/checkpoints1"     # under ibrahim_checkpoints (checked on the original machine)
# test files under ibrahim_datasets: tl.stored_test_file(language, set, "300m") (checked on the original machine)
LOGS = "experiment_reboot"
VOCAB = {"alpha": 52, "beta": 57}
# Score checkpoints from this number on (1 = all). Set TINYLM_FROM_CHECKPOINT=k to finish a run that
# stopped after checkpoint k-1: the earlier checkpoints are not loaded, rows keep their numbers, and the
# README names both run folders. (Beta stored stopped at 26 of 30 in the 22 Dec reboot.)
FROM_CHECKPOINT = int(os.environ.get("TINYLM_FROM_CHECKPOINT", "1"))


def run(language, source):
    if source == "logs":
        return read_logs(language)
    if source == "stored":
        if profile.smoke():
            raise profile.MissingAsset("smoke: the stored path needs Ibrahim's checkpoints")
        sets = {k: tinypy.read_trace_file(profile.path("ibrahim_datasets") / tl.stored_test_file(language, k, "300m"))
                for k in tl.TEST_SETS}
        load, paths = tl.load_checkpoint, tl.stored_checkpoints(
            profile.path("ibrahim_checkpoints") / CHECKPOINTS.format(language=language), "checkpoint_*.pth")
    else:
        folder = tl.trained(str(tl.rq1_script(language)), N_PROGRAMS, seed=1, spec=language,
                            snapshots=SNAPSHOTS, vocab_size=VOCAB[language], smoke=profile.smoke())
        n = 4 if profile.smoke() else 2 * tl.TEST_SIZE
        ood = ["UV"] if profile.smoke() else tl.OOD_SETS          # smoke: 2 sets x 2 snapshots
        sets = {"ID": tinypy.read_trace_file(folder / "test.txt")[:n],
                **tl.ood_test_sets(language, n, regenerated=False, keys=ood)}   # every snapshot: their files only
        load, paths = tl.load_snapshot, tl.snapshots(folder)
    for i, path in enumerate(paths, start=1):
        if i < FROM_CHECKPOINT:
            continue
        for row in tl.score_sets(load(path), sets, language, source=source, checkpoint=i,
                                 programs_M=i * N_PROGRAMS / SNAPSHOTS / 1e6):
            results.add("scores.csv", **row)       # one row per checkpoint and test set, as it goes


def read_logs(language):
    root = profile.path("ibrahim_logs") / LOGS
    if not root.exists():
        raise profile.MissingAsset(f"ibrahim_logs not available here ({root}); run on the original machine")
    # eval_jobs1_checkpoint_<fraction>.pth_<set>: checkpoint = round(fraction x 30), numbered 1..30
    # as the stored and retrain cells; test = paper key (tl.LOG_TESTS)
    rows = [tl.log_row(log, SNAPSHOTS, language=language, source="logs")
            for log in sorted((root / f"exp2_{language}").rglob("model-eval.log"))]
    for r in rows:
        r["programs_M"] = r["checkpoint"] * N_PROGRAMS / SNAPSHOTS / 1e6 if r["checkpoint"] else None
    results.save("scores.csv", pd.DataFrame(rows))


def summarize():
    d = results.read("scores.csv", which="smoke" if profile.smoke() else "latest")
    d = d[d.checkpoint.notna()] if "checkpoint" in d else d
    results.save("fig_300m_curves.csv", d)
    for (language, source), g in d.groupby(["language", "source"]):
        fig, ax = plt.subplots(figsize=(6, 4))
        for test, c in g.groupby("test"):
            ax.plot(c.programs_M, 100 * c.hard, marker="o", ms=3, label=test)
        ax.set_xlabel("training programs (M)")
        ax.set_ylabel("exact match (%)")
        ax.set_title(f"{language}, 300M programs ({source})")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results.folder() / f"fig_{language}_300_{source}.pdf")
    uv = d[(d.test == "UV") & d.hard.notna()].sort_values("hard").groupby(["language", "source"]).tail(1)
    last = d.sort_values("checkpoint").groupby(["language", "source", "test"]).tail(1)
    results.save("uv_peak.csv", uv[["language", "source", "checkpoint", "programs_M", "hard"]])
    results.save("last_checkpoint.csv", last)
    print(uv.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(language=LANGUAGES, source=SOURCES), summarize=summarize,
        resources=dict(gpus=4, hours=24))
