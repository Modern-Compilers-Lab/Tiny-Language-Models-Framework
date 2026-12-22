"""Does training on deeper nesting generalise to programs nested deeper still? (TinyLM Sec. q2b,
tab:depth_exp_soft_acc_alpha; App. ap:q2b_extended, tab:depth_expp)

TinyTracers trained on programs nested up to depth 5 (alpha_1) or 6 (alpha_2), and the beta
counterparts, are scored on test sets of exactly depth 6, 7, 8 and 9. See README.md.
"""
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from tinylm import cli, profile, results
from tinylm.data import tinypy
from tinylm.data.tinypy.grammar import LANGUAGES as SPECS

sys.path.insert(0, str(Path(__file__).parents[1]))
import tinylm_tracers as tl  # noqa: E402

MODELS = ["alpha_1", "alpha_2", "beta_1", "beta_2"]   # trained up to depth 5 / 6, 15 lines
SOURCES = ["logs", "stored", "retrain", "data", "retrain_s2", "retrain_s3",   # data: CPU step of the retrains
           "trajectory", "trajectory_s2", "trajectory_s3", "trajectory_his"]   # every snapshot / their checkpoints
DEPTHS = [6, 7, 8, 9]
N_PROGRAMS = {"alpha": 20_000_000, "beta": 20_000_000}   # rows ".20"; the commented text says beta .12 (12M)
N_TEST = 2048                                             # per depth; the first 1,024 are scored
MAX_LENGTH = 20_000   # beta deep sets: longer reference traces (2-10%, up to ~1M tokens) count as
                      # failures, the rest get their own budget (user decision, 22 Dec 2026; README)


def caps(language, sets):
    """Length cap per set: beta D*/ibD* sets only (alpha and every ID set stay as defined)."""
    return {name: MAX_LENGTH for name in sets if language == "beta" and name != "ID"}
CHECKPOINT = "experiment_reboot/exp3_{folder}/checkpoints1/best-model.pth"   # under ibrahim_checkpoints; folder alpha1 for model alpha_1 (checked on the original machine)
TEST_FILE = "experiment_reboot/{language}_D/D{depth}/test.txt"  # under ibrahim_datasets (checked on the original machine)
LOGS = "experiment_reboot"


def depth_set(language, depth, n):
    """Programs of exactly `depth` levels: the alpha_D / beta_D grammar (max depth 10, 15 lines)
    with Ibrahim's hand-edited filter `max_actual_nesting_depth == depth`, done natively."""
    spec = replace(SPECS[f"{language}_d"], keep_min_depth=depth)
    return tinypy.generate(spec, n=n, seed=depth, keep=lambda r: max_tabs(r.code) == depth)


def max_tabs(code):
    return max(len(line) - len(line.lstrip("\t")) for line in code.split("\n"))


def run(model, source):
    language = model.split("_")[0]
    if source == "logs":
        return read_logs(model)
    script, vocab = str(tl.rq1_script(model + ".X")), 57 if language == "beta" else 52
    if source == "data":                # CPU step: the retrain's packed programs (seed-independent)
        return None if profile.smoke() else tl.rq_data(script, N_PROGRAMS[language], spec=model,
                                                       vocab_size=vocab)
    n = 4 if profile.smoke() else N_TEST
    depths = [d for d in DEPTHS if d > int(model[-1]) + 4]          # alpha_2 skips D6 (paper)
    if source.startswith("trajectory"):
        return trajectory(model, source, language, script, vocab, depths, n)
    if source == "stored":
        if profile.smoke():
            raise profile.MissingAsset("smoke: the stored path needs Ibrahim's checkpoints")
        net = tl.load_checkpoint(profile.path("ibrahim_checkpoints") / CHECKPOINT.format(folder=model.replace("_", "")))
        sets = {f"D{d}": tinypy.read_trace_file(profile.path("ibrahim_datasets") /
                                                TEST_FILE.format(language=language, depth=d)) for d in depths}
    else:
        seed = int(source[-1]) if source.startswith("retrain_s") else 1
        folder = tl.trained(script, N_PROGRAMS[language], seed=seed,
                            spec=model, snapshots=10, vocab_size=vocab, smoke=profile.smoke())
        net = tl.load_snapshot(tl.snapshots(folder)[-1])
        sets = {"ID": tinypy.read_trace_file(folder / "test.txt"),
                **{f"D{d}": depth_set(language, d, n) for d in (depths[:1] if profile.smoke() else depths)}}
        if not profile.smoke() and profile.has("ibrahim_datasets"):   # their D6-D9 files (original machine only)
            sets.update({f"ibD{d}": tinypy.read_trace_file(profile.path("ibrahim_datasets") /
                                                         TEST_FILE.format(language=language, depth=d))
                         for d in depths})
    results.save("scores.csv", pd.DataFrame(tl.score_sets(net, sets, language, model=model, source=source,
                                                          max_length=caps(language, sets))))


def trajectory(model, source, language, script, vocab, depths, n):
    """Every snapshot of an existing retrain (trajectory, _s2, _s3) or every checkpoint_*.pth of their
    run (trajectory_his) on their D files (ibD*) and the native sets (D*): OOD-depth accuracy swings
    by tens of points between checkpoints in both runs (16 Dec), so one checkpoint is one draw.
    Reads only: a retrain that is not in the store is reported and skipped, never trained."""
    if source == "trajectory_his":
        if profile.smoke():
            raise profile.MissingAsset("smoke: their checkpoints are on the original machine only")
        folder = profile.path("ibrahim_checkpoints") / Path(CHECKPOINT.format(folder=model.replace("_", ""))).parent
        nets = [(p.stem, lambda p=p: tl.load_checkpoint(p)) for p in tl.stored_checkpoints(folder, "checkpoint_*.pth")]
    else:
        seed = int(source[-1]) if source.startswith("trajectory_s") else 1
        folder = tl.finished(tl.trained, script, N_PROGRAMS[language], seed=seed, spec=model, snapshots=10,
                             vocab_size=vocab, smoke=profile.smoke())
        if folder is None:
            print(f"no finished retrain of {model} seed {seed} in the store; run --source "
                  f"{'retrain' if seed == 1 else f'retrain_s{seed}'} first")
            return
        nets = [(p.name, lambda p=p: tl.load_snapshot(p)) for p in tl.snapshots(folder)]
    sets = {f"D{d}": depth_set(language, d, n) for d in (depths[:1] if profile.smoke() else depths)}
    if not profile.smoke() and profile.has("ibrahim_datasets"):      # their D files are on the original machine only
        sets.update({f"ibD{d}": tinypy.read_trace_file(profile.path("ibrahim_datasets") /
                                                     TEST_FILE.format(language=language, depth=d)) for d in depths})
    rows = []
    for name, load in nets:
        print(f"[nesting_depth] {source}: {name}", flush=True)
        rows += [dict(r, checkpoint=name) for r in tl.score_sets(load(), sets, language, max_length=caps(language, sets), model=model, source=source)]
        results.save("trajectory.csv", pd.DataFrame(rows))          # rewritten after each checkpoint


def read_logs(model):
    root = profile.path("ibrahim_logs") / LOGS
    if not root.exists():
        raise profile.MissingAsset(f"ibrahim_logs not available here ({root}); run on the original machine")
    rows = []
    for log in sorted(root.rglob("model-eval.log")):
        if f"exp3_{model.split('_')[0]}" in str(log) and model.replace("_", "") in str(log).replace("_", ""):
            rows.append(tl.log_row(log, model=model, source="logs"))     # test = ID, D6..D9
    results.save("scores.csv", pd.DataFrame(rows))


def summarize():
    d = results.read("scores.csv", which="smoke" if profile.smoke() else "latest")
    for metric in ("soft", "hard"):
        t = d.pivot_table(index=["model", "source"], columns="test", values=metric, aggfunc="first")
        results.save(f"depth_{metric}.csv", (100 * t).round(2).reset_index())
        print(metric, "\n", (100 * t).round(2).to_string())
    try:
        summarize_trajectories(results.read("trajectory.csv", which="smoke" if profile.smoke() else "latest"))
    except FileNotFoundError:
        print("no trajectory.csv yet (--source trajectory*)")


def summarize_trajectories(t):
    """trajectory_range.csv (%): per model, source, test and metric, the min and max over the
    checkpoints, the last one, and the mean of the last 3 (a candidate camera-ready number)."""
    if t is None or len(t) == 0:
        return
    rows = []
    for (model, source, test), g in t.groupby(["model", "source", "test"]):
        g = g.sort_values("checkpoint")                 # snap010..snap100, checkpoint_0.10..1.00
        for metric in ("hard", "soft"):
            v = 100 * g[metric]
            rows.append(dict(model=model, source=source, test=test, metric=metric, n_checkpoints=len(v),
                             min=v.min(), max=v.max(), last=v.iloc[-1], mean_last3=v.tail(3).mean()))
    table = pd.DataFrame(rows).round(2)
    results.save("trajectory_range.csv", table)
    print(table.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, source=SOURCES), summarize=summarize, resources=dict(gpus=4, hours=3))
