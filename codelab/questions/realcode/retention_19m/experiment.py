"""Does half-variable renaming make a 19.1M StarCoder trained on real Python more robust to renaming?

Re-scores the stored 19M checkpoints (plain, halfvar, highdiv x seeds 1337-1339) with the
original three-task evaluator of the paper (paper_evaluate.py -> renaming/experiments/tasks.py
-> lib/decmech.py), one process per (model, task group). See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import legacy19m  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

ARMS = ["plain", "halfvar", "highdiv"]      # highdiv = every local renamed (App. "renameall")
SEEDS = [1337, 1338, 1339]
GROUPS = ["idrep", "bench"]                 # identifier reproduction | misuse localization + cloze
CHECKPOINTS = "stored"                      # "stored" (R0) or "retrained" (realcode/train_19m, R1)
NS = [0, 1, 2, 4, 8]


def run(arm, seed, group):
    model = legacy19m.checkpoint(arm, seed, CHECKPOINTS)
    args = ["--model", model, "--group", group, "--run", "out", "--corpus", legacy19m.eval_corpus(),
            "--device", legacy19m.device(), "--threads", "4",
            "--batch", "16", "--vmloc-batch", "128", "--cloze-batch", "16"]
    if profile.smoke():                     # 8 functions, 4 misuse items, 10 fixture cloze items
        args += ["--n", "40", "--limit", "8", "--n-items", "4", "--n-sample", "10"]
    out = legacy19m.run_original("paper_evaluate.py", args, name=f"{group}")
    scores = legacy19m.read_json(out / "out/results" / f"tasks_{group}.json")
    for task, block in scores.items():
        if not isinstance(block, dict) or "N0_accuracy" not in block:
            continue
        results.add("accuracy.csv", arm=arm, seed=seed, task=task, N=0, accuracy=block["N0_accuracy"],
                    correct=block["N0_correct"], n=block["N0_n"], retained=None, baseline=None, retention=1.0)
        for N in NS[1:]:
            r = block["retention"][str(N)] or {}
            results.add("accuracy.csv", arm=arm, seed=seed, task=task, N=N,
                        accuracy=block["accuracy"][str(N)], correct=None, n=None,
                        retained=r.get("k"), baseline=r.get("n"), retention=r.get("rate"))


def summarize():
    table = results.read("accuracy.csv", which="smoke" if profile.smoke() else "latest")
    summary = (table.groupby(["task", "arm", "N"])[["accuracy", "retention"]]
               .agg(["mean", "std", "count"]).reset_index())
    summary.columns = ["_".join(c).strip("_").replace("_std", "_sd") for c in summary.columns]
    results.save("summary.csv", summary)                       # shape of starcoder_summary.csv
    paired = pd.concat([legacy19m.paired(table, "halfvar", "plain"),
                        legacy19m.paired(table, "highdiv", "halfvar")], ignore_index=True)
    results.save("paired.csv", paired)                         # seed-paired differences, t(2) intervals
    if not profile.smoke():
        results.save("check_against_paper.csv", legacy19m.compare_with_paper(summary))
    legacy19m.plot_curves(summary, "retention_mean", "retention_three_tasks-small-scale.pdf", arms=["plain", "halfvar"])
    legacy19m.plot_curves(summary, "accuracy_mean", "accuracy_three_tasks-small-scale.pdf", arms=["plain", "halfvar"])
    legacy19m.plot_curves(summary, "retention_mean", "retention_half_vs_full.pdf", arms=["halfvar", "highdiv"])
    print(summary.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS, group=GROUPS), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=4, memory="32G"))
