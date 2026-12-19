"""Does the renaming paper's mechanistic and task story hold on Zakaria's own 19M models?

Their paper suite (hpc/4_experiments.sbatch, `run.py experiment suite --entries ...`): fig7a copy
score, zero and mean ablation, forced attention (table 6), paired first error, identifier
reproduction, misuse localization + cloze (bench), non-identifier next-token (comp), misuse
detection (vm); plus the four mechanistic protocols in one run per model, which their report.py
reduces to mean and sample SD over training seeds by arm. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import runner  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

B = runner.BASELINE
MODELS = [B, f"{B}-s3", f"{B}-halfvar-s2", f"{B}-halfvar-s3"]     # two arms x two training seeds
EXPERIMENTS = ["fig7a", "zero", "mean", "force", "firsterror", "idrep", "bench", "comp", "vm", "mechanistic"]
RESULT = {"idrep": "tasks_idrep.json", "bench": "tasks_bench.json", "comp": "pilot_comp.json",
          "vm": "pilot_vm.json"}                                    # others: metrics.json


def run(model, experiment):
    if experiment == "mechanistic":           # copyscore, meanablate, force, firsterror in one run (report.py input)
        out = runner.experiment("copyscore,meanablate,force,firsterror", model, tag="mechanistic")
        results.add("mechanistic_runs.csv", model=model, arm=runner.arm_of(model), folder=str(out))
        for f in sorted((out / "results").glob("*.json")):
            runner.save_flat(f"mechanistic_{f.stem}.csv", f, model=model, arm=runner.arm_of(model),
                              training_seed=runner.MODELS[model]["seed"], experiment=f.stem)
        return
    if experiment == "comp" and profile.smoke():   # their script divides by the correct items; random models have none
        raise profile.MissingAsset("the random smoke models have no correct completion to score")
    out = runner.experiment("suite", model, entries=experiment)
    runner.save_flat(f"{experiment}.csv", out / experiment / "results" / RESULT.get(experiment, "metrics.json"), model=model,
                      arm=runner.arm_of(model), training_seed=runner.MODELS[model]["seed"], experiment=experiment)


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    table = runner.summarize_modules([e for e in EXPERIMENTS if e != "mechanistic"])
    runs = results.read("mechanistic_runs.csv", which=which)
    report = results.folder() / "report"                       # their report.py: summary.csv, curves.csv
    runner.script("report.py", "--runs", *runs.folder, "--out", report, name="report")
    summary = pd.read_csv(report / "summary.csv")
    results.save("report_summary.csv", summary)
    results.save("report_curves.csv", pd.read_csv(report / "curves.csv"))
    results.save("all_numbers.csv", pd.concat([summary.assign(source="report.py summary.csv"),
                                               table.assign(source="suite result JSON")], ignore_index=True))
    print(summary.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, experiment=EXPERIMENTS), summarize=summarize, renamed={"entry": "experiment"},
        resources=dict(gpus=1, hours=4, cpus=4, memory="32G"))
