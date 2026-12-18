"""Does the renaming paper's mechanistic and task story hold on Zakaria's own 19M models?

His paper suite (hpc/4_experiments.sbatch, `run.py experiment suite --entries ...`): fig7a copy
score, zero and mean ablation, forced attention (table 6), paired first error, identifier
reproduction, misuse localization + cloze (bench), non-identifier next-token (comp), misuse
detection (vm); plus the four mechanistic protocols in one run per model, which his report.py
reduces to mean and sample SD over training seeds by arm. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import zakaria  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

B = zakaria.BASELINE
MODELS = [B, f"{B}-s3", f"{B}-halfvar-s2", f"{B}-halfvar-s3"]     # two arms x two training seeds
ENTRIES = ["fig7a", "zero", "mean", "force", "firsterror", "idrep", "bench", "comp", "vm", "mechanistic"]
RESULT = {"idrep": "tasks_idrep.json", "bench": "tasks_bench.json", "comp": "pilot_comp.json",
          "vm": "pilot_vm.json"}                                    # others: metrics.json


def run(model, entry):
    if entry == "mechanistic":           # copyscore, meanablate, force, firsterror in one run (report.py input)
        out = zakaria.experiment("copyscore,meanablate,force,firsterror", model, tag="mechanistic")
        results.add("mechanistic_runs.csv", model=model, arm=zakaria.arm_of(model), folder=str(out))
        for f in sorted((out / "results").glob("*.json")):
            zakaria.save_flat(f"mechanistic_{f.stem}.csv", f, model=model, arm=zakaria.arm_of(model),
                              training_seed=zakaria.MODELS[model]["seed"], analysis=f.stem)
        return
    if entry == "comp" and profile.smoke():   # his script divides by the correct items; random models have none
        raise profile.MissingAsset("the random smoke models have no correct completion to score")
    out = zakaria.experiment("suite", model, entries=entry)
    zakaria.save_flat(f"{entry}.csv", out / entry / "results" / RESULT.get(entry, "metrics.json"), model=model,
                      arm=zakaria.arm_of(model), training_seed=zakaria.MODELS[model]["seed"], analysis=entry)


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    table = zakaria.summarize_analyses([e for e in ENTRIES if e != "mechanistic"])
    runs = results.read("mechanistic_runs.csv", which=which)
    report = results.folder() / "report"                       # his report.py: summary.csv, curves.csv
    zakaria.script("report.py", "--runs", *runs.folder, "--out", report, name="report")
    summary = pd.read_csv(report / "summary.csv")
    results.save("report_summary.csv", summary)
    results.save("report_curves.csv", pd.read_csv(report / "curves.csv"))
    results.save("for_zakaria.csv", pd.concat([summary.assign(source="report.py summary.csv"),
                                               table.assign(source="suite result JSON")], ignore_index=True))
    print(summary.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, entry=ENTRIES), summarize=summarize,
        resources=dict(gpus=1, hours=4, cpus=4, memory="32G"))
