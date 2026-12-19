"""Is the renaming loss caused by unseen names, or by names that do not fit their variable?

Four 19M models trained on the same CodeParrot documents with half of the locals renamed, only
the new names differing (their 13_name_conditions + 5_train_variant ARM=names-<mode>): plain (as
written), random (unseen letters), exchange (the function's names exchanged among its
variables), familiar (frequent training names). Each is read with their 6_model_experiments
entries, next to the baseline. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli  # noqa: E402

B = runner.BASELINE
MODELS = [B] + [f"{B}-names-{m}-s2" for m in ("plain", "random", "exchange", "familiar")]
# 6_model_experiments ENTRIES: mechanistic modules, then paper-suite entries
MODULES = {"pointer": "pointer", "probe": "pointerprobe", "conflict": "conflict",
           "continuation": "continuation", "alias": "alias", "routes": "routes"}
SUITE = {"fig7a": "metrics.json", "mean": "metrics.json", "force": "metrics.json",
         "firsterror": "metrics.json", "idrep": "tasks_idrep.json"}
SMOKE_EXTRA = {"pointer": ["--pointer-controls", "1"],
               "pointerprobe": ["--probe-epochs", "2", "--probe-layers", "0,1", "--probe-rank", "8"]}


def run(model, experiment):
    if experiment in MODULES:
        runner.run_module(model, MODULES[experiment], smoke_extra=SMOKE_EXTRA.get(MODULES[experiment], ()))
    else:
        out = runner.experiment("suite", model, entries=experiment)
        runner.save_flat(f"{experiment}.csv", out / experiment / "results" / SUITE[experiment], model=model,
                          arm=runner.arm_of(model), training_seed=2, experiment=experiment)


def summarize():
    runner.summarize_modules([*MODULES.values(), *SUITE])


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, experiment=[*MODULES, *SUITE]), summarize=summarize,
        renamed={"entry": "experiment"},
        resources=dict(gpus=1, hours=3, cpus=4, memory="24G"))
