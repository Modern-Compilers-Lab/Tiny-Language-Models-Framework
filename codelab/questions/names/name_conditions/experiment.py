"""Is the renaming loss caused by unseen names, or by names that do not fit their variable?

Four 19M models trained on the same CodeParrot documents with half of the locals renamed, only
the new names differing (his 13_name_conditions + 5_train_variant ARM=names-<mode>): plain (as
written), random (unseen letters), exchange (the function's names exchanged among its
variables), familiar (frequent training names). Each is read with his 6_model_experiments
entries, next to the baseline. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zakaria  # noqa: E402
from codelab import cli  # noqa: E402

B = zakaria.BASELINE
MODELS = [B] + [f"{B}-names-{m}-s2" for m in ("plain", "random", "exchange", "familiar")]
# 6_model_experiments ENTRIES: mechanistic modules, then paper-suite entries
MODULES = {"pointer": "pointer", "probe": "pointerprobe", "conflict": "conflict",
           "continuation": "continuation", "alias": "alias", "routes": "routes"}
SUITE = {"fig7a": "metrics.json", "mean": "metrics.json", "force": "metrics.json",
         "firsterror": "metrics.json", "idrep": "tasks_idrep.json"}
SMOKE_EXTRA = {"pointer": ["--pointer-controls", "1"],
               "pointerprobe": ["--probe-epochs", "2", "--probe-layers", "0,1", "--probe-rank", "8"]}


def run(model, entry):
    if entry in MODULES:
        zakaria.analysis_cell(model, MODULES[entry], smoke_extra=SMOKE_EXTRA.get(MODULES[entry], ()))
    else:
        out = zakaria.experiment("suite", model, entries=entry)
        zakaria.save_flat(f"{entry}.csv", out / entry / "results" / SUITE[entry], model=model,
                          arm=zakaria.arm_of(model), training_seed=2, analysis=entry)


def summarize():
    zakaria.summarize_analyses([*MODULES.values(), *SUITE])


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, entry=[*MODULES, *SUITE]), summarize=summarize,
        resources=dict(gpus=1, hours=3, cpus=4, memory="24G"))
