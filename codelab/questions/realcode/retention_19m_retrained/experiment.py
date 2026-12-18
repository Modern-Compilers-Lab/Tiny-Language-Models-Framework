"""retention_19m (R1): the same evaluation on the models retrained by realcode/train_19m.

Same cells, evaluator and summaries as realcode/retention_19m; only the checkpoints differ.
Results land in this question's own folder, so they never mix with the stored-model (R0) runs.
"""
import importlib.util
from pathlib import Path

from codelab import cli

_file = Path(__file__).resolve().parents[1] / "retention_19m" / "experiment.py"
_spec = importlib.util.spec_from_file_location("retention_19m", _file)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
base.CHECKPOINTS = "retrained"


def run(arm, seed, group):
    base.run(arm, seed, group)


def summarize():
    base.summarize()


if __name__ == "__main__":
    cli(run, grid=dict(arm=base.ARMS, seed=base.SEEDS, group=base.GROUPS), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=4, memory="32G"))
