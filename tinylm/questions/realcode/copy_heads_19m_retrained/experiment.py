"""copy_heads_19m (R1): the same copy-head harness on the models retrained by realcode/train_19m.

Same cells, engine and summaries as realcode/copy_heads_19m; only the checkpoints differ.
Results land in this question's own folder, so they never mix with the stored-model (R0) runs.
"""
import importlib.util
from pathlib import Path

from tinylm import cli

_file = Path(__file__).resolve().parents[1] / "copy_heads_19m" / "experiment.py"
_spec = importlib.util.spec_from_file_location("copy_heads_19m", _file)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
base.CHECKPOINTS = "retrained"
base.ENGINE = Path(__file__).resolve().parent / "retrained_engine.py"     # see its first lines


def run(seed):
    base.run(seed)


def summarize():
    base.summarize()


if __name__ == "__main__":
    cli(run, grid=dict(seed=base.SEEDS), summarize=summarize,
        resources=dict(gpus=1, hours=4, cpus=4, memory="48G"))
