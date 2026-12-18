"""When a renamed name is reproduced wrongly, do the copy heads point at the wrong variable?

Zakaria's pointer-family protocols (his hpc/6_model_experiments.sbatch tasks 0 and 6-10):
pointer, pointer-probe, conflict (four namings, name-structure conflict), continuation (heads at
the second token of a name), alias (wrapper renaming), routes (route / structure / name terms of
the choice of a variable). Run unchanged on the 19M models of names/models_19m. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zakaria  # noqa: E402
from codelab import cli  # noqa: E402

B = zakaria.BASELINE
MODELS = [B, f"{B}-s3", f"{B}-halfvar-s2", f"{B}-halfvar-s3",
          "llama-codeparrot-lr3e-4-s2", "llama-codeparrot-lr3e-4-halfvar-s2",
          "starcoder-mha-codeparrot-lr3e-4-s2", "starcoder-w320-codeparrot-lr3e-4-s2"]
ANALYSES = ["pointer", "pointerprobe", "conflict", "continuation", "alias", "routes"]   # his module names
SMOKE_EXTRA = {"pointer": ["--pointer-controls", "1"],
               "pointerprobe": ["--probe-epochs", "2", "--probe-layers", "0,1", "--probe-rank", "8"]}


def run(model, analysis):
    zakaria.analysis_cell(model, analysis, smoke_extra=SMOKE_EXTRA.get(analysis, ()))


def summarize():
    zakaria.summarize_analyses(ANALYSES)


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, analysis=ANALYSES), summarize=summarize,
        resources=dict(gpus=1, hours=3, cpus=4, memory="24G"))
