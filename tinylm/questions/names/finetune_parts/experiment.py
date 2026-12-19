"""Which weights have to change for a trained model to cope with renamed variables?

Zakaria's hpc/7_finetune_parts.sh, unchanged: continue the 19M baseline for 1500 steps on the
high-diversity (halfvar) data (configs/finetune-renamed.json, lr 1e-4) training only one part
(qk, everything but qk, all, ov, embeddings+norms, mlp), then run their pointer experiment on each
result (6_model_experiments task 0). See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

BASES = {runner.BASELINE: "finetune-renamed", "llama-codeparrot-lr3e-4-s2": "finetune-renamed-llama"}
PARTS = ["qk", "ov+mlp+embeddings+norms", "all", "ov", "embeddings+norms", "mlp"]


def label_of(base, part):
    label = "ft-renamed-not-qk" if part == "ov+mlp+embeddings+norms" else "ft-renamed-" + part.replace("+", "-")
    return label if base == runner.BASELINE else f"{label}-{base}"


def run(base, part):
    label = label_of(base, part)
    data = runner.work() / "datasets/codeparrot-halfvar"
    recipe = runner.repo() / "configs" / f"{BASES[base]}.json"
    out = runner.work() / ("models_smoke" if profile.smoke() else "models") / label
    tok = []
    if profile.smoke():
        recipe = runner.smoke_recipe(BASES[base], results.folder() / "recipe.json")
        tok = ["--tokenizer", profile.path("smoke_tokenizer")]
    if not (out / "results/training.json").exists():
        if not (data / "data/codeparrot.jsonl").exists():
            raise profile.MissingAsset(f"{data} is missing: build it first (names/models_19m, job data-halfvar)")
        only = [] if part == "all" else ["--train-only", part]
        runner.cli("train", "--config", recipe, "--data", data / "data/codeparrot.jsonl", "--packed", data / "packed",
                    "--run", out, "--seed", "2", "--pretrained", runner.model_source(base), *only, *tok, name="train")
    extra = ["--pointer-controls", "1"] if profile.smoke() else ["--batch", "48"]
    out = runner.experiment("pointer", out / "model", extra=extra, arm=label, seed=2)
    runner.save_flat("pointer.csv", out / "results/pointer.json", model=label, base=base, part=part,
                      arm=label, training_seed=2, experiment="pointer")


def summarize():
    runner.summarize_modules(["pointer"], index=("experiment", "model", "base", "part", "arm", "training_seed"))


if __name__ == "__main__":
    cli(run, grid=dict(base=list(BASES), part=PARTS), summarize=summarize,
        resources=dict(gpus=1, hours=3, cpus=4, memory="32G"))
