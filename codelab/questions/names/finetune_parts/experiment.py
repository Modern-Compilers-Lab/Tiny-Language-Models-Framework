"""Which weights have to change for a trained model to cope with renamed variables?

Zakaria's hpc/7_finetune_parts.sh, unchanged: continue the 19M baseline for 1500 steps on the
high-diversity (halfvar) data (configs/finetune-renamed.json, lr 1e-4) training only one part
(qk, everything but qk, all, ov, embeddings+norms, mlp), then run his pointer experiment on each
result (6_model_experiments task 0). See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zakaria  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

BASES = {zakaria.BASELINE: "finetune-renamed", "llama-codeparrot-lr3e-4-s2": "finetune-renamed-llama"}
PARTS = ["qk", "ov+mlp+embeddings+norms", "all", "ov", "embeddings+norms", "mlp"]


def label_of(base, part):
    label = "ft-renamed-not-qk" if part == "ov+mlp+embeddings+norms" else "ft-renamed-" + part.replace("+", "-")
    return label if base == zakaria.BASELINE else f"{label}-{base}"


def run(base, part):
    label = label_of(base, part)
    data = zakaria.work() / "datasets/codeparrot-halfvar"
    recipe = zakaria.repo() / "configs" / f"{BASES[base]}.json"
    out = zakaria.work() / ("models_smoke" if profile.smoke() else "models") / label
    tok = []
    if profile.smoke():
        recipe = zakaria.smoke_recipe(BASES[base], results.folder() / "recipe.json")
        tok = ["--tokenizer", profile.path("zakaria_tokenizer")]
    if not (out / "results/training.json").exists():
        only = [] if part == "all" else ["--train-only", part]
        zakaria.cli("train", "--config", recipe, "--data", data / "data/codeparrot.jsonl", "--packed", data / "packed",
                    "--run", out, "--seed", "2", "--pretrained", zakaria.model_source(base), *only, *tok, name="train")
    extra = ["--pointer-controls", "1"] if profile.smoke() else ["--batch", "48"]
    analysis = zakaria.experiment("pointer", out / "model", extra=extra, arm=label, seed=2)
    zakaria.save_flat("pointer.csv", analysis / "results/pointer.json", model=label, base=base, part=part,
                      arm=label, training_seed=2, analysis="pointer")


def summarize():
    zakaria.summarize_analyses(["pointer"], index=("analysis", "model", "base", "part", "arm", "training_seed"))


if __name__ == "__main__":
    cli(run, grid=dict(base=list(BASES), part=PARTS), summarize=summarize,
        resources=dict(gpus=1, hours=3, cpus=4, memory="32G"))
