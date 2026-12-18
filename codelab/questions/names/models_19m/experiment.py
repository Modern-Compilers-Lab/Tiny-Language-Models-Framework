"""Build Zakaria's ~19M training sets and train every model his analyses use.

One cell per step of his hpc pipeline, with his commands unchanged: 1_data (CodeParrot-clean,
packed), 3_inputs (evaluation corpus, lexicon, ClozeTest cache), the treated training sets
(transform halfvar, 8_slots_data, 13_name_conditions), the corpora of his small presets
(CodeSearchNet, The Vault) and one training run per model of zakaria.MODELS (2_train /
5_train_variant). Steps whose output exists are skipped, as in his scripts. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zakaria  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

X = "experiments/robustness_to_variable_renaming"
NAME_MODES = ["plain", "random", "exchange", "familiar"]
DATA_JOBS = (["data-codeparrot", "inputs", "data-halfvar", "data-slots", "data-slotsall"]
             + [f"data-names-{m}" for m in NAME_MODES] + ["data-codesearchnet", "data-thevault"])
JOBS = DATA_JOBS + [f"train:{m}" for m in zakaria.MODELS]
ROWS = 400000                       # 13_name_conditions ROWS


def run(job):
    datasets, cpus = zakaria.work() / "datasets", "2" if profile.smoke() else "16"
    data = datasets / "codeparrot/data/codeparrot.jsonl"
    tok = ["--tokenizer", profile.path("zakaria_tokenizer")] if profile.smoke() else []
    if job == "data-codeparrot":
        if not Path(f"{data}.manifest.json").exists() and not (profile.smoke() and data.exists()):
            zakaria.cli("prepare", "--dataset", "codeparrot", "--run", datasets / "codeparrot", "--workers", cpus, name=job)
        _pack(data, datasets / "codeparrot/packed", tok, cpus, job)
    elif job == "inputs":
        corpus, lexicon = zakaria.corpus(), zakaria.lexicon()
        if profile.smoke():               # keep the fixture lexicon: rebuild a copy in the run folder
            lexicon = results.folder() / "lexicon"
        if not (corpus / "real6_corpus.json").exists():
            zakaria.cli("experiment", "prepare", "--out", corpus, "--n", "2000", name="corpus")
        if not (lexicon / "audit.json").exists():
            zakaria.cli("experiment", "lexicon", "--input", data, "--output", lexicon, "--packed",
                        datasets / "codeparrot/packed", "--audit-corpus", corpus, name="lexicon")
        if not (corpus / "cloze_all_items_n3000.json").exists() and not profile.smoke():
            zakaria.cli("experiment", "prepare", "--out", corpus, "--n", "2000", "--cloze", "3000",
                        "--lexicon", lexicon, name="cloze")
    elif job in ("data-halfvar", "data-slots", "data-slotsall"):
        mode = job.split("-")[1]
        out = datasets / f"codeparrot-{mode}/data/codeparrot.jsonl"
        if mode != "halfvar":
            tok = ["--tokenizer", _slots_tokenizer(datasets)]
        if not Path(f"{out}.manifest.json").exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            zakaria.cli("experiment", "transform", "--input", data, "--output", out, "--mode", mode,
                        "--seed", "2", "--workers", cpus, name="transform")
        _pack(out, out.parent.parent / "packed", tok, cpus, job)
    elif job.startswith("data-names-"):
        mode = job.removeprefix("data-names-")
        out = datasets / f"codeparrot-names-{mode}/data/codeparrot.jsonl"
        if not Path(f"{out}.manifest.json").exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            zakaria.script("augment.py", "--input", data, "--output", out, "--mode", mode,
                           "--rows", "200" if profile.smoke() else ROWS, "--seed", "2",
                           "--lexicon", zakaria.lexicon(), "--workers", cpus, name="augment")
        _pack(out, out.parent.parent / "packed", tok, cpus, job)
    elif job in ("data-codesearchnet", "data-thevault"):
        if profile.smoke():          # needs the network (Hugging Face): never in a smoke run
            print(f"{job}: download skipped in --smoke")
            return
        arch = "gpt_neox" if job.endswith("thevault") else "gpt_bigcode"
        zakaria.cli("prepare", "--dataset", job.removeprefix("data-"), "--arch", arch, "--run", datasets, name=job)
    else:
        _train(job.removeprefix("train:"), datasets, tok)
    results.add("jobs.csv", job=job, done=True)


def _pack(data, packed, tok, cpus, job):
    if not (packed / "manifest.json").exists():
        zakaria.cli("pack", "--data", data, "--run", packed, "--workers", cpus, *tok, name=f"pack-{job}")


def _slots_tokenizer(datasets):
    folder = datasets / "tokenizer-slots"
    if not (folder / "tokenizer.json").exists():           # his 8_slots_data first step
        base = profile.path("zakaria_tokenizer") if profile.smoke() else "bigcode/tiny_starcoder_py"
        code = (f"import sys; sys.path.insert(0, {str(zakaria.repo() / X)!r}); import slots; "
                f"slots.tokenizer_with_slots({str(base)!r}, {str(folder)!r})")
        tmp = results.folder() / "slots_tokenizer.py"
        tmp.write_text(code + "\n")
        zakaria.legacy.run(tmp, env=zakaria.environment(), name="tokenizer-slots")
    return folder


def _train(model, datasets, tok):
    spec = zakaria.MODELS[model]
    recipe = zakaria.repo() / "configs" / f"{spec['recipe']}.json"
    run_dir = zakaria.model_dir(model)
    if profile.smoke():               # tiny copy of the recipe, never over the fixture models
        recipe = zakaria.smoke_recipe(spec["recipe"], results.folder() / "recipe.json")
        run_dir = zakaria.work() / "models_smoke" / model
    if (run_dir / "results/training.json").exists():
        print(f"{model} already trained")
        return
    if spec.get("slots"):
        tok = ["--tokenizer", _slots_tokenizer(datasets)]
    if spec["data"] in ("codesearchnet", "thevault") and not profile.smoke():
        data = ["--dataset", spec["data"], "--data-run", datasets]
    else:
        folder = datasets / ("codeparrot" if spec["data"] in ("codesearchnet", "thevault") else spec["data"])
        data = ["--data", folder / "data/codeparrot.jsonl", "--packed", folder / "packed"]
    resume = ["--resume"] if (run_dir / "config.json").exists() else []
    zakaria.cli("train", "--config", recipe, *data, "--run", run_dir, "--seed", spec["seed"], *tok, *resume,
                name="train")


def summarize():
    print(zakaria.read_all(["jobs.csv"]).to_string())
    rows = [dict(model=m, **spec, trained=(zakaria.model_dir(m) / "results/training.json").exists())
            for m, spec in zakaria.MODELS.items()]
    results.save("models.csv", rows)


if __name__ == "__main__":
    cli(run, grid=dict(job=JOBS), summarize=summarize,
        resources=dict(gpus=1, hours=24, cpus=4, memory="24G"))
