"""Build Zakaria's ~19M training sets and train every model their analyses use.

One cell per step of their hpc pipeline, with their commands unchanged: 1_data (CodeParrot-clean,
packed), 3_inputs (evaluation corpus, lexicon, ClozeTest cache), the treated training sets
(transform halfvar, 8_slots_data, 13_name_conditions), the corpora of their small presets
(CodeSearchNet, The Vault) and one training run per model of runner.MODELS (2_train /
5_train_variant). Steps whose output exists are skipped, as in their scripts. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

X = "experiments/robustness_to_variable_renaming"
NAME_MODES = ["plain", "random", "exchange", "familiar"]
DATA_JOBS = (["data-codeparrot", "inputs", "data-halfvar", "data-slots", "data-slotsall"]
             + [f"data-names-{m}" for m in NAME_MODES] + ["data-codesearchnet", "data-thevault"])
JOBS = DATA_JOBS + [f"train:{m}" for m in runner.MODELS]
ROWS = 400000                       # 13_name_conditions ROWS


def run(job):
    datasets, cpus = runner.work() / "datasets", "2" if profile.smoke() else "16"
    data = datasets / "codeparrot/data/codeparrot.jsonl"
    tok = ["--tokenizer", profile.path("smoke_tokenizer")] if profile.smoke() else []
    if job == "data-codeparrot":
        if not Path(f"{data}.manifest.json").exists() and not (profile.smoke() and data.exists()):
            runner.cli("prepare", "--dataset", "codeparrot", "--run", datasets / "codeparrot", "--workers", cpus, name=job)
        _pack(data, datasets / "codeparrot/packed", tok, cpus, job)
    elif job == "inputs":
        corpus, lexicon = runner.corpus(), runner.lexicon()
        if profile.smoke():               # keep the fixture lexicon: rebuild a copy in the run folder
            lexicon = results.folder() / "lexicon"
        if not (corpus / "real6_corpus.json").exists():
            runner.cli("experiment", "prepare", "--out", corpus, "--n", "2000", name="corpus")
        if not (lexicon / "audit.json").exists():
            runner.cli("experiment", "lexicon", "--input", data, "--output", lexicon, "--packed",
                        datasets / "codeparrot/packed", "--audit-corpus", corpus, name="lexicon")
        if not (corpus / "cloze_all_items_n3000.json").exists() and not profile.smoke():
            runner.cli("experiment", "prepare", "--out", corpus, "--n", "2000", "--cloze", "3000",
                        "--lexicon", lexicon, name="cloze")
    elif job in ("data-halfvar", "data-slots", "data-slotsall"):
        mode = job.split("-")[1]
        out = datasets / f"codeparrot-{mode}/data/codeparrot.jsonl"
        if mode != "halfvar":
            tok = ["--tokenizer", _slots_tokenizer(datasets)]
        if not Path(f"{out}.manifest.json").exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            runner.cli("experiment", "transform", "--input", data, "--output", out, "--mode", mode,
                        "--seed", "2", "--workers", cpus, name="transform")
        _pack(out, out.parent.parent / "packed", tok, cpus, job)
    elif job.startswith("data-names-"):
        mode = job.removeprefix("data-names-")
        out = datasets / f"codeparrot-names-{mode}/data/codeparrot.jsonl"
        if not Path(f"{out}.manifest.json").exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            runner.script("augment.py", "--input", data, "--output", out, "--mode", mode,
                           "--rows", "200" if profile.smoke() else ROWS, "--seed", "2",
                           "--lexicon", runner.lexicon(), "--workers", cpus, name="augment")
        _pack(out, out.parent.parent / "packed", tok, cpus, job)
    elif job in ("data-codesearchnet", "data-thevault"):
        if profile.smoke():          # needs the network (Hugging Face): never in a smoke run
            print(f"{job}: download skipped in --smoke")
            return
        arch = "gpt_neox" if job.endswith("thevault") else "gpt_bigcode"
        runner.cli("prepare", "--dataset", job.removeprefix("data-"), "--arch", arch, "--run", datasets, name=job)
    else:
        _train(job.removeprefix("train:"), datasets, tok)
    results.add("jobs.csv", job=job, done=True)


def _pack(data, packed, tok, cpus, job):
    if not (packed / "manifest.json").exists():
        runner.cli("pack", "--data", data, "--run", packed, "--workers", cpus, *tok, name=f"pack-{job}")


def _slots_tokenizer(datasets):
    folder = datasets / "tokenizer-slots"
    if not (folder / "tokenizer.json").exists():           # their 8_slots_data first step
        base = profile.path("smoke_tokenizer") if profile.smoke() else "bigcode/tiny_starcoder_py"
        code = (f"import sys; sys.path.insert(0, {str(runner.repo() / X)!r}); import slots; "
                f"slots.tokenizer_with_slots({str(base)!r}, {str(folder)!r})")
        tmp = results.folder() / "slots_tokenizer.py"
        tmp.write_text(code + "\n")
        runner.legacy.run(tmp, env=runner.environment(), name="tokenizer-slots")
    return folder


def _train(model, datasets, tok):
    spec = runner.MODELS[model]
    recipe = runner.repo() / "configs" / f"{spec['recipe']}.json"
    run_dir = runner.model_dir(model)
    if profile.smoke():               # tiny copy of the recipe, never over the fixture models
        recipe = runner.smoke_recipe(spec["recipe"], results.folder() / "recipe.json")
        run_dir = runner.work() / "models_smoke" / model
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
    runner.cli("train", "--config", recipe, *data, "--run", run_dir, "--seed", spec["seed"], *tok, *resume,
                name="train")


def summarize():
    print(runner.read_all(["jobs.csv"]).to_string())
    rows = [dict(model=m, **spec, trained=(runner.model_dir(m) / "results/training.json").exists())
            for m, spec in runner.MODELS.items()]
    results.save("models.csv", rows)


if __name__ == "__main__":
    cli(run, grid=dict(job=JOBS), summarize=summarize,
        resources=dict(gpus=1, hours=24, cpus=4, memory="24G"))
