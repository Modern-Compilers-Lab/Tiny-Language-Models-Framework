"""Shared by the names/ questions: run Zakaria's `other_models` code unchanged and read its results.

Zakaria's code is in originals/other_models (or in the folder named by the profile path
"other_models_code"). It is never edited and never re-implemented here: every step calls their
command line (`run.py ...`, or one of their experiment scripts) through `tinylm.legacy.run`, which
records the script, its arguments and its SHA-256 in the run's config.json. Native TinyLM ports
of these protocols are pending; each question's README says so.

Their outputs go to a working folder laid out like their om_runs folder (hpc/common.sh), profile path
"other_models_work":

    datasets/codeparrot/{data/codeparrot.jsonl, packed/}       training corpora, one per condition
    datasets/codeparrot-<arm>/...                               halfvar, slots, names-<mode>, ...
    datasets/multilang/{train,test,<arm>.jsonl}                 functions of four languages
    models/<model name>/model                                   trained models (MODELS below)
    experiments/starcoder-codeparrot-lr3e-4/{corpus,lexicon}    inputs shared by every analysis

    from runner import MODELS, experiment, flat
    out = experiment("pointer", "starcoder-codeparrot-lr3e-4")      # their 6_model_experiments task 0
    rows = flat(out / "results/pointer.json")                         # one row per number
"""
import json
import math
from pathlib import Path

from tinylm import legacy, profile, runs

BASELINE = "starcoder-codeparrot-lr3e-4"     # their baseline; its corpus and lexicon serve every analysis

# Every model Zakaria's hpc scripts train, named as their scripts name them
# (2_train: <NAME>; 5_train_variant: <VARIANT><-ARM>-s<SEED>). A name is the name of a trained model, not a
# setting: architecture, training corpus, learning rate, changes to the variable names, training seed.
# `data` is the training set
# (folder under datasets/), `arch` the family (only used to pick a smoke fixture).
MODELS = {
    # The lr 3e-4 StarCoder baseline (2_train.sbatch with this recipe; seed 2 is the recipe's).
    BASELINE: dict(recipe=BASELINE, data="codeparrot", seed=2, arch="gpt_bigcode"),
    f"{BASELINE}-s3": dict(recipe=BASELINE, data="codeparrot", seed=3, arch="gpt_bigcode"),
    # High name diversity (the paper's halfvar treatment), 5_train_variant ARM=halfvar.
    f"{BASELINE}-halfvar-s2": dict(recipe=BASELINE, data="codeparrot-halfvar", seed=2, arch="gpt_bigcode"),
    f"{BASELINE}-halfvar-s3": dict(recipe=BASELINE, data="codeparrot-halfvar", seed=3, arch="gpt_bigcode"),
    # Other architectures and widths, same recipe (5_train_variant VARIANT=...).
    "llama-codeparrot-lr3e-4-s2": dict(recipe="llama-codeparrot-lr3e-4", data="codeparrot", seed=2, arch="llama"),
    "llama-codeparrot-lr3e-4-halfvar-s2": dict(recipe="llama-codeparrot-lr3e-4", data="codeparrot-halfvar", seed=2, arch="llama"),
    "starcoder-mha-codeparrot-lr3e-4-s2": dict(recipe="starcoder-mha-codeparrot-lr3e-4", data="codeparrot", seed=2, arch="gpt_bigcode"),
    "starcoder-w320-codeparrot-lr3e-4-s2": dict(recipe="starcoder-w320-codeparrot-lr3e-4", data="codeparrot", seed=2, arch="gpt_bigcode"),
    # The name conditions (13_name_conditions + 5_train_variant ARM=names-<mode>).
    **{f"{BASELINE}-names-{m}-s2": dict(recipe=BASELINE, data=f"codeparrot-names-{m}", seed=2, arch="gpt_bigcode")
       for m in ("plain", "random", "exchange", "familiar")},
    # Reference tokens trained from scratch (8_slots_data + 5_train_variant ARM=slots|slotsall).
    f"{BASELINE}-slots-s2": dict(recipe=BASELINE, data="codeparrot-slots", seed=2, arch="gpt_bigcode", slots=True),
    f"{BASELINE}-slotsall-s2": dict(recipe=BASELINE, data="codeparrot-slotsall", seed=2, arch="gpt_bigcode", slots=True),
    # The framework's three default small models, on their default corpora (docs/models-training.md),
    # used for the standard benchmarks.
    "starcoder-small-s2": dict(recipe="starcoder-small", data="codesearchnet", seed=2, arch="gpt_bigcode"),
    "llama-small-s2": dict(recipe="llama-small", data="codesearchnet", seed=2, arch="llama"),
    "gpt_neox-small-s2": dict(recipe="gpt_neox-small", data="thevault", seed=2, arch="gpt_neox"),
}

# Toy-sized options for --smoke runs of their analyses (the values of their toy.py).
SMOKE_OPTIONS = ["--n", "40", "--limit", "8", "--kmax", "2", "--ks", "1,2", "--receivers", "2",
                 "--item-filter", "wrong", "--max-items", "6", "--weight-tokens", "40",
                 "--weight-queries", "3", "--qk-heads", "2", "--qk-items", "6", "--steer-alphas", "1",
                 "--n-random", "2", "--n-random-k3", "2", "--batch", "8", "--threads", "4"]


# ---------------------------------------------------------------------- locations
def repo():
    """Their code: the copy in this repository, unless the profile names another one."""
    if profile.has("other_models_code"):
        return profile.path("other_models_code")
    return Path(__file__).resolve().parents[2] / "originals/other_models"


def work():
    """Their working folder. Smoke runs only ever use the small copy that smoke_fixtures.py builds."""
    folder = profile.path("other_models_work")
    if profile.smoke() and not (folder / "SMOKE_FIXTURE").exists():
        raise profile.MissingAsset(f"smoke runs need the fixtures, and {folder} holds real data. Run "
                                   "questions/names/smoke_fixtures.py OUT and set TINYLM_PROFILE=OUT/profile.json.")
    return folder


def model_dir(name):
    """The trained model folder (their run folder, with model/ inside)."""
    return work() / "models" / name


def corpus():
    return work() / "experiments" / BASELINE / "corpus"


def lexicon():
    return work() / "experiments" / BASELINE / "lexicon"


def arm_of(name):
    """The training condition label they record with --arm (plain, halfvar, names-random, ...)."""
    data = MODELS[name]["data"] if name in MODELS else "codeparrot"
    return "plain" if data in ("codeparrot", "codesearchnet", "thevault") else data.replace("codeparrot-", "")


def device():
    return "cpu" if profile.smoke() else "cuda"


def environment():
    """Environment of their child processes: hash seed 0, offline hub, their paths file pointing to work()."""
    paths = runs.require_current().path("other_models_paths.json")
    paths.write_text(json.dumps({k: str(work() / k) for k in ("datasets", "models", "benchmarks", "experiments")}))
    env = dict(PYTHONHASHSEED="0", OTHER_MODELS_PATHS=str(paths), TOKENIZERS_PARALLELISM="false",
               HF_HOME=str(work() / "datasets/hf-cache"))
    if profile.smoke():
        env["HF_HUB_OFFLINE"] = "1"
    return env


# ---------------------------------------------------------------------- calling their code
def cli(*args, name=None):
    """`python originals/other_models/run.py ARGS` (their command line), unchanged."""
    return legacy.run(repo() / "run.py", args=[str(a) for a in args], env=environment(), name=name)


def script(file, *args, name=None):
    """One of their experiment scripts directly, as their hpc/*.sbatch files call it."""
    path = repo() / "experiments/robustness_to_variable_renaming" / file
    return legacy.run(path, args=[str(a) for a in args], env=environment(), name=name)


def experiment(module, model, extra=(), entries=None, arm=None, seed=None, tag=None):
    """One analysis of one model, as hpc/6_model_experiments.sbatch runs it.

    module   a module of their run.py (pointer, conflict, qkov, ...) or "suite" (with entries)
    Returns the output folder (their --run), which holds results/<module>.json.
    """
    spec = MODELS.get(model, {})
    common = ["--config", repo() / "experiments/robustness_to_variable_renaming/paper.json",
              "--model", model_source(model), "--corpus", corpus(), "--lexicon", lexicon(),
              "--device", device(), "--arm", arm or arm_of(model),
              "--training-seed", seed if seed is not None else spec.get("seed", 2)]
    common += SMOKE_OPTIONS if profile.smoke() else []
    common += list(extra)
    label = tag or (module if module != "suite" else "suite-" + entries.replace(",", "-"))
    if module == "suite":
        out = cli("experiment", "suite", *common, "--entries", entries, "--run", "out", name=label)
    else:
        out = cli("experiment", "mechanistic", *common, "--experiments", module, "--run", "out", name=label)
    return out.folder / "out"


def model_source(model):
    """--model for their scripts: a trained model folder, or a path given directly."""
    path = Path(model)
    if path.is_absolute():
        return path
    folder = model_dir(model)
    if not (folder / "model").exists():
        raise profile.MissingAsset(f"{folder}/model is missing: train it first (names/models_19m, job train:{model})")
    return folder / "model"


# ---------------------------------------------------------------------- reading their results
def flat(path, skip=("decisions", "items", "per_item", "events")):
    """Every scalar of a result JSON as rows {metric: "a.b.c", value: x}; long lists are skipped."""
    doc = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
    rows = []

    def walk(value, key):
        if isinstance(value, dict):
            for k, v in value.items():
                if k not in skip:
                    walk(v, f"{key}.{k}" if key else str(k))
        elif isinstance(value, list):
            if len(value) <= 32 and all(not isinstance(v, (dict, list)) for v in value):
                for i, v in enumerate(value):
                    walk(v, f"{key}[{i}]")
            elif len(value) <= 32:
                for i, v in enumerate(value):
                    walk(v, f"{key}[{i}]")
        elif isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            rows.append(dict(metric=key, value=value))

    walk(doc, "")
    return rows


def save_flat(filename, path, **labels):
    """Write the scalars of one result JSON to `filename` with the given label columns."""
    from tinylm import results
    rows = [dict(labels, **r) for r in flat(path)]
    results.save(filename, rows)
    return rows


def save_all_numbers(table, index=("model", "arm", "training_seed"), filename="all_numbers.csv"):
    """Every number of every cell: one row per model and metric, with the metric names of the result JSON files."""
    from tinylm import results
    keep = [c for c in (*index, "metric", "value") if c in table.columns]
    results.save(filename, table[keep].sort_values(keep[:-1]))


def smoke_recipe(recipe, out):
    """A tiny copy of one of their recipes, for --smoke training on CPU (same trainer, tiny sizes)."""
    doc = json.loads((repo() / "configs" / f"{recipe}.json").read_text())
    doc.update(steps=2, batch_size=2, micro_batch=1, max_len=64, warmup=0, save_every=1000,
               eval_blocks=0, device="cpu", precision="float32", threads=1,
               model=dict(doc.get("model", {}), hidden=64, layers=2, heads=4))
    doc.pop("dataset", None)
    path = Path(out)
    path.write_text(json.dumps(doc, indent=2))
    return path


# ---------------------------------------------------------------------- one cell, one summary
def run_module(model, module, extra=(), smoke_extra=(), result=None, **labels):
    """Run one of their mechanistic modules on one model and keep every scalar as <module>.csv."""
    out = experiment(module, model, extra=[*extra, *(smoke_extra if profile.smoke() else ())])
    path = out / "results" / (result or f"{module}.json")
    return save_flat(f"{module}.csv", path, model=model, arm=arm_of(model),
                     training_seed=MODELS.get(model, {}).get("seed"), experiment=module, **labels)


def read_all(filenames):
    """Concatenate the given result CSVs of this question (smoke runs in --smoke), skipping absent ones."""
    import pandas as pd
    from tinylm import results
    which = "smoke" if profile.smoke() else "latest"
    tables = []
    for name in filenames:
        try:
            table = results.read(name, which=which)
        except FileNotFoundError:
            continue
        if "analysis" in table:             # the older name of the column; old and new runs can be read together
            old = table.pop("analysis")
            table["experiment"] = table["experiment"].fillna(old) if "experiment" in table else old
        tables.append(table)
    if not tables:
        raise results.NoRuns(f"none of {list(filenames)} exists yet: run the cells first")
    return pd.concat(tables, ignore_index=True)


def summarize_modules(modules, headline=r"accuracy|rate|chance|top1|share|delta",
                       index=("experiment", "model", "arm", "training_seed")):
    """all_numbers.csv (every scalar) + headline.csv (metrics matching `headline`), printed."""
    from tinylm import results
    table = read_all([f"{m}.csv" for m in modules])
    save_all_numbers(table, index=index)
    numeric = table[table.value.apply(lambda v: isinstance(v, (int, float)) or _is_float(v))].copy()
    numeric["value"] = numeric.value.astype(float)
    head = numeric[numeric.metric.str.contains(headline, regex=True)]
    results.save("headline.csv", head)
    print(head.pivot_table(index=["experiment", "metric"], columns="model", values="value", aggfunc="first")
          .head(60).to_string())
    return table


def _is_float(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False
