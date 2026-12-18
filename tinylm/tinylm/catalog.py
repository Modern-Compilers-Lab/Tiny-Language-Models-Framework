"""What TinyLM supports, for `python -m tinylm list [questions|models|datasets|benchmarks|recipes|names]`.

The lists are read from the code, so a question, a model size, a language or a recipe that you add appears here
by itself. Only CORPORA and BENCHMARKS are written by hand: tests/test_catalog.py compares them with the code
that prepares them (originals/other_models).
"""
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORPORA = {          # real code for training: `--job data-<name>` of names/models_19m prepares it
    "codesearchnet": "Python functions, from code-search-net/code_search_net on Hugging Face",
    "thevault": "Python functions, from Fsoft-AIC/the-vault-function on Hugging Face",
    "codeparrot": "Python files, from codeparrot/codeparrot-clean on Hugging Face",
}
BENCHMARKS = {       # `--benchmark <name>` of names/benchmarks_19m
    "codexglue_py150": "token completion", "codexglue_cloze_all": "choose the masked identifier",
    "codexglue_cloze_maxmin": "choose between max and min", "bifi": "repair a syntax error",
    "manytypes4py": "rank type annotations", "cruxeval_input": "find an input that gives an output",
    "cruxeval_output": "predict the output of a call",
}


def questions():
    """(topic/name, title, status) of every question."""
    rows = []
    for readme in sorted(ROOT.glob("questions/*/*/README.md")):
        text = readme.read_text()
        status = re.search(r"^Status: *([^.\n]*)", text, flags=re.M)
        rows.append((readme.parent.relative_to(ROOT / "questions").as_posix(), text.splitlines()[0].lstrip("# "),
                     status.group(1).strip() if status else ""))
    return rows


def models():
    """(preset, family, sizes) of every model that can be trained from random weights."""
    from .models import presets
    sizes = {"n_layer": "layers", "num_hidden_layers": "layers", "n_embd": "width", "hidden_size": "width",
             "n_head": "heads", "num_attention_heads": "heads"}
    return [(name, p["family"], ", ".join(f"{p[k]} {sizes[k]}" for k in sizes if k in p))
            for name, p in presets.PRESETS.items()]


def names():
    """(policy, first line of its description) of every way to choose variable names."""
    from .data import names as module
    policies = ["coverage", "window", "reserved", "unseen", "fresh", "exchange", "familiar", "pool", "natural",
                "from_list"]
    return [(p, (inspect.getdoc(getattr(module, p)) or "").split("\n")[0]) for p in policies]


def show(what=None):
    """Print one list, or all of them."""
    def title(text):
        print(f"\n{text}")

    if what in (None, "questions"):
        title("QUESTIONS (questions/<name>/)")
        for name, text, status in questions():
            print(f"  {name:45s} {text}\n  {'':45s}   {status}")
    if what in (None, "models"):
        from .models.hooks import FAMILY_OF
        title('MODELS to train from random weights: models.new("<name>", vocab_size=...)')
        for name, family, sizes in models():
            print(f"  {name:25s} {family:12s} {sizes}")
        title('PRETRAINED MODELS: models.load("<Hugging Face name or folder>")')
        print("  any causal language model; interpretability needs one of these model types: " + ", ".join(sorted(FAMILY_OF)))
    if what in (None, "datasets"):
        from .data.tinypy import LANGUAGES
        title('GENERATED PROGRAMS: tinypy.generate("<name>", n=..., seed=...)')
        for name, spec in LANGUAGES.items():
            print(f"  {name:25s} {', '.join(spec.statements)}; depth up to {spec.max_depth}, {spec.min_lines} to {spec.max_lines} lines")
        title("REAL CODE: python questions/names/models_19m/experiment.py --job data-<name>")
        for name, text in CORPORA.items():
            print(f"  {name:25s} {text}")
    if what in (None, "benchmarks"):
        title("BENCHMARKS: python questions/names/benchmarks_19m/experiment.py --benchmark <name>")
        for name, text in BENCHMARKS.items():
            print(f"  {name:25s} {text}")
        print("  also evaluate.humaneval and evaluate.mbpp (pass@1), from a local file")
    if what in (None, "recipes"):
        from .train.recipe import RECIPES
        title("TRAINING RECIPES: train.<NAME>, or train.<NAME>.but(lr=...)")
        for name, r in RECIPES.items():
            print(f"  {name:25s} {r.optimizer}, learning rate {r.lr:g}, context {r.context}")
    if what in (None, "names"):
        title("WAYS TO CHOOSE VARIABLE NAMES: tinylm.data.names.<name>(...)")
        for name, text in names():
            print(f"  {name:25s} {text}")


CHOICES = ("questions", "models", "datasets", "benchmarks", "recipes", "names")
