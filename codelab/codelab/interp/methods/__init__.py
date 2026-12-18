"""Methods: reusable analyses built from record / edit / readout, one file each (design §4.5.4).

    copy_score.copy_score(model, probes)             attention of each head to earlier names
    ablation.ablation_curve(metric, ranking)         top-k heads vs random / layer-matched sets
    forced_attention.forced_attention(model, probes, ranking)    SetPattern, with repair counts
    patching.patch_effects(recipient, donor, ...)    activation patching, in or between models
    patching.path_patching(model, clean, corrupted, senders, receivers, metric)
    attribution.attribution_table(model, probes)     direct logit attribution per component
    trace_interventions.trace_interventions(model, programs, heads)   exact match of whole
                                                     greedy traces under ablation / forcing

Each returns a pandas DataFrame and each file has a one-call `run_*` entry point taking a model
path. This file holds the two helpers they share: `load_model` and `make_probes`.
"""
from ...data.tokenizers import TinyPyTokenizer
from ..positions import boundary_probes, name_start_probes, tokenize


def load_model(model):
    """A model object from a path (HF / CodeLab folder, or an old TinyTracer .pth/.pt state
    dict), or the model itself. Returns (model, tokenizer or None).

    Example:
        model, tok = load_model("runs/tinytracer_p80")
        model, _ = load_model("checkpoints1337_80/checkpoint_1.00.pth")
    """
    from ... import models
    if not isinstance(model, str) and not hasattr(model, "__fspath__"):
        return model, None
    path = str(model)
    if path.endswith((".pth", ".pt")):
        return models.load_legacy_checkpoint(path), None
    return models.load(path)


def make_probes(records, tokenizer, kind="boundary", **options):
    """Probes from records: kind "boundary" (TinyPy name ends) or "name_start" (real code).
    With the TinyPy tokenizer the text is the "trace" training text (code, '\\n', trace,
    '\\n\\n') and boundary probes default to the originals' choices: answer '=' (re-printed
    assignment lines) and other-name keys on '=' / '?' delimiters. group = record index.

    Example:
        probes = make_probes(test_records, tinypy(2), "boundary")
        probes = make_probes(functions, hf_tokenizer, "name_start")
    """
    out = []
    tiny = isinstance(tokenizer, TinyPyTokenizer)
    for i, rec in enumerate(records):
        t = tokenize(rec, tokenizer, end="\n\n" if tiny else "")
        if kind == "boundary":
            if tiny:
                options.setdefault("next_tokens", {tokenizer.ids["="]})
                options.setdefault("other_delims", {tokenizer.ids["="], tokenizer.ids["?"]})
            out += boundary_probes(t, group=i, **options)
        elif kind == "name_start":
            out += name_start_probes(t, group=i, **options)
        else:
            raise ValueError("kind is 'boundary' or 'name_start'")
    return out
