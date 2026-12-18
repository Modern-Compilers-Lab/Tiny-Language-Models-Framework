"""Models: any supported model behind one interface (design §4.2).

    model, tokenizer = models.load("Qwen/Qwen2.5-Coder-0.5B")        # hub id or local folder
    model = models.new("tinytracer-21m", vocab_size=52)               # fresh, for training
    model = models.load_legacy_checkpoint("checkpoints1337_80/checkpoint_1.00.pth")

Hook points for interpretability (`record`, `run`, `Replace`, `Scale`) are in `models.hooks`.

Precision policy (design Appendix B): weights load in fp32 by default (`dtype="bfloat16"` on
request); attention defaults to "sdpa", and hooked layers recompute attention eagerly in fp32
whatever the setting. The loaded precision is recorded on the model as `model.codelab_precision`.
"""
from pathlib import Path

import torch

from . import hooks, presets
from .hooks import Edit, Replace, Scale, points, record, run
from .tinytracer import TinyTracer, TinyTracerConfig, load_legacy_checkpoint, num_params

__all__ = ["load", "new", "load_legacy_checkpoint", "TinyTracer", "TinyTracerConfig", "hooks",
           "presets", "record", "run", "points", "Edit", "Replace", "Scale", "num_params"]

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def load(name_or_path, dtype="float32", attn_implementation="sdpa", device="cpu",
         local_files_only=False):
    """Load a model and its tokenizer from a Hugging Face hub id or a local folder.

    A folder whose config.json says model_type "tinytracer" loads as a TinyTracer (its tokenizer,
    the TinyPy one, lives in codelab.data and is returned as None here).

    Example:
        model, tok = load("bigcode/starcoder2-3b", dtype="bfloat16", device="cuda")
        model, _ = load("runs/tinytracer_p80")
    """
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    config_file = Path(name_or_path) / "config.json"
    if config_file.exists() and '"tinytracer"' in config_file.read_text():
        model, tokenizer = TinyTracer.from_pretrained(name_or_path, dtype=DTYPES[dtype]), None
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(
            name_or_path, dtype=DTYPES[dtype], attn_implementation=attn_implementation,
            local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(name_or_path, local_files_only=local_files_only)
    model = model.to(device).eval()
    model.codelab_precision = dict(weights=dtype, attention=getattr(
        model.config, "_attn_implementation", "sdpa"))
    return model, tokenizer


def new(preset, vocab_size, seed=None, **overrides):
    """A freshly initialised model of a named preset (see presets.PRESETS), in fp32.

    Example:
        model = new("tinytracer-21m", vocab_size=52, seed=1337)
        model = new("gpt_bigcode-19m", vocab_size=49152)
    """
    if seed is not None:
        torch.manual_seed(seed)
    cfg = presets.config(preset, vocab_size, **overrides)
    if cfg.model_type == "tinytracer":
        return TinyTracer(cfg)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
