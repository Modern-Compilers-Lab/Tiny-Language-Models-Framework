"""Load framework checkpoints and expose per-head attention tensors.

Supports GPT-BigCode, Llama and GPT-NeoX; dimensions come from the model config.
"""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import torch.nn.functional as F

import env  # noqa: F401  (puts tinylm/originals/ on sys.path)

IDENTIFIER_CHAR = re.compile(r"[A-Za-z0-9_]")


class TokenText:
    """The text of a token as written after a letter, its leading space kept.

    A token is not decoded alone: a SentencePiece tokenizer (CodeLlama's) drops the space at the
    start of what it decodes, so that alone a token beginning a word (" in") reads like one that
    continues the word before it ("in")."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}
        self.anchor = tok("a", add_special_tokens=False)["input_ids"][-1]
        self.head = self.decode([self.anchor])

    def decode(self, ids):
        return self.tok.decode(ids, clean_up_tokenization_spaces=False)

    def __call__(self, i):
        if i not in self.cache:
            s = self.decode([self.anchor, i])
            self.cache[i] = s[len(self.head) :] if s.startswith(self.head) else self.decode([i])
        return self.cache[i]


def continues_identifier(tok, size):
    """For every token id below size: True if, written right after an identifier, it extends it."""
    import numpy as np

    text = TokenText(tok)
    cont = np.zeros(size, dtype=bool)
    for i in range(len(tok)):
        s = text(i)
        cont[i] = bool(s) and bool(IDENTIFIER_CHAR.match(s[0]))
    return cont


def resolve_checkpoint(path):
    """Accept a Hugging Face directory or a training run directory with model/."""
    p = Path(path).expanduser()
    config = p / "config.json"
    is_hf = config.exists() and "model_type" in json.loads(config.read_text())
    if p.is_dir() and not is_hf:
        if (p / "model" / "config.json").exists():
            return str(p / "model")
        raise ValueError(f"No Hugging Face config.json in {p} or {p / 'model'}")
    return str(path)


def load_model(source, device="cpu"):
    """Return (tokenizer, causal LM, Layout) from a path or an HFModel object."""
    if hasattr(source, "causal_lm") and hasattr(source, "tokenizer"):
        interface = source
    else:
        from transformers.utils import logging

        from other_models.models import HFModel

        logging.disable_progress_bar()
        interface = HFModel(resolve_checkpoint(source), device=device, dtype="float32")
    model = interface.causal_lm.eval()
    # Attention weights are only returned by the eager implementation.
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    else:
        model.config._attn_implementation = "eager"
    tok = interface.tokenizer
    if not getattr(tok, "is_fast", False):
        raise ValueError("A fast tokenizer with character offsets is required")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if tok.pad_token_id is None:
        raise ValueError("Tokenizer needs a pad or EOS token")
    tok.padding_side = "right"
    return tok, model, Layout(model)


class Layout:
    """Per-layer attention modules and output projections of one model.

    Value tensors passed to value_hooks callbacks are [batch, token, head, head_dim],
    with shared key/value heads repeated for every query head.
    """

    def __init__(self, model):
        self.model = model
        c = model.config
        self.arch = c.model_type
        # Qwen2 has the modules of Llama under the same names (its query, key and value
        # projections have a bias, which the code below already reads).
        if self.arch == "qwen2":
            self.arch = "llama"
        if self.arch not in ("gpt_bigcode", "llama", "gpt_neox"):
            raise ValueError(
                f"Unsupported attention architecture {self.arch!r}; "
                "supported: gpt_bigcode, llama, gpt_neox, qwen2"
            )
        self.H = c.num_attention_heads
        self.L = c.num_hidden_layers
        self.E = c.hidden_size
        self.D = getattr(c, "head_dim", None) or self.E // self.H
        self.context = c.max_position_embeddings
        if self.arch == "gpt_bigcode":
            blocks = model.transformer.h
            self.attentions = [b.attn for b in blocks]
            self.projections = [m.c_proj for m in self.attentions]
            self.input_norms = [b.ln_1 for b in blocks]
            self.final_norm = model.transformer.ln_f
        elif self.arch == "llama":
            blocks = model.model.layers
            self.attentions = [b.self_attn for b in blocks]
            self.projections = [m.o_proj for m in self.attentions]
            self.input_norms = [b.input_layernorm for b in blocks]
            self.final_norm = model.model.norm
        else:
            blocks = model.gpt_neox.layers
            self.attentions = [b.attention for b in blocks]
            self.projections = [m.dense for m in self.attentions]
            self.input_norms = [b.input_layernorm for b in blocks]
            self.final_norm = model.gpt_neox.final_layer_norm
        self.mlps = [b.mlp for b in blocks]
        if len(self.projections) != self.L:
            raise ValueError("Unsupported nonuniform layer layout")
        if any(p.weight.shape[1] != self.H * self.D for p in self.projections):
            raise ValueError("Unsupported output projection or head dimension layout")
        # The scoring code reads GPT-2 style names; model.config itself is not changed.
        self.config = SimpleNamespace(
            n_layer=self.L,
            n_head=self.H,
            n_embd=self.H * self.D,
            n_positions=self.context,
            vocab_size=c.vocab_size,
            multi_query=getattr(c, "multi_query", False),
        )

    def value_module(self, attention):
        if self.arch == "llama":
            return attention.v_proj
        if self.arch == "gpt_bigcode":
            return attention.c_attn
        return attention.query_key_value

    def value_hooks(self, callback):
        handles = []
        for li, m in enumerate(self.attentions):

            def hook(mod, args, out, li=li):
                b, t = out.shape[:2]
                if self.arch == "llama":
                    v = out.reshape(b, t, -1, self.D)
                    v = v.repeat_interleave(self.H // v.shape[2], dim=2)
                elif self.arch == "gpt_bigcode" and self.model.config.multi_query:
                    v = out[..., self.E + self.D : self.E + 2 * self.D]
                    v = v.unsqueeze(2).expand(-1, -1, self.H, -1)
                else:
                    v = out.reshape(b, t, self.H, 3 * self.D)[..., 2 * self.D :]
                callback(li, v)

            handles.append(self.value_module(m).register_forward_hook(hook))
        return handles

    def project(self, layer, x):
        """Query, key and value of hidden states x, each [..., head, head_dim]."""
        m = self.attentions[layer]
        if self.arch == "llama":
            q = F.linear(x, m.q_proj.weight, m.q_proj.bias)
            k = F.linear(x, m.k_proj.weight, m.k_proj.bias)
            v = F.linear(x, m.v_proj.weight, m.v_proj.bias)
            q = q.reshape(*x.shape[:-1], -1, self.D)
            k = k.reshape(*x.shape[:-1], -1, self.D)
            v = v.reshape(*x.shape[:-1], -1, self.D)
            repeat = self.H // k.shape[-2]
            return (
                q,
                k.repeat_interleave(repeat, dim=-2),
                v.repeat_interleave(repeat, dim=-2),
            )
        module = self.value_module(m)
        out = F.linear(x, module.weight, module.bias)
        if self.arch == "gpt_bigcode" and self.model.config.multi_query:
            q, k, v = out.split((self.E, self.D, self.D), dim=-1)
            q = q.reshape(*x.shape[:-1], self.H, self.D)
            shape = (*x.shape[:-1], self.H, self.D)
            return q, k.unsqueeze(-2).expand(shape), v.unsqueeze(-2).expand(shape)
        q, k, v = out.reshape(*x.shape[:-1], self.H, 3 * self.D).chunk(3, dim=-1)
        return q, k, v

    def side_hook(self, layer, side, x):
        """Make one side ("query" or "key") of a layer read the hidden states x."""
        m = self.attentions[layer]
        if self.arch == "llama":
            module = m.q_proj if side == "query" else m.k_proj
            return module.register_forward_hook(
                lambda mod, args, out: F.linear(x, mod.weight, mod.bias)
            )
        module = self.value_module(m)
        multi_query = self.arch == "gpt_bigcode" and self.model.config.multi_query

        def hook(mod, args, out):
            new = F.linear(x, mod.weight, mod.bias)
            out = out.clone()
            if multi_query:
                a, b = (0, self.E) if side == "query" else (self.E, self.E + self.D)
                out[..., a:b] = new[..., a:b]
                return out
            shape = (*out.shape[:2], self.H, 3 * self.D)
            a, b = (0, self.D) if side == "query" else (self.D, 2 * self.D)
            out = out.reshape(shape)
            out[..., a:b] = new.reshape(shape)[..., a:b]
            return out.flatten(-2)

        return module.register_forward_hook(hook)

    def head_output(self, layer, head, values):
        """What a head adds to the residual stream, given its [..., head_dim] output."""
        w = self.projections[layer].weight[:, head * self.D : (head + 1) * self.D]
        return values @ w.T

    def validate_k(self, ks):
        for k in ks:
            if k < 1 or 2 * k > self.L * self.H:
                raise ValueError(
                    f"k={k} needs at least {2 * k} heads for disjoint controls; "
                    f"the model has {self.L * self.H}"
                )


def select_heads(ranked, a, layout):
    """Restrict ranked (score, layer, head) rows to --layers and --heads."""
    layers = set(a.layers) if getattr(a, "layers", None) else set(range(layout.L))
    heads = set(tuple(x) for x in a.heads) if getattr(a, "heads", None) else None
    if not layers <= set(range(layout.L)):
        raise ValueError("Layer index out of range")
    if heads is not None and not heads <= {
        (l, h) for l in layers for h in range(layout.H)
    }:
        raise ValueError("Head index out of range or outside the selected layers")
    selected = [
        r for r in ranked if r[1] in layers and (heads is None or (r[1], r[2]) in heads)
    ]
    ks = list(range(1, a.kmax + 1)) if hasattr(a, "kmax") else getattr(a, "ks", [])
    if ks and 2 * max(ks) > len(selected):
        raise ValueError(
            "Selected head pool too small for k and disjoint random controls"
        )
    return selected


def source_label(source):
    if isinstance(source, (str, os.PathLike)) or hasattr(source, "__fspath__"):
        return os.path.abspath(os.fspath(source))
    return getattr(source, "name", type(source).__name__)
