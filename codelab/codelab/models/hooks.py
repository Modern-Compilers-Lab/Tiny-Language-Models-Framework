"""Hook points: the same names for the parts of every supported model (design §4.5.1).

    embed                          token (+ position) embedding: the input of block 0
    L{l}.resid_pre                 input of block l (the residual stream)
    L{l}.attn.head{h}.query        head h's query, after any rotary embedding     (B, T, d_head)
    L{l}.attn.head{h}.key          head h's own copy of its group's key            (B, T, d_head)
    L{l}.attn.head{h}.value        head h's own copy of its group's value          (B, T, d_head)
    L{l}.attn.head{h}.query_prerot / .key_prerot   before the rotary embedding (rotary models)
    L{l}.attn.head{h}.pattern      attention probabilities, query x key            (B, T, T)
    L{l}.attn.head{h}.output       pattern @ value                                 (B, T, d_head)
    L{l}.attn.head{h}.contribution head h's write into the residual stream:        (B, T, d_model)
                                   output @ W_O[:, head h columns]^T + b_O / n_heads
    L{l}.attn.kv{g}.key / .value   group g's key / value, shared by its heads (GQA / MQA)
    L{l}.attn.out                  attention output added to the residual          (B, T, d_model)
    L{l}.mlp.out                   MLP output added to the residual
    L{l}.resid_post                output of block l
    final                          output of the final norm
    logits                         output of the unembedding
    module:<dotted.path>           output of any submodule (escape hatch)

The design document's spellings `attn.output`, `mlp.output`, `.values`, `final_norm` are
accepted as aliases. Per-head quantities exist only while a layer is hooked: its attention is
then computed by `attention_by_heads` below, in fp32, eager (explicit softmax), dropout off.

    acts = record(model, input_ids, ["L1.attn.head0.pattern", "L1.resid_post"])
    logits = run(model, input_ids, edits=[Scale("L1.attn.head0.output", 0.0)])
    ids = generate(model, input_ids, 20, edits=[Scale("L1.attn.head0.output", 0.0)])

Generation with a KV cache (`generate`, `Decoder`): each forward pass runs only the NEW tokens.
Positions are absolute positions in the full (left-padded) sequence: an edit is told the
absolute position of the first new token (`context.offset`) and the interp edits select their
`positions=` in that frame, so an edit applies to the new positions only and gives the same
result as rerunning the whole sequence at every step. In a hooked layer the edited per-head keys
and values are kept (fp32) and reused by later steps; an attention-pattern edit acts on the new
query rows over all cached keys.

An edit is any object with `.point` and `.apply(activation, context) -> activation`; `Replace`
and `Scale` are here, the interp module adds more. An edit on a per-head point changes only that
head. Every run checks that each edit was applied at least once (`edit.calls`); a point that is
never reached raises an error, so an adapter broken by a transformers upgrade cannot pass
silently. Adapters were tested with transformers `TESTED_TRANSFORMERS`.
"""
import re
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

TESTED_TRANSFORMERS = "5.5.4"

ALIASES = {"attn.output": "attn.out", "mlp.output": "mlp.out", ".values": ".value",
           "final_norm": "final"}
HEAD_PARTS = ("query_prerot", "key_prerot", "query", "key", "value", "pattern", "output",
              "contribution")
_LAYER = re.compile(r"^L(\d+)\.(resid_pre|resid_post|attn\.out|mlp\.out)$")
_HEAD = re.compile(r"^L(\d+)\.attn\.head(\d+)\.(" + "|".join(HEAD_PARTS) + r")$")
_GROUP = re.compile(r"^L(\d+)\.attn\.kv(\d+)\.(key|value)$")


def normalise(point):
    """Canonical spelling of a point name (resolves the design-document aliases)."""
    if point.startswith("module:"):
        return point
    for old, new in ALIASES.items():
        if point == old or point.endswith(old):
            point = point[: len(point) - len(old)] + new
    if not (point in ("embed", "final", "logits") or _LAYER.match(point) or _HEAD.match(point)
            or _GROUP.match(point)):
        raise ValueError(f"unknown hook point {point!r}")
    return point


# ---------------------------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------------------------
@dataclass
class Context:
    """What an edit is told about the activation it receives. `offset` is the absolute position
    of the activation's first token (dimension 1): 0 in a full run, the number of positions
    already cached in an incremental decoding step."""
    point: str
    layer: int | None = None
    head: int | None = None
    offset: int = 0


def token_slice(value, activation, context):
    """The part of a full-sequence `value` (batch, tokens, ...) that lines up with `activation`:
    tokens offset .. offset + T of it. A value whose token axis has length 1, or a value with
    fewer dimensions, broadcasts and is returned unchanged.

    Example:
        donor = record(model, ids, ["L1.mlp.out"])["L1.mlp.out"]     # (B, T_full, d)
        token_slice(donor, activation, context)                         # (B, T_new, d)
    """
    if value.dim() != activation.dim() or value.shape[1] == 1:
        return value
    T = activation.shape[1]
    if value.shape[1] < context.offset + T:
        raise ValueError(f"{context.point}: value covers {value.shape[1]} positions, the run "
                         f"needs positions {context.offset}..{context.offset + T - 1}")
    return value[:, context.offset:context.offset + T]


class Edit:
    """Base class: subclasses implement apply(activation, context) -> new activation."""

    def __init__(self, point):
        self.point = normalise(point)
        self.calls = 0

    def apply(self, activation, context):
        raise NotImplementedError


class Replace(Edit):
    """Replace the activation by `value` (broadcast to its shape).

    Example:
        donor = record(model, other_ids, ["L1.attn.head2.output"])["L1.attn.head2.output"]
        run(model, ids, edits=[Replace("L1.attn.head2.output", donor)])
    """

    def __init__(self, point, value):
        super().__init__(point)
        self.value = value

    def apply(self, activation, context):
        value = token_slice(self.value, activation, context)
        return value.to(activation.device, activation.dtype).expand_as(activation).clone()


class Scale(Edit):
    """Multiply the activation by `factor` (0 ablates it).

    Example:
        logits = run(model, ids, edits=[Scale("L0.attn.head3.output", 0.0)])
        logits = run(model, ids, edits=[Scale("L2.mlp.out", 0.5)])
    """

    def __init__(self, point, factor):
        super().__init__(point)
        self.factor = factor

    def apply(self, activation, context):
        return activation * self.factor


# ---------------------------------------------------------------------------------------------
# Session: which points to record, which edits to apply, during one forward pass
# ---------------------------------------------------------------------------------------------
@dataclass
class Session:
    """One forward pass. In an incremental step (`kv` is a dict) the activations hold the new
    positions offset.. only; kv[layer] = per-head (keys, values) (B, H, T_cached, D) of the
    hooked layers, kept between steps; window: attend only to the last `window` positions;
    all_layers: hook every layer's attention (needed for the window)."""
    record: set
    edits: dict                                   # point -> [Edit, ...]
    acts: dict = field(default_factory=dict)
    offset: int = 0
    kv: dict | None = None
    window: int | None = None
    all_layers: bool = False

    def wants(self, point):
        return point in self.record or point in self.edits

    def visit(self, point, x, layer=None, head=None):
        """Apply the edits of `point` to x, keep x if recorded, return the (new) x."""
        for edit in self.edits.get(point, ()):
            x = edit.apply(x, Context(point, layer, head, self.offset))
            edit.calls += 1
        if point in self.record:
            self.acts[point] = x.detach().clone()
        return x

    def visit_heads(self, layer, part, t):
        """Visit `L{layer}.attn.head{h}.{part}` for every touched head of t (B, H, ...)."""
        for h in range(t.shape[1]):
            name = f"L{layer}.attn.head{h}.{part}"
            if self.wants(name):
                t[:, h] = self.visit(name, t[:, h].clone(), layer, h)
        return t

    def heads_touched(self, layer, part, n_heads):
        return [h for h in range(n_heads) if self.wants(f"L{layer}.attn.head{h}.{part}")]

    def hooks_attention(self, layer):
        if self.all_layers or (self.kv is not None and layer in self.kv):
            return True
        prefix = (f"L{layer}.attn.head", f"L{layer}.attn.kv")
        return any(p.startswith(prefix) for p in self.record | set(self.edits))


# ---------------------------------------------------------------------------------------------
# The attention computation shared by all families
# ---------------------------------------------------------------------------------------------
def attention_by_heads(s, layer, q, k, v, *, scale, w_o, b_o, mask=None, rotate=None,
                       past=None):
    """Causal attention computed head by head in fp32, visiting every per-head hook point.

    q: (B, H, T, D) queries and k, v: (B, G, T, D) keys and values of the T positions run now
    (absolute positions s.offset .. s.offset + T - 1), keys and queries before any rotary
    embedding; `rotate(x)` applies it to (B, n, T, D) (None: no rotary). `mask` is the model's
    attention mask: None (plain causal), boolean (True = attend) or additive, broadcastable to
    (B, H, T, T_keys). w_o: (d_model, H*D) output projection, b_o its bias or None.
    Head h reads kv group h // (H // G), the convention of transformers' repeat_kv.
    Incremental step (s.kv is a dict): the edited per-head keys and values of the new positions
    are appended to s.kv[layer] and the queries attend over all of them; `past` = the model
    cache's (keys, values) (B, G, s.offset, D), after rotary, starts s.kv[layer] when the layer
    is hooked for the first time in the middle of a generation.
    Returns the attention output (B, T, d_model) in the dtype of q.
    """
    dtype = q.dtype
    q, k, v, w_o = q.float(), k.float(), v.float(), w_o.float()
    B, H, T, D = q.shape
    G = k.shape[1]
    group_of = torch.arange(H, device=q.device) // (H // G)

    # queries and keys, before and after the rotary embedding
    if rotate is not None:
        q = rotate(s.visit_heads(layer, "query_prerot", q))
        k_pre_heads = k[:, group_of].clone()
        k = rotate(k)
    for g in range(G):
        for part, t in (("key", k), ("value", v)):
            name = f"L{layer}.attn.kv{g}.{part}"
            if s.wants(name):
                t[:, g] = s.visit(name, t[:, g].clone(), layer)
    k, v = k[:, group_of].clone(), v[:, group_of].clone()        # each head's own copy
    if rotate is not None:
        for h in s.heads_touched(layer, "key_prerot", H):
            name = f"L{layer}.attn.head{h}.key_prerot"
            new = s.visit(name, k_pre_heads[:, h].clone(), layer, h)
            if name in s.edits:                                  # re-rotate the edited key
                k[:, h] = rotate(new.unsqueeze(1))[:, 0]
    q = s.visit_heads(layer, "query", q)
    k = s.visit_heads(layer, "key", k)
    v = s.visit_heads(layer, "value", v)
    if s.kv is not None:                        # incremental: earlier positions from the store
        if layer not in s.kv:
            if s.offset and past is None:
                raise RuntimeError(f"layer {layer}: no cached keys to start from")
            pk, pv = (past[0][:, group_of].float(), past[1][:, group_of].float()) if s.offset \
                else (k[:, :, :0], v[:, :, :0])
            s.kv[layer] = (pk[:, :, :s.offset], pv[:, :, :s.offset])
        pk, pv = s.kv[layer]
        k, v = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
        s.kv[layer] = (k, v)
    Tk = k.shape[2]

    # pattern and per-head output
    scores = (q @ k.transpose(-2, -1)) * scale
    lowest = torch.finfo(torch.float32).min     # as transformers' eager mask: a fully masked
    q_pos = torch.arange(Tk - T, Tk, device=q.device)       # row (left padding) stays finite
    k_pos = torch.arange(Tk, device=q.device)
    if mask is None:
        scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], lowest)
    elif mask.dtype == torch.bool:
        scores = scores.masked_fill(~mask[..., -Tk:], lowest)
    else:
        scores = scores + mask[..., -Tk:].float()
    if s.window is not None:                    # sliding window: the last `window` positions
        scores = scores.masked_fill(q_pos[:, None] - k_pos[None, :] >= s.window, lowest)
    pattern = s.visit_heads(layer, "pattern", torch.softmax(scores, dim=-1))
    out = s.visit_heads(layer, "output", pattern @ v)              # (B, H, T, D)

    # write into the residual stream
    if s.heads_touched(layer, "contribution", H):
        w = w_o.view(-1, H, D)                                      # (d_model, H, D)
        contrib = torch.einsum("bhtd,mhd->bhtm", out, w)
        if b_o is not None:
            contrib = contrib + b_o.float() / H
        attn_out = s.visit_heads(layer, "contribution", contrib).sum(dim=1)
    else:
        attn_out = out.transpose(1, 2).reshape(B, T, H * D) @ w_o.T
        if b_o is not None:
            attn_out = attn_out + b_o.float()
    return attn_out.to(dtype)


# ---------------------------------------------------------------------------------------------
# Family adapters: where the blocks are, and how each family's attention splits into heads
# ---------------------------------------------------------------------------------------------
def _no_cache(s):
    if s.kv is None:
        raise ValueError("hooked runs use a KV cache only through hooks.generate / Decoder "
                         "(call the model with use_cache=False)")


def _tinytracer_attention(s, layer, m, x, past_kv=None, attention_mask=None):
    if past_kv is not None:
        _no_cache(s)
    q, k, v = m.split_heads(x)
    T = x.shape[1]
    q_pos = torch.arange(s.offset, s.offset + T, device=x.device)
    k_pos = torch.arange(s.offset + T, device=x.device)
    mask = m.score_bias(q_pos, k_pos, attention_mask)    # ALiBi / RPB + causal + padding
    rotate = (lambda t: m.rotate(t, q_pos)) if m.position == "rope" else None
    out = attention_by_heads(s, layer, q, k, v, scale=m.head_size ** -0.5,
                             w_o=m.c_proj.weight, b_o=m.c_proj.bias, mask=mask, rotate=rotate,
                             past=past_kv)
    k = m.rotate(k, q_pos)                              # the model's own cache: unedited keys
    if past_kv is not None:                             # (only its length is used again)
        k, v = torch.cat((past_kv[0], k), dim=2), torch.cat((past_kv[1], v), dim=2)
    return m.dropout(out), (k, v)


def _rope_of(module, position_embeddings):
    """The family's own apply_rotary_pos_emb (handles partial rotary in GPT-NeoX)."""
    apply = sys.modules[type(module).__module__].apply_rotary_pos_emb
    cos, sin = position_embeddings
    return lambda t: apply(t, t, cos, sin)[0]


def _hf_cache(s, cache, layer, k, v):
    """Append the new (unedited) keys and values to the model's own cache, so that its length
    and masks stay right, and return the earlier ones (B, G, s.offset, D); None without cache."""
    if cache is None:
        return None
    _no_cache(s)
    keys, values = cache.update(k, v, layer)
    T = k.shape[2]
    return keys[:, :, :keys.shape[2] - T], values[:, :, :values.shape[2] - T]


def _llama_attention(s, layer, m, hidden_states, position_embeddings=None, attention_mask=None,
                     past_key_values=None, **kwargs):
    """Llama, Qwen2, Mistral, StarCoder2: q_proj / k_proj / v_proj / o_proj, RoPE, GQA."""
    B, T, _ = hidden_states.shape
    D = m.head_dim
    q = m.q_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    k = m.k_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    v = m.v_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    rotate = _rope_of(m, position_embeddings)
    past = _hf_cache(s, past_key_values, layer, rotate(k), v) if past_key_values is not None \
        else None
    out = attention_by_heads(s, layer, q, k, v, scale=m.scaling, w_o=m.o_proj.weight,
                             b_o=m.o_proj.bias, mask=attention_mask, rotate=rotate, past=past)
    return out, None


def _gpt_bigcode_attention(s, layer, m, hidden_states, layer_past=None, attention_mask=None,
                           **kwargs):
    """GPT-BigCode (StarCoder 1): fused c_attn, multi-query (one kv group) or multi-head."""
    B, T, E = hidden_states.shape
    D = m.head_dim
    qkv = m.c_attn(hidden_states)
    if m.multi_query:
        q, k, v = qkv.split((E, D, D), dim=-1)
        q = q.view(B, T, -1, D).transpose(1, 2)
        k, v = k.unsqueeze(1), v.unsqueeze(1)                # (B, 1, T, D)
    else:
        q, k, v = qkv.view(B, T, m.num_heads, 3 * D).transpose(1, 2).split(D, dim=-1)
    past = _hf_cache(s, layer_past, layer, k, v)
    return attention_by_heads(s, layer, q, k, v, scale=m.scaling, w_o=m.c_proj.weight,
                              b_o=m.c_proj.bias, mask=attention_mask, past=past), None


def _gpt_neox_attention(s, layer, m, hidden_states, attention_mask=None, layer_past=None,
                        position_embeddings=None, **kwargs):
    """GPT-NeoX: fused query_key_value laid out per head, partial rotary, dense."""
    B, T, _ = hidden_states.shape
    qkv = m.query_key_value(hidden_states).view(B, T, -1, 3 * m.head_size).transpose(1, 2)
    q, k, v = qkv.chunk(3, dim=-1)
    rotate = _rope_of(m, position_embeddings)
    past = _hf_cache(s, layer_past, layer, rotate(k), v) if layer_past is not None else None
    return attention_by_heads(s, layer, q, k, v, scale=m.scaling, w_o=m.dense.weight,
                              b_o=m.dense.bias, mask=attention_mask, rotate=rotate,
                              past=past), None


@dataclass
class Adapter:
    """Where a family keeps its parts (dotted paths from the top model) and its attention."""
    blocks: str
    attn: str            # attribute of a block
    mlp: str             # attribute of a block
    final: str
    logits: str
    attention: callable
    rotary: bool


ADAPTERS = {
    "tinytracer": Adapter("blocks", "sa", "ffwd", "ln_f", "lm_head", _tinytracer_attention, False),
    "llama": Adapter("model.layers", "self_attn", "mlp", "model.norm", "lm_head",
                     _llama_attention, True),
    "gpt_bigcode": Adapter("transformer.h", "attn", "mlp", "transformer.ln_f", "lm_head",
                           _gpt_bigcode_attention, False),
    "gpt_neox": Adapter("gpt_neox.layers", "attention", "mlp", "gpt_neox.final_layer_norm",
                        "embed_out", _gpt_neox_attention, True),
}
FAMILY_OF = {"tinytracer": "tinytracer", "llama": "llama", "qwen2": "llama", "mistral": "llama",
             "starcoder2": "llama", "gpt_bigcode": "gpt_bigcode", "gpt_neox": "gpt_neox"}


def family(model):
    """Adapter name of a model (its config.model_type mapped through FAMILY_OF)."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in FAMILY_OF:
        raise ValueError(f"no hook adapter for model_type {model_type!r}; supported: "
                         f"{sorted(FAMILY_OF)}")
    if model_type == "tinytracer" and "TinyTracer" not in type(model).__name__:
        raise ValueError("tinytracer config on an unexpected class")
    return FAMILY_OF[model_type]


def points(model):
    """Every named hook point of a model (without `module:` paths).

    Example:
        names = points(model)
        [p for p in names if p.startswith("L0.attn.head0")]
    """
    a = ADAPTERS[family(model)]
    blocks = model.get_submodule(a.blocks)
    attn = getattr(blocks[0], a.attn)
    H, G = _head_counts(model)
    parts = [p for p in HEAD_PARTS if a.rotary or not p.endswith("_prerot")]
    names = ["embed"]
    for l in range(len(blocks)):
        names.append(f"L{l}.resid_pre")
        names += [f"L{l}.attn.head{h}.{p}" for h in range(H) for p in parts]
        names += [f"L{l}.attn.kv{g}.{p}" for g in range(G) for p in ("key", "value")]
        names += [f"L{l}.attn.out", f"L{l}.mlp.out", f"L{l}.resid_post"]
    return names + ["final", "logits"]


def head_counts(model):
    """(number of layers, number of query heads) of a supported model.

    Example:
        n_layers, n_heads = head_counts(model)
        heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    """
    a = ADAPTERS[family(model)]
    return len(model.get_submodule(a.blocks)), _head_counts(model)[0]


def _head_counts(model):
    """(query heads, key/value groups) per layer."""
    c = model.config
    if c.model_type == "tinytracer":
        return c.n_head, c.n_head
    H = c.num_attention_heads
    if c.model_type == "gpt_bigcode":
        return H, 1 if c.multi_query else H
    return H, getattr(c, "num_key_value_heads", None) or H


# ---------------------------------------------------------------------------------------------
# record and run
# ---------------------------------------------------------------------------------------------
def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _replace_first(out, x):
    return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x


@contextmanager
def _patching_precision(model):
    """fp32 matmuls without TF32, eval mode (dropout off); restored afterwards."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    training = model.training
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model.eval()
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        model.train(training)


@contextmanager
def _installed(model, s):
    """Install hooks for session s on model; remove them on exit."""
    a = ADAPTERS[family(model)]
    blocks = model.get_submodule(a.blocks)
    handles, patched = [], []

    def output_hook(point, layer=None):
        def hook(module, args, out):
            return _replace_first(out, s.visit(point, _first(out), layer))
        return hook

    def input_hook(names, layer):
        def visit(x):
            for point in names:
                if s.wants(point):
                    x = s.visit(point, x, None if point == "embed" else layer)
            return x

        def hook(module, args, kwargs):
            if args:
                return (visit(args[0]),) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = visit(kwargs["hidden_states"])
            return args, kwargs
        return hook

    try:
        for l, block in enumerate(blocks):
            attn = getattr(block, a.attn)
            if s.hooks_attention(l):
                attn.forward = (lambda m, l: lambda *args, **kw: a.attention(s, l, m, *args, **kw)
                                )(attn, l)
                patched.append(attn)
            names = (["embed"] if l == 0 else []) + [f"L{l}.resid_pre"]
            if any(s.wants(n) for n in names):          # embed = what block 0 receives
                handles.append(block.register_forward_pre_hook(
                    input_hook(names, l), with_kwargs=True))
            for point, module in ((f"L{l}.attn.out", attn), (f"L{l}.mlp.out", getattr(block, a.mlp)),
                                  (f"L{l}.resid_post", block)):
                if s.wants(point):
                    handles.append(module.register_forward_hook(output_hook(point, l)))
        for point, path in (("final", a.final), ("logits", a.logits)):
            if s.wants(point):
                handles.append(model.get_submodule(path).register_forward_hook(output_hook(point)))
        for point in s.record | set(s.edits):
            if point.startswith("module:"):
                module = model.get_submodule(point[len("module:"):])
                handles.append(module.register_forward_hook(output_hook(point)))
        yield
    finally:
        for h in handles:
            h.remove()
        for m in patched:
            del m.forward                          # back to the class's forward


def _check_version():
    import transformers
    if transformers.__version__ != TESTED_TRANSFORMERS:
        warnings.warn(f"hook adapters were tested with transformers {TESTED_TRANSFORMERS}, "
                      f"found {transformers.__version__}: run tests/test_models.py", stacklevel=3)


def _session(model, record_points, edits, **options):
    """A Session for one forward pass; resets the edits' call counts."""
    by_point = {}
    for e in edits:
        by_point.setdefault(normalise(e.point), []).append(e)
        e.calls = 0
    s = Session(record={normalise(p) for p in record_points}, edits=by_point, **options)
    dtype = next(model.parameters()).dtype
    if s.edits and dtype != torch.float32:
        warnings.warn(f"patching a {dtype} model: hooked attention runs in fp32 but the rest "
                      "of the model does not", stacklevel=4)
    return s


def _check_applied(edits):
    missed = [e.point for e in edits if e.calls == 0]
    if missed:
        raise RuntimeError(f"edits never applied (hook point not reached): {missed}")


def _forward(model, inputs, record_points=(), edits=()):
    _check_version()
    if not isinstance(inputs, dict):
        inputs = {"input_ids": inputs}
    edits = list(edits)
    s = _session(model, record_points, edits)
    kwargs = {} if family(model) == "tinytracer" else {"use_cache": False}
    with _patching_precision(model), _installed(model, s), torch.no_grad():
        logits = model(**inputs, **kwargs).logits
    _check_applied(edits)
    return logits, s.acts


def record(model, inputs, points, edits=()):
    """Run the model and return {point: activation} for the requested points (optionally
    while applying edits). `inputs`: input_ids (B, T) or a dict with attention_mask.

    Example:
        acts = record(model, ids, ["L0.attn.head1.pattern", "L1.resid_post"])
        acts["L0.attn.head1.pattern"].shape        # (B, T, T)
    """
    logits, acts = _forward(model, inputs, points, edits)
    missing = [p for p in points if normalise(p) not in acts]
    if missing:
        raise RuntimeError(f"hook points never reached: {missing}")
    return {p: acts[normalise(p)] for p in points}


def run(model, inputs, edits=()):
    """Run the model with edits applied and return its logits (fp32 eager attention in hooked
    layers, TF32 off, dropout off). With no edits this equals the plain forward.

    Example:
        clean = run(model, ids)
        ablated = run(model, ids, edits=[Scale("L1.attn.head0.output", 0.0)])
    """
    logits, _ = _forward(model, inputs, (), edits)
    return logits


# ---------------------------------------------------------------------------------------------
# Incremental decoding with a KV cache
# ---------------------------------------------------------------------------------------------
class Decoder:
    """A sequence being decoded with a KV cache: each `forward` runs only the new tokens, with
    edits applied to them (positions are absolute in the full left-padded sequence).

    The first call runs the prompt (input_ids (B, T), attention_mask (B, T) with 0 = left
    padding, default all ones); later calls append tokens (B, n). Without edits, with no
    window and no hooked layer the model runs its own forward (TinyTracer: the KV-cached path
    of generate_greedy; Hugging Face: past_key_values=DynamicCache(), the positions of
    model.generate). A layer whose attention is hooked once stays hooked: its edited per-head
    keys and values are kept in `kv` (fp32). `window`: attend only to the last `window`
    positions (the sliding window of Aziz's eval_harness); once the sequence is longer than the
    window every layer is hooked.
    `rollback(length)` forgets every position from `length` on (to try a step and undo it).

    Example:
        dec = Decoder(model)
        logits = dec.forward(ids, edits=[Zero("L1.attn.head0.output")])      # (B, T, V)
        logits = dec.forward(logits[:, -1:].argmax(-1))                        # (B, 1, V)
    """

    def __init__(self, model, window=None):
        _check_version()
        self.model, self.window = model, window
        self.tiny = family(model) == "tinytracer"
        self.length, self.kv = 0, {}
        self.mask = self.positions = self.cache = None
        self.acts = {}

    def forward(self, input_ids, attention_mask=None, edits=(), record_points=()):
        """Logits (B, n, V) of the new tokens; `record_points` are kept in `self.acts`."""
        B, n = input_ids.shape
        device = input_ids.device
        if self.length == 0:
            mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
            self.mask = mask.float() if self.tiny else mask.long()
            if not self.tiny:
                from transformers import DynamicCache
                self.cache = DynamicCache()
                self.positions = (self.mask.cumsum(-1) - 1).clamp(min=0)
        else:
            if attention_mask is not None:
                raise ValueError("attention_mask is given with the prompt only")
            self.mask = torch.cat((self.mask, torch.ones(B, n, dtype=self.mask.dtype,
                                                         device=device)), dim=1)
            if not self.tiny:
                step = torch.arange(1, n + 1, device=device).view(1, n)
                self.positions = torch.cat((self.positions,
                                            self.positions[:, -1:] + step), dim=1)
        edits = list(edits)
        windowed = self.window is not None and self.length + n > self.window
        s = _session(self.model, record_points, edits, offset=self.length, kv=self.kv,
                     window=self.window, all_layers=windowed)
        if self.tiny:
            inputs = dict(input_ids=input_ids, attention_mask=self.mask,
                          past_key_values=self.cache)
        else:
            inputs = dict(input_ids=input_ids, attention_mask=self.mask,
                          position_ids=self.positions[:, -n:], past_key_values=self.cache,
                          use_cache=True)
        hooked = s.edits or s.record or s.all_layers or self.kv
        with torch.no_grad():
            if hooked:
                with _patching_precision(self.model), _installed(self.model, s):
                    out = self.model(**inputs)
            else:
                out = self.model(**inputs)
        _check_applied(edits)
        if self.tiny:
            self.cache = out.past_key_values
        self.length += n
        self.acts = s.acts
        return out.logits

    def rollback(self, length):
        """Forget positions length.. (the cache, the stored keys and values, the mask)."""
        if self.tiny:
            self.cache = [(k[:, :, :length], v[:, :, :length]) for k, v in self.cache]
        else:
            self.cache.crop(length)
            self.positions = self.positions[:, :length]
        self.kv = {l: (k[:, :, :length], v[:, :, :length]) for l, (k, v) in self.kv.items()}
        self.mask = self.mask[:, :length]
        self.length = length


def _position_limit(model):
    """Longest sequence a TinyTracer with a learned position table (APE, RPB) can index, else None."""
    config = getattr(model, "config", None)
    if getattr(config, "position", None) in ("ape", "rpb"):
        return config.block_size
    return None


def generate(model, input_ids, max_new_tokens, edits=(), stop=None, window=None, pick=None):
    """Greedy decoding with a KV cache, edits applied at every step (to the new positions).

    input_ids: (B, T), or a dict with input_ids and attention_mask (left padding).
    edits: a list, applied at every step, or a function(decoder) -> list for edits that change
        from step to step (decoder.length = absolute position of the step's first token).
    stop: a token id (or a set of ids); a row that wrote it keeps writing it, and decoding ends
        when every row has. window: see Decoder. pick: function(logits (B, V)) -> ids (B,)
        (default argmax).
    Returns (B, T + n) ids, prompt included, as model.generate; n <= max_new_tokens. For APE/RPB
    TinyTracers, T + n <= block_size (their position tables end there; the trace data fits).
    Without edits this equals TinyTracer.generate_greedy and model.generate(do_sample=False)
    token for token; with edits, the no-cache loop that reruns the whole sequence.

    Example:
        out = generate(model, ids, 20)
        out = generate(model, ids, 20, edits=[Zero("L1.attn.head0.output", positions=[7])])
    """
    if isinstance(input_ids, dict):
        ids, mask = input_ids["input_ids"], input_ids.get("attention_mask")
    else:
        ids, mask = input_ids, None
    stops = None if stop is None else torch.tensor(sorted(stop) if isinstance(stop, (set, list,
                                                    tuple)) else [stop], device=ids.device)
    edits_at = edits if callable(edits) else (lambda decoder: edits)
    pick = pick or (lambda logits: logits.argmax(dim=-1))
    limit = _position_limit(model)                   # learned positions: no index past the table
    if limit is not None:
        max_new_tokens = max(0, min(max_new_tokens, limit - ids.shape[1]))
        if max_new_tokens == 0:
            return ids
    dec = Decoder(model, window)
    logits = dec.forward(ids, mask, edits_at(dec))
    new = []
    finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
    for step in range(max_new_tokens):
        token = pick(logits[:, -1, :].float()).view(-1)
        if stops is not None:
            if new:                                  # a finished row repeats its stop token
                token = torch.where(finished, new[-1].view(-1), token)
            finished |= torch.isin(token, stops)
        new.append(token.view(-1, 1))
        if step == max_new_tokens - 1 or (stops is not None and bool(finished.all())):
            break
        logits = dec.forward(token.view(-1, 1), None, edits_at(dec))
    return torch.cat([ids] + new, dim=1)
