"""TinyTracer: the small decoder trained on generated TinyPy traces (TinyLM and ICLR papers).

One class, `TinyTracer`, reproduces every variant found in the sources, with the original
parameter names, so old checkpoints load unchanged:

    position="alibi"  the thesis model (default). Sources: release_2026/research_question_2/
                      training/optimus_train_new.py, .../evaluation/simple_arch.py (Ibrahim),
                      dry_framework_new/02_training/train_stage1.py (Aziz, same architecture),
                      tiny_scale/repro/model.py (our port).
    position="ape"    learned absolute positions, `position_embedding_table` (RQ1 exp4_beta_APE).
    position="rope"   rotary, interleaved pairs, base 10000 (RQ1 exp4_beta_RoPE).
    position="rpb"    learned relative bias per head and distance, `rel_pos_bias` (exp4_beta_RPB).

Every variant: pre-norm blocks with RMSNorm(eps 1e-5), a fused bias-free `c_attn`, an MLP
Linear(4x, no bias) -> SiLU -> Linear (no bias), a final LayerNorm without bias and an untied
`lm_head` with bias. The APE and RPB sources give `c_proj` a bias; ALiBi and RoPE do not
(`proj_bias` in the config). Sizes (`presets.py`): 5.6M (8x240, 10 heads), 21M (12x384, 16
heads, the thesis), 84M (18x624, 26 heads); head size is 24 in all three.

The class is a Hugging Face `PreTrainedModel`, so `save_pretrained` / `from_pretrained` work
(folder with config.json and model.safetensors). `load_legacy_checkpoint` reads the old
`torch.save(model.state_dict())` files.

    model = load_legacy_checkpoint("ckpt_p0.1s_szS/checkpoint_0.20.pth")
    logits = model(input_ids).logits
    model.save_pretrained("folder"); TinyTracer.from_pretrained("folder")
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

POSITIONS = ("alibi", "ape", "rope", "rpb")


class TinyTracerConfig(PretrainedConfig):
    """Sizes and positional scheme of a TinyTracer. `block_size` is the context length (512 in
    every source); it sizes the APE table and the RPB bias table."""
    model_type = "tinytracer"

    def __init__(self, vocab_size=52, n_layer=12, n_head=16, n_embd=384, block_size=512,
                 dropout=0.0, position="alibi", proj_bias=None, **kwargs):
        if position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}, got {position!r}")
        self.vocab_size, self.n_layer, self.n_head, self.n_embd = vocab_size, n_layer, n_head, n_embd
        self.block_size, self.dropout, self.position = block_size, dropout, position
        # The APE and RPB sources have a bias on c_proj, the ALiBi and RoPE sources do not.
        self.proj_bias = position in ("ape", "rpb") if proj_bias is None else proj_bias
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)


def alibi_slopes(n_head):
    """The sources' slopes: 1 / (2^8)^((i+1)/n_head), i = 0..n_head-1 (float32)."""
    x = (2 ** 8) ** (1 / n_head)
    return torch.tensor([1 / x ** (i + 1) for i in range(n_head)])


def rope_rotate(x, positions, base=10000.0):
    """Rotary embedding exactly as exp4_beta_RoPE: pairs (x[2i], x[2i+1]) rotated by
    position * base^(-2i/d). x: (B, heads, T, d); positions: (T,) long."""
    d = x.shape[-1]
    theta = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device).float() / d))
    freqs = torch.einsum("i,j->ij", positions.float(), theta)
    sin, cos = torch.sin(freqs).view(1, 1, -1, d // 2), torch.cos(freqs).view(1, 1, -1, d // 2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Multi-head causal attention. The interp adapter reuses `split_heads`, `rotate` and
    `score_bias`, so the hooked computation is the same as this forward."""

    def __init__(self, config):
        super().__init__()
        C, H = config.n_embd, config.n_head
        assert C % H == 0
        self.n_head, self.n_embd, self.head_size = H, C, C // H
        self.position, self.dropout_p = config.position, config.dropout
        self.c_attn = nn.Linear(C, 3 * C, bias=False)
        self.c_proj = nn.Linear(C, C, bias=config.proj_bias)
        self.dropout = nn.Dropout(config.dropout)
        if self.position == "alibi":
            self.register_buffer("m", alibi_slopes(H).view(1, H, 1, 1))
        if self.position == "rpb":
            self.rel_pos_bias = nn.Parameter(torch.zeros(H, config.block_size))

    def split_heads(self, x):
        """x (B, T, C) -> q, k, v, each (B, n_head, T, head_size)."""
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        return [t.view(B, T, self.n_head, self.head_size).transpose(1, 2) for t in (q, k, v)]

    def rotate(self, x, positions):
        """Positional rotation of queries/keys (RoPE only; identity otherwise)."""
        return rope_rotate(x, positions) if self.position == "rope" else x

    def score_bias(self, q_pos, k_pos, attention_mask=None):
        """Additive attention bias (1 or B, n_head or 1, Tq, Tk): ALiBi or RPB, the causal
        mask, and left padding (`attention_mask` (B, Tk), 0 = pad) as in simple_arch.py."""
        rel = q_pos[:, None] - k_pos[None, :]                      # i - j, >= 0 when allowed
        causal = torch.zeros(rel.shape, device=rel.device).masked_fill(rel < 0, float("-inf"))
        bias = causal.view(1, 1, *rel.shape)
        if self.position == "alibi":
            bias = self.m * -torch.abs(rel).view(1, 1, *rel.shape) + bias
        elif self.position == "rpb":
            idx = rel.clamp(0, self.rel_pos_bias.shape[-1] - 1)
            bias = self.rel_pos_bias[:, idx].unsqueeze(0) + bias
        if attention_mask is not None:
            B = attention_mask.shape[0]
            pad = (1.0 - attention_mask[:, :len(k_pos)].float().view(B, 1, 1, len(k_pos))) * -1e9
            bias = bias + pad
        return bias

    def forward(self, x, past_kv=None, attention_mask=None):
        B, T, C = x.shape
        q, k, v = self.split_heads(x)
        past = 0 if past_kv is None else past_kv[0].shape[2]
        q_pos = torch.arange(past, past + T, device=x.device)
        q, k = self.rotate(q, q_pos), self.rotate(k, q_pos)
        if past_kv is not None:
            k, v = torch.cat((past_kv[0], k), dim=2), torch.cat((past_kv[1], v), dim=2)
        k_pos = torch.arange(k.shape[2], device=x.device)
        dropout_p = self.dropout_p if self.training else 0.0
        # Each branch computes attention the way its source did, so logits match bit for bit.
        if self.position == "rpb":                               # explicit softmax (RPB source)
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)
            att = F.softmax(att + self.score_bias(q_pos, k_pos, attention_mask), dim=-1)
            y = self.dropout(att) @ v
        elif self.position in ("ape", "rope") and past_kv is None and attention_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        else:
            bias = self.score_bias(q_pos, k_pos, attention_mask)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                               dropout_p=dropout_p, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.c_proj(y)), (k, v)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        C = config.n_embd
        self.net = nn.Sequential(nn.Linear(C, 4 * C, bias=False), nn.SiLU(),
                                 nn.Linear(4 * C, C, bias=False), nn.Dropout(config.dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sa = CausalSelfAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.RMSNorm(normalized_shape=config.n_embd, eps=1e-5)
        self.ln2 = nn.RMSNorm(normalized_shape=config.n_embd, eps=1e-5)

    def forward(self, x, past_kv=None, attention_mask=None):
        sa_out, present = self.sa(self.ln1(x), past_kv, attention_mask)
        x = x + sa_out
        x = x + self.ffwd(self.ln2(x))
        return x, present


class TinyTracer(PreTrainedModel):
    """The TinyPy decoder. forward(input_ids, attention_mask=None, labels=None,
    past_key_values=None) -> CausalLMOutputWithPast(loss, logits, past_key_values).

    Example:
        model = TinyTracer(TinyTracerConfig(vocab_size=52))
        logits = model(torch.tensor([[1, 2, 3]])).logits      # (1, 3, 52)
    """
    config_class = TinyTracerConfig
    base_model_prefix = "tinytracer"
    _no_split_modules = ["Block"]

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        if config.position == "ape":
            self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=False)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.post_init()

    def _init_weights(self, module):
        # The sources use PyTorch's default initialisation; keep it.
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm, nn.RMSNorm)):
            module.reset_parameters()
        if isinstance(module, CausalSelfAttention):
            if module.position == "alibi":
                module.m.copy_(alibi_slopes(module.n_head).view(1, -1, 1, 1))
            if module.position == "rpb":
                nn.init.zeros_(module.rel_pos_bias)

    def get_input_embeddings(self):
        return self.token_embedding_table

    def forward(self, input_ids, attention_mask=None, labels=None, past_key_values=None, **kwargs):
        T = input_ids.shape[1]
        x = self.token_embedding_table(input_ids)
        past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        if self.config.position == "ape":
            x = x + self.position_embedding_table(self._ape_positions(T, past, attention_mask, x.device))
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, None if past_key_values is None else past_key_values[i],
                               attention_mask)
            presents.append(present)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.reshape(-1))
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=presents)

    @staticmethod
    def _ape_positions(T, past, attention_mask, device):
        """Learned absolute positions of the T new tokens. Without a mask: past .. past+T-1.
        With a (B, past+T) mask (0 = left pad): each row counts only its real tokens, so a
        left-padded row gets 0, 1, ... from its first real token, as the right-padded windows
        of the original optimus_eval.py (APE_CL) do; pads get position 0."""
        if attention_mask is None:
            return torch.arange(past, past + T, device=device)
        counted = attention_mask.to(device).long().cumsum(-1) - 1
        return counted.clamp(min=0)[:, -T:]

    @torch.no_grad()
    def generate_greedy(self, prompts, max_new_tokens):
        """Greedy decoding with left padding and a KV cache, as simple_arch.py.

        Example:
            out = model.generate_greedy([torch.tensor([1, 2]), torch.tensor([3])], 5)
            out[0]                     # prompt followed by 5 generated tokens
        """
        device = self.lm_head.weight.device
        B, L = len(prompts), max(len(p) for p in prompts)
        if self.config.position in ("ape", "rope", "rpb") and L + max_new_tokens > self.config.block_size:
            return self._generate_sliding(prompts, max_new_tokens)   # positions stay < block_size, as optimus_eval.py
        ids = torch.zeros((B, L), dtype=torch.long, device=device)
        mask = torch.zeros((B, L), dtype=torch.float32, device=device)
        for i, p in enumerate(prompts):
            ids[i, L - len(p):], mask[i, L - len(p):] = p, 1.0
        out = self(ids, attention_mask=mask)
        new = []
        for _ in range(max_new_tokens):
            token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            new.append(token)
            mask = torch.cat((mask, torch.ones((B, 1), device=device)), dim=1)
            out = self(token, attention_mask=mask, past_key_values=out.past_key_values)
        new = torch.cat(new, dim=1)
        return [torch.cat([p.to(device), new[i]]) for i, p in enumerate(prompts)]

    @torch.no_grad()
    def _generate_sliding(self, prompts, max_new_tokens):
        """APE, RoPE and RPB past block_size, as the original optimus_eval.py (APE_CL, ROPE_CL, RPB_CL) generate():
        no KV cache; every step re-reads each sequence's last block_size tokens with positions
        0 .. block_size-1 (the window slides by one token per step once it is full)."""
        device, W = self.lm_head.weight.device, self.config.block_size
        seqs = [p.to(device) for p in prompts]
        new = []
        for _ in range(max_new_tokens):
            windows = [s[-W:] for s in seqs]
            L = max(len(w) for w in windows)
            ids = torch.zeros((len(seqs), L), dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), L), dtype=torch.float32, device=device)
            for i, w in enumerate(windows):
                ids[i, L - len(w):], mask[i, L - len(w):] = w, 1.0
            token = self(ids, attention_mask=mask).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            new.append(token)
            seqs = [torch.cat([s, token[i]]) for i, s in enumerate(seqs)]
        new = torch.cat(new, dim=1)
        return [torch.cat([p.to(device), new[i]]) for i, p in enumerate(prompts)]


def load_legacy_checkpoint(path, n_head=None, block_size=512, **config):
    """Load an old `torch.save(model.state_dict())` TinyTracer file (thesis, Aziz, repro).

    The positional scheme and sizes are read from the weights. The head count cannot be read
    from APE/RoPE weights: it comes from `n_head=`, else from a `model_cfg.json` next to the
    file (written by tiny_scale/repro), else from the ALiBi/RPB tensors, else 16 (thesis).
    Prefixes from torch.compile (`_orig_mod.`) and DDP (`module.`) are removed.

    Example:
        model = load_legacy_checkpoint("checkpoints1337_80/checkpoint_1.00.pth")
        model.save_pretrained("tinytracer_p80")             # new folder format
    """
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.endswith("sa.causal_mask")}  # RPB buffer, rebuilt
    vocab_size, n_embd = sd["token_embedding_table.weight"].shape
    n_layer = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    if "blocks.0.sa.m" in sd:
        position, heads = "alibi", sd["blocks.0.sa.m"].shape[1]
    elif "blocks.0.sa.rel_pos_bias" in sd:
        position, heads = "rpb", sd["blocks.0.sa.rel_pos_bias"].shape[0]
        block_size = sd["blocks.0.sa.rel_pos_bias"].shape[1]
    elif "position_embedding_table.weight" in sd:
        position, heads = "ape", None
        block_size = sd["position_embedding_table.weight"].shape[0]
    else:
        position, heads = "rope", None
    cfg_file = Path(path).with_name("model_cfg.json")
    if n_head is None and cfg_file.exists():
        n_head = json.loads(cfg_file.read_text()).get("n_head")
    n_head = n_head or heads or 16
    cfg = TinyTracerConfig(vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                           block_size=block_size, position=position,
                           proj_bias="blocks.0.sa.c_proj.bias" in sd, **config)
    model = TinyTracer(cfg)
    model.load_state_dict(sd, strict=True)
    return model.eval()


def num_params(model):
    """Trainable parameters (the sources' count: 21.28M for the thesis model at vocab 52)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
