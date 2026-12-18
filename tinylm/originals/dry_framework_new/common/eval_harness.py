"""
Hard-match generative eval, importable from a training loop.

The model here is architecturally identical to the training model (same module
names, same parameter shapes) but adds a KV cache and a padding mask so
generation is fast. Weights are copied in with load_state_dict, so a trainer can
build this once and refresh it after every shard.

Scoring is hard match only: the generated trace must equal the reference trace
token for token.
"""

import os
import re
import math
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from tqdm import tqdm

from tinypy_tokenizer import TinypyTokenizer


PROMPT_RE = re.compile("((?:.|\n)*?#STEP\n)((?:.|\n)*)")
MAX_GEN_TOKENS = 4096


# -----------------------------------------------------------------------------
# Model with KV cache
# -----------------------------------------------------------------------------
def get_alibi_slope(num_heads):
    x = (2 ** 8) ** (1 / num_heads)
    return torch.tensor([1 / x ** (i + 1) for i in range(num_heads)])


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_size = n_embd // n_head
        self.dropout_p = dropout
        self.block_size = block_size

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer("m", get_alibi_slope(n_head).view(1, n_head, 1, 1))
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

    def forward(self, x, past_kv=None, attention_mask=None):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_size).permute(0, 2, 1, 3)
        k = k.view(B, T, self.n_head, self.head_size).permute(0, 2, 1, 3)
        v = v.view(B, T, self.n_head, self.head_size).permute(0, 2, 1, 3)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        # sliding window: keep only the last block_size keys/values
        if k.size(2) > self.block_size:
            k = k[:, :, -self.block_size:, :]
            v = v[:, :, -self.block_size:, :]

        present_kv = (k, v)
        total_len = k.size(2)

        if past_kv is not None:
            # decode: q is a single position, sitting at the far right
            relative_pos = torch.arange(total_len, device=x.device) - (total_len - 1)
            dist = -torch.abs(relative_pos).view(1, 1, 1, total_len)
            attn_mask = self.m * dist
        else:
            pos = torch.arange(T, device=x.device)
            relative_pos = pos[None, :] - pos[:, None]
            dist = -torch.abs(relative_pos).view(1, 1, T, T)
            alibi_bias = self.m * dist
            causal = torch.triu(
                torch.full((T, T), float("-inf"), device=x.device), diagonal=1
            ).view(1, 1, T, T)
            attn_mask = alibi_bias + causal

        # K/V was trimmed from the right, so slice the padding mask from the
        # right too or the two fall out of alignment.
        if attention_mask is not None:
            mask_slice = attention_mask[:, -total_len:].view(B, 1, 1, total_len)
            attn_mask = attn_mask + (1.0 - mask_slice) * -1e9

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0, is_causal=False)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = F.softmax(att + attn_mask, dim=-1)
            y = att @ v

        y = y.permute(0, 2, 1, 3).contiguous().view(B, T, C)
        return self.c_proj(y), present_kv


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.SiLU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)
        self.ln2 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)

    def forward(self, x, past_kv=None, attention_mask=None):
        sa_out, present_kv = self.sa(self.ln1(x), past_kv, attention_mask)
        x = x + sa_out
        x = x + self.ffwd(self.ln2(x))
        return x, present_kv


class EvalGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, bias=False)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx, past_kvs=None, attention_mask=None):
        x = self.token_embedding_table(idx)
        new_past_kvs = []
        for i, block in enumerate(self.blocks):
            p_kv = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(x, p_kv, attention_mask)
            new_past_kvs.append(present_kv)
        x = self.ln_f(x)
        return self.lm_head(x), new_past_kvs


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
@torch.no_grad()
def generate(model, idx_list, max_new_tokens, eos_token_id, device, ctx,
             block_size, show_pbar=False):
    """Left-padded batched greedy decode. Stops once every sequence has emitted
    eos at least once."""
    B = len(idx_list)
    max_len = max(len(t) for t in idx_list)

    input_tensor = torch.zeros((B, max_len), dtype=torch.long, device=device)
    attention_mask = torch.zeros((B, max_len), dtype=torch.float32, device=device)
    for i, seq in enumerate(idx_list):
        l = len(seq)
        input_tensor[i, -l:] = seq
        attention_mask[i, -l:] = 1.0

    with ctx:
        logits, past_kvs = model(input_tensor, attention_mask=attention_mask)
        next_token_logits = logits[:, -1, :]

    if attention_mask.size(1) > block_size:
        attention_mask = attention_mask[:, -block_size:]

    generated = []
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    it = range(max_new_tokens)
    if show_pbar:
        it = tqdm(it, desc="decode", leave=False)

    for _ in it:
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        # keep emitting eos once finished so the output stays rectangular
        if finished.any():
            next_token = torch.where(
                finished.view(-1, 1),
                torch.full_like(next_token, eos_token_id),
                next_token,
            )

        generated.append(next_token)
        finished |= (next_token.squeeze(1) == eos_token_id)
        if finished.all():
            break

        new_col = torch.ones((B, 1), dtype=torch.float32, device=device)
        attention_mask = torch.cat((attention_mask, new_col), dim=1)
        if attention_mask.size(1) > block_size:
            attention_mask = attention_mask[:, -block_size:]

        with ctx:
            logits, past_kvs = model(next_token, past_kvs=past_kvs,
                                     attention_mask=attention_mask)
        next_token_logits = logits[:, -1, :]

    gen_tensor = torch.cat(generated, dim=1)
    return [gen_tensor[i].tolist() for i in range(B)]


# -----------------------------------------------------------------------------
# Test set loading and scoring
# -----------------------------------------------------------------------------
def load_test_set(path, tokenizer, limit=None):
    """Returns a list of (prompt_ids, reference_output_string, prompt_str),
    sorted longest-output-first so batches are shape-homogeneous."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    examples = [e for e in raw.split("\n\n") if e.strip()]
    if limit:
        examples = examples[:limit]

    items = []
    for ex in examples:
        match = PROMPT_RE.match(ex)
        if match is None:
            continue
        prompt = match.group(1)
        output = match.group(2)
        items.append((tokenizer.encode(prompt),
                      " ".join(tokenizer.tokenize(output)),
                      prompt))
    items.sort(key=lambda t: len(t[1]), reverse=True)
    return items


@torch.no_grad()
def run_hard_match(model, items, tokenizer, device, block_size,
                   batch_size=64, amp=True, log_fn=print, tag="",
                   dump_csv_path=None):
    """Greedy-decode every item and count exact matches. Returns a dict."""
    model.eval()
    ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
           if amp else nullcontext())
    eos = tokenizer.encod_map['\n\n']

    hits = 0
    total = 0
    rows = []
    start = time.time()

    for b0 in range(0, len(items), batch_size):
        batch = items[b0:b0 + batch_size]
        tensors = [torch.tensor(p, dtype=torch.long, device=device)
                   for p, _, _ in batch]
        max_out = max(len(ref.split(" ")) for _, ref, _ in batch)
        budget = min(max_out + 16, MAX_GEN_TOKENS)

        gens = generate(model, tensors, budget, eos, device, ctx, block_size)

        for (prompt_ids, ref, prompt_str), gen_ids in zip(batch, gens):
            gen_str = " ".join(tokenizer.decode(gen_ids))
            gen_clean = gen_str.split(" \n\n")[0]
            ok = (gen_clean == ref)
            hits += ok
            total += 1
            if dump_csv_path is not None:
                rows.append({"correct": int(ok), "prompt": prompt_str,
                             "reference": ref, "generated": gen_clean})

        log_fn(f"  [{tag}] {total}/{len(items)} | hard {hits/total*100:.2f}% "
               f"| {time.time()-start:.0f}s")

    if dump_csv_path is not None:
        os.makedirs(os.path.dirname(dump_csv_path) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(dump_csv_path, index=False)

    return {"tag": tag, "n": total, "hard_hits": hits,
            "hard_acc": hits / max(1, total),
            "seconds": time.time() - start}