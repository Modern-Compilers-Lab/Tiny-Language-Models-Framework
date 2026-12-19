"""Trace interventions: exact match of COMPLETE greedy traces under head interventions.

The question (ICLR follow-up task T2). Ablation and forced attention on probes measure one token. Do
the copy heads matter for the whole output? Each renamed program is traced by greedy decoding
(KV cache) and scored by exact match of the complete trace, under one condition:

  none              no intervention
  ablate_selected   the k selected copy heads' outputs zeroed at every position
  ablate_random_d{i} k random heads (any layer, not the selected ones) zeroed the same way;
                    draw i of n_random fixed-seed draws
  forced_match      ORACLE. While the generated trace still equals the reference, at every
                    position where the reference says the current name ends (the token just
                    written is a letter and the next reference token is not), the selected
                    heads' attention row at that position is replaced by equal weight on the
                    delimiters after the earlier occurrences of the same name (SetPattern), and
                    their outputs recomputed from the model's own values
  forced_on_error   ORACLE, minimal: as forced_match, but only at the name ends where the
                    unmodified model would write the wrong token (the step is first run without
                    intervention, then rerun forcing only the rows whose top token is wrong)

Reproduces aziz_t1t2/followup_t2_trace_interventions.py (Aziz; conditions, oracle
bookkeeping `Track`, generation loop `generate`, scoring and CSV columns of `main`) with its
originals/dry_framework_new/common/eval_harness.py decoding (greedy, KV cache, sliding window
of block_size keys, MAX_GEN_TOKENS 4096) and 05_xai/ablate_heads.py `draw_random`. The forced
and ablated heads go through tinylm.models.hooks (Decoder, SetPattern, Zero) instead of their
hand-written attention. Not reproduced: their default bf16 autocast on CUDA (`--no-amp` off);
TinyLM runs fp32, so per-program results equal their `--no-amp` runs.

    table = trace_interventions(model, programs, selected=[(9, 15), (9, 12), (9, 13)])
    table = run_trace_interventions("shard023.pt", "10240_snippets_test_OOD.txt",
                                    pct="1", seed="2345", copy_summary="copy_summary_all.csv")
"""
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...data.tokenizers import TinyPyTokenizer
from ...models.hooks import Decoder
from ..edits import SetPattern, Zero

CONDITIONS = ("none", "forced_match", "forced_on_error", "ablate_selected", "ablate_random_d0",
              "ablate_random_d1", "ablate_random_d2")
COLUMNS = ["model_pct", "model_seed", "condition", "heads", "idx", "correct", "n_forced",
           "div_index", "expected", "got", "ref_len", "gen_len"]
PROMPT_RE = re.compile("((?:.|\n)*?#STEP\n)((?:.|\n)*)")      # eval_harness.py:28
MAX_GEN_TOKENS = 4096                                         # eval_harness.py:29


# ---------------------------------------------------------------------------------------------
# programs and heads
# ---------------------------------------------------------------------------------------------
def load_programs(test_file, tokenizer=None, start=0, end=None):
    """Programs `start..end` of a trace file (examples separated by a blank line), split into
    prompt (code up to '#STEP\\n') and reference trace, as followup_t2 `load_rows`.

    Example:
        programs = load_programs("10240_snippets_test_OOD.txt", start=5120, end=10240)
        programs[0]["ref_toks"][:5]
    """
    tok = tokenizer or TinyPyTokenizer(2)
    text = Path(test_file).read_text(encoding="utf-8")
    examples = [e for e in text.split("\n\n") if e.strip()]
    rows = []
    for i in range(start, len(examples) if end is None else min(end, len(examples))):
        prompt, output = PROMPT_RE.match(examples[i]).groups()
        rows.append({"idx": i, "prompt_toks": tok.tokenize(prompt),
                     "prompt_ids": tok.encode(prompt), "ref_toks": tok.tokenize(output)})
    return rows


def parse_heads(text):
    """'L9H15 L9H12' -> [(9, 15), (9, 12)] (ablate_heads.parse_heads)."""
    return [tuple(int(x) for x in t[1:].split("H")) for t in str(text).split()]


def format_heads(heads):
    return " ".join(f"L{l}H{h}" for l, h in heads)


def crc_seed(*parts):
    """The T1/T2 scripts' seed: crc32 of the parts joined by '|' (followup_t2 crc_seed)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def draw_random(n_sets, k, exclude, n_layers, n_heads, rng):
    """n_sets sorted sets of k distinct heads from any layer, none in `exclude`
    (05_xai/ablate_heads.py draw_random, same draws for the same numpy Generator).

    Example:
        draw_random(3, 3, [(9, 15)], 12, 16, np.random.default_rng(crc_seed("t2", "1", "2345")))
    """
    excluded, out = set(exclude), []
    while len(out) < n_sets:
        s = []
        while len(s) < k:
            c = (int(rng.integers(n_layers)), int(rng.integers(n_heads)))
            if c not in excluded and c not in s:
                s.append(c)
        out.append(sorted(s))
    return out


def selected_heads(copy_summary, pct, seed, k=3):
    """The model's top-k copy heads, selected on its own-seed probe set (copy_summary_all.csv,
    as followup_t2 main)."""
    cs = pd.read_csv(copy_summary)
    row = cs[(cs.model_pct.astype(float) == float(pct)) & (cs.model_seed.astype(str) == str(seed))
             & (cs.probe_seed.astype(str) == str(seed))].iloc[0]
    return parse_heads(row.heads)[:k]


# ---------------------------------------------------------------------------------------------
# the oracle's bookkeeping
# ---------------------------------------------------------------------------------------------
def is_letter(t):
    return len(t) == 1 and "a" <= t <= "z"


class NameTracker:
    """Token strings so far, the delimiter positions after every completed occurrence of each
    name, the start of the current letter run, and whether the trace is still on the reference
    (followup_t2 `Track`, positions counted from the first prompt token)."""

    def __init__(self, prompt_toks, ref_toks):
        self.toks, self.ref, self.occ = [], ref_toks, {}
        self.run_start, self.on_ref, self.n_gen, self.n_forced = None, True, 0, 0
        for t in prompt_toks:
            self._push(t)

    def _push(self, t):
        p = len(self.toks)
        prev_letter = bool(self.toks) and is_letter(self.toks[-1])
        if is_letter(t):
            if not prev_letter:
                self.run_start = p
        elif prev_letter:
            self.occ.setdefault("".join(self.toks[self.run_start:p]), []).append(p)
            self.run_start = None
        self.toks.append(t)

    def push_generated(self, t):
        if self.on_ref and (self.n_gen >= len(self.ref) or self.ref[self.n_gen] != t):
            self.on_ref = False
        self.n_gen += 1
        self._push(t)

    def force_targets(self):
        """Delimiter positions to force onto at the token just written, or None."""
        if not self.on_ref or self.run_start is None or self.n_gen == 0:
            return None
        if self.n_gen >= len(self.ref) or is_letter(self.ref[self.n_gen]):
            return None                          # the reference does not end the name here
        return self.occ.get("".join(self.toks[self.run_start:]))


# ---------------------------------------------------------------------------------------------
# generation under one condition
# ---------------------------------------------------------------------------------------------
def generate_traces(model, programs, tokenizer=None, ablate=(), force=(), on_error=False,
                    window=None):
    """Greedy traces of a batch of programs (left padded, KV cache) with heads `ablate` zeroed
    at every position, or the oracle forcing heads `force` (on_error: forced_on_error).
    window: sliding window of keys (default the model's block_size, as eval_harness).
    Returns (generated ids per program (eos included, as followup_t2 `generate`), n_forced).

    Example:
        gen, n_forced = generate_traces(model, programs[:8], force=[(9, 15)])
    """
    tok = tokenizer or TinyPyTokenizer(2)
    eos = tok.ids["\n\n"]
    device = next(model.parameters()).device
    window = window or model.config.block_size
    B = len(programs)
    L = max(len(r["prompt_ids"]) for r in programs)
    pad = [L - len(r["prompt_ids"]) for r in programs]
    ids = torch.zeros((B, L), dtype=torch.long, device=device)
    mask = torch.zeros((B, L), dtype=torch.float32, device=device)
    for i, r in enumerate(programs):
        ids[i, pad[i]:] = torch.tensor(r["prompt_ids"], dtype=torch.long)
        mask[i, pad[i]:] = 1.0
    zero = [Zero(f"L{l}.attn.head{h}.output") for l, h in ablate]
    oracle = bool(force)
    tracks = [NameTracker(r["prompt_toks"], r["ref_toks"]) for r in programs] if oracle else None

    def forced(rows):              # rows: {batch row: key positions}; query = the new token
        keys = [rows.get(i, []) for i in range(B)]
        return [SetPattern(f"L{l}.attn.head{h}.pattern", keys, positions=[[dec.length]] * B)
                for l, h in force]

    dec = Decoder(model, window)
    logits = dec.forward(ids, mask, zero)[:, -1]
    budget = min(max(len(r["ref_toks"]) for r in programs) + 16, MAX_GEN_TOKENS)
    gen, finished = [], torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(budget):
        token = logits.argmax(-1)
        token = torch.where(finished, torch.full_like(token, eos), token)
        gen.append(token)
        finished |= token == eos
        if bool(finished.all()):
            break
        targets = {}
        if oracle:
            first_key = dec.length + 1 - window      # keys still inside the window
            for i, (tr, t, done) in enumerate(zip(tracks, token.tolist(), finished.tolist())):
                if done:
                    continue
                tr.push_generated(tok.vocab[t])
                cols = [pad[i] + p for p in (tr.force_targets() or ())
                        if pad[i] + p >= first_key]
                if cols:
                    targets[i] = cols
                    if not on_error:
                        tr.n_forced += 1
        if on_error and targets:
            # run the step untouched; force only the rows the model would get wrong
            start = dec.length
            top = dec.forward(token.view(-1, 1), None, zero)[:, -1].argmax(-1).tolist()
            bad = {i: c for i, c in targets.items()
                   if tok.vocab[top[i]] != tracks[i].ref[tracks[i].n_gen]}
            for i in bad:
                tracks[i].n_forced += 1
            dec.rollback(start)                      # rows are independent: rerunning the step
            targets = bad                            # forcing only `bad` = their per-row merge
        edits = zero + (forced(targets) if targets else [])
        logits = dec.forward(token.view(-1, 1), None, edits)[:, -1]
    G = torch.stack(gen, dim=1).tolist()
    return G, [t.n_forced for t in tracks] if oracle else [0] * B


def score_trace(generated, ref_toks, tokenizer=None):
    """Exact match and first divergence of one trace (followup_t2 main): generated ids are cut
    at the first eos and compared token by token with the reference."""
    tok = tokenizer or TinyPyTokenizer(2)
    eos = tok.ids["\n\n"]
    g = generated[:generated.index(eos)] if eos in generated else generated
    toks = [tok.vocab[i] for i in g]
    ok = toks == ref_toks
    d = None
    if not ok:
        d = next((j for j in range(min(len(toks), len(ref_toks))) if toks[j] != ref_toks[j]),
                 min(len(toks), len(ref_toks)))
    return {"correct": int(ok), "div_index": d if d is not None else -1,
            "expected": ref_toks[d] if d is not None and d < len(ref_toks) else "",
            "got": toks[d] if d is not None and d < len(toks) else "",
            "ref_len": len(ref_toks), "gen_len": len(toks)}


# ---------------------------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------------------------
def condition_heads(condition, selected, n_layers, n_heads, random_seed, n_random=3):
    """(heads used, ablate list, force list) of a condition name."""
    selected = [tuple(h) for h in selected]
    if condition == "none":
        return selected, [], []
    if condition == "ablate_selected":
        return selected, selected, []
    if condition.startswith("ablate_random_d"):
        rng = np.random.default_rng(crc_seed(*random_seed))
        draws = draw_random(n_random, len(selected), selected, n_layers, n_heads, rng)
        heads = draws[int(condition[len("ablate_random_d"):])]
        return heads, heads, []
    if condition in ("forced_match", "forced_on_error"):
        return selected, [], selected
    raise ValueError(f"unknown condition {condition!r}; known: {CONDITIONS}")


def trace_interventions(model, programs, selected, conditions=CONDITIONS, tokenizer=None,
                        batch_size=128, window=None, model_pct="", model_seed="",
                        random_seed=None, n_random=3):
    """Exact match of complete greedy traces under each condition: one row per (condition,
    program) with the columns of followup_t2's t2_pct*_seed*_*.csv (COLUMNS).

    selected: the copy heads [(layer, head), ...]. random_seed: the parts hashed into the seed
    of the random draws (default ("t2", model_pct, model_seed), as followup_t2). Programs are
    decoded longest reference first in batches of batch_size, as followup_t2.

    Example:
        table = trace_interventions(model, load_programs(path, start=5120), [(9, 15), (9, 12)])
        table.groupby("condition").correct.mean()
    """
    from ...models.hooks import head_counts
    n_layers, n_heads = head_counts(model)
    random_seed = random_seed or ("t2", model_pct, model_seed)
    order = sorted(range(len(programs)), key=lambda i: len(programs[i]["ref_toks"]),
                   reverse=True)
    tables = []
    for condition in conditions:
        heads, ablate, force = condition_heads(condition, selected, n_layers, n_heads,
                                               random_seed, n_random)
        out = []
        for b in range(0, len(order), batch_size):
            batch = [programs[i] for i in order[b:b + batch_size]]
            G, n_forced = generate_traces(model, batch, tokenizer, ablate, force,
                                          condition == "forced_on_error", window)
            for r, g, nf in zip(batch, G, n_forced):
                out.append({"idx": r["idx"], "n_forced": nf,
                            **score_trace(g, r["ref_toks"], tokenizer)})
        df = pd.DataFrame(out).sort_values("idx")
        df.insert(0, "heads", format_heads(heads))
        df.insert(0, "condition", condition)
        df.insert(0, "model_seed", model_seed)
        df.insert(0, "model_pct", model_pct)
        tables.append(df[COLUMNS])
    return pd.concat(tables, ignore_index=True)


def load_checkpoint(path):
    """A TinyTracer from Aziz's training checkpoints ({"model": state dict, "config": {...}},
    as followup_t2 load_model), or any path methods.load_model accepts.

    Example:
        model = load_checkpoint("run_stage1_pct1_seed2345/checkpoints/shard023.pt")
    """
    from ...models.tinytracer import TinyTracer, TinyTracerConfig
    from . import load_model
    path = str(path)
    if path.endswith((".pt", ".pth")):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "model" in ck:
            cfg = ck.get("config", {}) or {}
            state = {k.replace("_orig_mod.", "").replace("module.", ""): v
                     for k, v in ck["model"].items()}
            config = TinyTracerConfig(
                vocab_size=cfg.get("vocab_size", state["token_embedding_table.weight"].shape[0]),
                n_layer=cfg.get("n_layer", 12), n_head=cfg.get("n_head", 16),
                n_embd=cfg.get("n_embd", 384), block_size=cfg.get("block_size", 512),
                position="alibi", proj_bias="blocks.0.sa.c_proj.bias" in state)
            model = TinyTracer(config)
            model.load_state_dict(state, strict=True)
            return model.eval()
    return load_model(path)[0].eval()


def run_trace_interventions(checkpoint_path, test_file, heads=None, copy_summary=None, pct="",
                            seed="", conditions=CONDITIONS, start=5120, end=10240,
                            batch_size=128, k=3, n_random=3, out_dir=None, device="cpu"):
    """One call, with followup_t2's CLI defaults (rows 5120..10239, batch 128, top-3 heads,
    3 random draws seeded by crc32("t2|pct|seed"), window = block_size). Heads come from
    `heads` ("L9H15 L9H12 L9H13" or a list) or from `copy_summary` with pct and seed (strings
    as on their command line: pct "0.5", seed "2345"). With out_dir, writes one CSV per condition
    named as their: t2_pct{pct}_seed{seed}_{condition}.csv. Returns the full DataFrame.

    Example:
        table = run_trace_interventions(ckpt, "10240_snippets_test_OOD.txt", pct="1",
                                        seed="2345", copy_summary="copy_summary_all.csv")
    """
    model = load_checkpoint(checkpoint_path).to(device)
    if heads is None:
        heads = selected_heads(copy_summary, pct, seed, k)
    heads = parse_heads(heads)[:k] if isinstance(heads, str) else [tuple(h) for h in heads][:k]
    programs = load_programs(test_file, start=start, end=end)
    table = trace_interventions(model, programs, heads, conditions, batch_size=batch_size,
                                model_pct=pct, model_seed=seed, n_random=n_random)
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for condition, df in table.groupby("condition", sort=False):
            df.to_csv(Path(out_dir) / f"t2_pct{pct}_seed{seed}_{condition}.csv", index=False)
    return table
