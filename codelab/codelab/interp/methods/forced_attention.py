"""Forced attention: hand the copy heads the attention row the explanation says they need.

The idea (the mirror of ablation). If renamed code fails because the copy heads do not look at
the earlier occurrence of the name, then forcing them to look there should repair the failures.
At each probe's query, the chosen heads' attention row is replaced by equal weight on the
probe's key positions, and their output is recomputed from the model's own values
(SetPattern). Nothing else changes. Conditions, for each k:

  copy_this     the top-k heads -> this name's keys (probe.keys)
  random_this   k layer-matched random heads -> the same keys
  copy_other    the top-k heads -> ANOTHER name's keys (probe.other_keys; probes that have one)

Measured on the probes: repairs (failures that become correct), breaks (correct ones that go
wrong), accuracy before and after. A self-check gives the heads their OWN rows and must leave
the logits unchanged.

Reproduces Aziz's release_2026/dry_framework_new/05_xai/force_heads.py (`forced_logits`,
`predict`, the three conditions, rescue_rate / broke_rate, the self-check; ICLR Table 5) and the
per-probe repair flags of Aziz's aziz_t1t2/followup_t1_probe_overlap.py
(repaired_matching / repaired_different / repaired_random_d*). Random heads are drawn with
ablation.random_heads("layer_matched") (the StarCoder engine's control) instead of Aziz's
salted-hash draws, which cannot be replayed. Forcing during greedy generation of whole traces
(followup_t2_trace_interventions.py) is in trace_interventions.py.

    table, per_probe = forced_attention(model, probes_b, ranking, ks=[1, 2, 3])
"""
import numpy as np
import pandas as pd
import torch

from ..edits import SetPattern
from ..readouts import probe_logits
from .ablation import random_heads
from . import load_model, make_probes


def force_edits(heads, keys="keys", weight=1.0):
    """A function batch -> edits forcing `heads` onto each probe's `keys` at its query.

    Example:
        logits = probe_logits(model, probes, force_edits([(3, 1)]))
    """
    def make(chunk):
        rows = [list(getattr(p, keys)) for p in chunk]
        queries = [[p.query] for p in chunk]
        return [SetPattern(f"L{l}.attn.head{h}.pattern", rows, weight, positions=queries)
                for l, h in heads]
    return make


def own_pattern_edits(model, heads):
    """Self-check edits: each head is 'forced' onto its own attention row at the query, which
    must leave the logits unchanged (force_heads.py self_check).

    Example:
        same = probe_logits(model, probes, own_pattern_edits(model, [(1, 2)]))
    """
    from ...models.hooks import record

    def make(chunk):
        width = max(p.query for p in chunk) + 1
        ids = torch.zeros(len(chunk), width, dtype=torch.long)
        for r, p in enumerate(chunk):
            ids[r, :p.query + 1] = torch.as_tensor(p.ids[:p.query + 1])
        pts = [f"L{l}.attn.head{h}.pattern" for l, h in heads]
        acts = record(model, ids.to(next(model.parameters()).device), pts)
        rows = torch.arange(len(chunk))
        q = torch.tensor([p.query for p in chunk])
        return [SetPattern(pt, acts[pt][rows, q], positions=[[p.query] for p in chunk])
                for pt in pts]
    return make


def forced_attention(model, probes, ranking, ks=(1, 2, 3), n_random=5, weight=1.0,
                     batch_size=32):
    """Repairs and breaks when the top-k heads (and controls) are forced onto the names.

    Returns (summary, per_probe): summary has one row per (k, condition, draw) with n_probes,
    n_fail, n_repaired, repair_rate, n_ok, n_broke, broke_rate, base_accuracy, forced_accuracy,
    selfcheck_max_logit_diff; per_probe has the base prediction and one column per condition
    with the forced prediction.

    Example:
        summary, per_probe = forced_attention(model, part_b, ranking, ks=[3])
        summary[summary.condition == "copy_this"]
    """
    ranking = [tuple(r[:2]) for r in ranking]
    answer = np.array([p.answer for p in probes])
    base_logits = probe_logits(model, probes, [], batch_size)
    base = base_logits.argmax(-1).numpy()
    fail, ok = base != answer, base == answer
    has_other = np.array([bool(p.other_keys) for p in probes])
    top = ranking[:max(ks)]
    check = probe_logits(model, probes, own_pattern_edits(model, top), batch_size)
    selfcheck = float((check - base_logits).abs().max())
    per_probe = pd.DataFrame(dict(group=[p.group for p in probes], query=[p.query for p in probes],
                                  answer=answer, base=base))
    rows = []

    def add(k, condition, draw, heads, pred, subset):
        f, o = fail & subset, ok & subset
        n_rep, n_brk = int((pred[f] == answer[f]).sum()), int((pred[o] != answer[o]).sum())
        rows.append(dict(k=k, condition=condition, draw=draw,
                         heads=" ".join(f"L{l}H{h}" for l, h in heads),
                         n_probes=int(subset.sum()), n_fail=int(f.sum()), n_repaired=n_rep,
                         repair_rate=n_rep / max(1, int(f.sum())), n_ok=int(o.sum()),
                         n_broke=n_brk, broke_rate=n_brk / max(1, int(o.sum())),
                         base_accuracy=float((base[subset] == answer[subset]).mean()),
                         forced_accuracy=float((pred[subset] == answer[subset]).mean()),
                         selfcheck_max_logit_diff=selfcheck))

    everything = np.ones(len(probes), bool)
    predict = lambda heads, keys: probe_logits(model, probes, force_edits(heads, keys, weight),
                                               batch_size).argmax(-1).numpy()
    for k in ks:
        heads = ranking[:k]
        pred = predict(heads, "keys")
        add(k, "copy_this", 0, heads, pred, everything)
        per_probe[f"copy_this_k{k}"] = pred
        pred = predict(heads, "other_keys")
        add(k, "copy_other", 0, heads, pred, has_other)
        per_probe[f"copy_other_k{k}"] = np.where(has_other, pred, -1)
        draws, _ = random_heads(ranking, k, "layer_matched", n_random)
        for d, rh in enumerate(draws):
            pred = predict(rh, "keys")
            add(k, "random_this", d, rh, pred, everything)
            per_probe[f"random_this_k{k}_d{d}"] = pred
    return pd.DataFrame(rows), per_probe


def run_forced_attention(model_path, records, ranking, tokenizer=None, kind="boundary", seed=0,
                         ks=(1, 2, 3), n_random=5):
    """One call: forced attention on half B of the records' probes.

    Example:
        summary, per_probe = run_forced_attention(path, recs, ranking, tinypy(2), ks=[3])
    """
    from ..positions import split_by_group
    model, tok = load_model(model_path)
    _, part_b = split_by_group(make_probes(records, tokenizer or tok, kind), seed)
    return forced_attention(model, part_b, ranking, ks, n_random)
