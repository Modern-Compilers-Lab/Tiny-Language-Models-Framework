"""Copy score: which heads look back at the earlier occurrences of a name?

The idea. When a model re-writes a variable name it has seen before, the answer is already in
the context. A "copy head" attends from the position where the decision is made to the
positions where the earlier occurrences put the answer. For head h and probe i:

    copy score = attention mass of head h, at probe i's query, on probe i's key positions

and a head's score is the mean over probes. Which query and keys depends on the probe builder
(codelab.interp.positions):

  boundary probes (TinyPy) query = last letter of the name, keys = the token right after every
                    earlier occurrence (where '=' or '?' sat). Aziz,
                    release_2026/dry_framework_new/05_xai/copy_score.py `score_prefixes`, and
                    tiny_scale/repro/interp.py `head_scores` (cmd_analyze copy-head selection).
  name-start probes (real code) query = the token before the name, keys = the first token of
                    every earlier occurrence. codelab/experiments/starcoder_paper_experiments/
                    ablation_engine.py `Engine.ranking_means`.

Heads are RANKED on half A of the records and MEASURED on half B (split_by_group, the split of
both originals), so selection and measurement never share data.

    probes = make_probes(records, tokenizer, "boundary")
    table = copy_score(model, probes)          # one row per head, best first
    table[:4]                                  # the copy heads
"""
import numpy as np
import pandas as pd
import torch

from ...models.hooks import run
from ..edits import Capture, position_mask
from ..positions import split_by_group
from ..readouts import head_counts, probe_batches
from . import load_model, make_probes


def copy_scores(model, probes, batch_size=32, keys="keys"):
    """Array (n_probes, n_layers, n_heads): each head's attention mass at each probe's query on
    the probe's `keys` (or another list attribute, e.g. "other_keys").

    Example:
        s = copy_scores(model, probes)      # s[i, l, h]
    """
    L, H = head_counts(model)
    device = next(model.parameters()).device
    scores = np.zeros((len(probes), L, H), dtype=np.float64)
    for ids, chunk, index in probe_batches(probes, batch_size):
        rows = torch.arange(len(chunk), device=device)
        queries = torch.tensor([p.query for p in chunk], device=device)
        # keep only each row's query row of every pattern: (batch, tokens)
        caps = [Capture(f"L{l}.attn.head{h}.pattern", lambda p: p[rows, queries].float())
                for l in range(L) for h in range(H)]
        run(model, ids.to(device), edits=caps)
        on_keys = position_mask([list(getattr(p, keys)) for p in chunk], len(chunk),
                                ids.shape[1], device).float()
        mass = torch.stack([(c.values[0] * on_keys).sum(-1) for c in caps], 1)   # (B, L*H)
        scores[index] = mass.view(len(chunk), L, H).cpu().double().numpy()
    return scores


def rank_heads(mean_scores):
    """[(layer, head, score)] best first, ties broken as the originals (sorted tuples, reverse).

    Example:
        rank_heads(copy_scores(model, probes).mean(0))[:4]
    """
    L, H = mean_scores.shape
    flat = sorted(((float(mean_scores[l, h]), l, h) for l in range(L) for h in range(H)),
                  reverse=True)
    return [(l, h, s) for s, l, h in flat]


def copy_score(model, probes, seed=0, batch_size=32, views=None):
    """Copy score of every head, ranked on half A and measured on half B.

    views: optional {name: probes} aligned one to one with `probes` (e.g. the same probes in the
    original, un-renamed code): each is scored on half B with the SAME ranking, as Aziz's
    copy_top1_ID / copy_top1_OOD.
    Returns one row per head, best first: rank, layer, head, score_A, score_B[, score_B_<view>],
    n_A, n_B.

    Example:
        table = copy_score(model, ood_probes, views={"ID": id_probes})
        heads = list(zip(table.layer[:3], table["head"][:3]))
    """
    groups = sorted({p.group for p in probes})
    part_a, _ = split_by_group(probes, seed)
    groups_a = {p.group for p in part_a}
    in_a = np.array([p.group in groups_a for p in probes])
    scores = copy_scores(model, probes, batch_size)
    ranking = rank_heads(scores[in_a].mean(0))
    table = pd.DataFrame([dict(rank=r, layer=l, head=h, score_A=s,
                               score_B=float(scores[~in_a, l, h].mean()))
                          for r, (l, h, s) in enumerate(ranking)])
    for name, other in (views or {}).items():
        if len(other) != len(probes):
            raise ValueError(f"view {name!r} is not aligned with the probes")
        s = copy_scores(model, other, batch_size)[~in_a].mean(0)
        table[f"score_B_{name}"] = [float(s[l, h]) for l, h in zip(table.layer, table["head"])]
    table["n_A"], table["n_B"], table["n_records"] = int(in_a.sum()), int((~in_a).sum()), len(groups)
    return table


def run_copy_score(model_path, records, tokenizer=None, kind="boundary", seed=0, batch_size=32):
    """One call: load a model, build probes from records, return the copy-score table.

    Example:
        table = run_copy_score("runs/p80/checkpoint_1.00.pth", test_records, tinypy(2))
    """
    model, tok = load_model(model_path)
    tokenizer = tokenizer or tok
    if tokenizer is None:
        raise ValueError("pass the tokenizer (TinyTracer checkpoints: tinypy(1) or tinypy(2))")
    return copy_score(model, make_probes(records, tokenizer, kind), seed, batch_size)
