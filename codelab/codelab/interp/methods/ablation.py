"""Ablation curves: does removing the top-scored heads hurt more than removing random heads?

The idea. A score (e.g. the copy score) ranks the heads. Ablate the top k heads and measure a
task metric; do the same with random sets of k heads. If the top heads matter for the task,
their curve falls faster than the random ones. Two kinds of random control:

  unmatched       k heads drawn from all heads outside the top k
  layer_matched   as many heads per layer as the top-k set has (the same depth profile), so
                  "late heads matter more" cannot explain the gap
  same_layer_range  k heads from the layer range spanned by the top k

The controls reproduce ablation_stats.py `sample_heads` (codelab/experiments/
starcoder_paper_experiments) exactly, including its seed (numpy default_rng(1000 + k)) and its
nearest-layer fallback when a layer has too few free heads. Aziz's Fig. 4/5 scripts
(05_xai/ablate_heads.py, cumulative_ablation.py) zero the head output (`Zero`); the StarCoder
engine (ablation_engine.py) replaces it by its mean (`Mean`): pass `make_edits` to choose.

    metric = lambda edits: probe_accuracy(model, probes_b, edits)
    curve = ablation_curve(metric, ranking, ks=range(1, 16))
"""
from collections import Counter

import numpy as np
import pandas as pd

from ..edits import Mean, Zero
from ..readouts import probe_accuracy
from . import load_model, make_probes


def zero_heads(heads):
    """Edits that zero each head's output (Aziz's ablate_heads.py `forward_last_ablated`).

    Example:
        run(model, ids, edits=zero_heads([(1, 0), (3, 2)]))
    """
    return [Zero(f"L{l}.attn.head{h}.output") for l, h in heads]


def mean_heads(model, reference):
    """A make_edits function replacing each head's output by its mean on `reference`
    (ablation_engine.py hook mode 'mean').

    Example:
        curve = ablation_curve(metric, ranking, make_edits=mean_heads(model, [ids_a]))
    """
    cache = {}

    def make(heads):
        for l, h in heads:
            if (l, h) not in cache:
                cache[(l, h)] = Mean(f"L{l}.attn.head{h}.output", model=model, reference=reference)
        return [cache[(l, h)] for l, h in heads]
    return make


def random_heads(ranking, k, mode="unmatched", n=10, seed=None):
    """n random sets of k heads disjoint from ranking[:k] (ranking = every head, best first).
    Returns (draws, fallbacks): fallbacks lists the picks taken from a neighbouring layer.
    Same algorithm and random stream as ablation_stats.sample_heads (seed None -> 1000 + k).

    Example:
        draws, _ = random_heads(ranking, 3, "layer_matched", n=5)
    """
    top = [tuple(x[:2]) for x in ranking]
    selected, pool = set(top[:k]), top[k:]
    if len(pool) < k:
        raise ValueError("not enough unselected heads")
    rng = np.random.default_rng(1000 + k if seed is None else seed)
    draws, events = [], []
    for draw in range(n):
        if mode == "unmatched":
            draws.append([pool[i] for i in rng.choice(len(pool), size=k, replace=False)])
            continue
        free, chosen, deficits = set(pool), [], []
        if mode == "layer_matched":
            for layer, count in sorted(Counter(l for l, h in selected).items()):
                eligible = sorted(x for x in free if x[0] == layer)
                take = min(count, len(eligible))
                picks = [eligible[i] for i in rng.choice(len(eligible), size=take, replace=False)]
                chosen += picks
                free.difference_update(picks)
                deficits += [layer] * (count - take)
        elif mode == "same_layer_range":
            lo, hi = min(l for l, h in selected), max(l for l, h in selected)
            eligible = sorted(x for x in free if lo <= x[0] <= hi)
            take = min(k, len(eligible))
            picks = [eligible[i] for i in rng.choice(len(eligible), size=take, replace=False)]
            chosen += picks
            free.difference_update(picks)
            for _ in range(k - take):
                layer = min({x[0] for x in free}, key=lambda l: (min(abs(l - lo), abs(l - hi)), l))
                deficits.append(lo if abs(layer - lo) <= abs(layer - hi) else hi)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        for requested in deficits:          # a layer ran out of free heads: use the nearest one
            layer = min({x[0] for x in free}, key=lambda l: (abs(l - requested), l))
            eligible = sorted(x for x in free if x[0] == layer)
            pick = eligible[int(rng.integers(len(eligible)))]
            chosen.append(pick)
            free.remove(pick)
            events.append(dict(draw=draw, requested_layer=requested, source_layer=layer,
                               head=pick[1]))
        draws.append(chosen)
    return draws, events


def ablation_curve(metric, ranking, ks=range(1, 16), controls=("unmatched", "layer_matched"),
                   n_random=10, make_edits=zero_heads, seed=None):
    """Metric with the top-k heads ablated and with random control sets, for every k
    (cumulative: the top-k set grows one head at a time).

    metric(edits) -> float, e.g. lambda e: probe_accuracy(model, probes_b, e).
    ranking: [(layer, head, ...)] best first, covering all heads (copy_score table rows work).
    Returns rows: k, condition ("none", "top" or a control), draw, heads, metric, drop
    (metric with no edits minus this metric).

    Example:
        curve = ablation_curve(lambda e: probe_accuracy(model, pb, e), ranking, ks=[1, 3, 5])
        curve.groupby(["k", "condition"]).metric.mean()
    """
    ranking = [tuple(r[:2]) for r in ranking]
    base = metric([])
    rows = [dict(k=0, condition="none", draw=0, heads="", metric=base, drop=0.0)]
    name = lambda hs: " ".join(f"L{l}H{h}" for l, h in hs)
    for k in ks:
        top = ranking[:k]
        value = metric(make_edits(top))
        rows.append(dict(k=k, condition="top", draw=0, heads=name(top), metric=value,
                         drop=base - value))
        for mode in controls:
            draws, _ = random_heads(ranking, k, mode, n_random, seed)
            for d, heads in enumerate(draws):
                value = metric(make_edits(heads))
                rows.append(dict(k=k, condition=mode, draw=d, heads=name(heads), metric=value,
                                 drop=base - value))
    return pd.DataFrame(rows)


def run_ablation(model_path, records, ranking, tokenizer=None, kind="boundary", seed=0,
                 ks=range(1, 16), n_random=10):
    """One call: probe accuracy on half B of the records under top-k vs random zero ablation.

    Example:
        table = copy_score.run_copy_score(path, recs, tok)
        curve = run_ablation(path, recs, list(zip(table.layer, table["head"])), tok)
    """
    from ..positions import split_by_group
    model, tok = load_model(model_path)
    probes = make_probes(records, tokenizer or tok, kind)
    _, part_b = split_by_group(probes, seed)
    return ablation_curve(lambda e: probe_accuracy(model, part_b, e), ranking, ks,
                          n_random=n_random)
