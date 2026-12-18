"""Continuation: when the first token of a name is written, do the heads find it?

Before the first token of a name nothing of the name is written, and a head can only guess
which variable comes next. One token later the name has begun: a head can look for the
earlier occurrences of that first token and attend to the token that follows each of them.
This module measures both positions on the same items, the uses of a variable whose name has
at least two tokens:

  first token    query: the token before the name; a candidate is a variable written earlier,
                 its positions are the first tokens of its occurrences;
  second token   query: the first token of the name; a candidate is a variable with an earlier
                 occurrence of at least two tokens, its positions are their second tokens.

For both, and for the three heads that do each best (ranked on half A with unseen names), we
record on half B: the attention of the best head on the correct variable (the paper's copy
score), the share of the heads' attention on the correct variable among the candidates, their
first choice, and whether the model writes the right token.

Writes results/continuation.json, and results/continuation_items.npz with one record per item
and place (keys view.place.field), including the number of variables written before the name.
"""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import env
import numpy as np
from adapter import load_model, select_heads, source_label
from circuits import Scene, add_view, familiar_mapping, frequent_names, load_recs
from pointer import gather_candidates

VIEWS = ("identity", "familiar", "samelen")
PLACES = ("first", "second")


def queries(scene, view, f, oi):
    """The two queries of one item, or None when its name or no earlier occurrence of its
    variable has two tokens. Each query: position, correct next token, positions of every
    candidate, index of the correct candidate."""
    cover = scene.cover(view, f, oi)
    if len(cover) < 2:
        return None
    own = scene.occs[f][view][oi][2]
    seconds = {}
    for j in range(oi):
        earlier = scene.lay[view][f][j]["cover"]
        if len(earlier) >= 2:
            seconds.setdefault(scene.occs[f][view][j][2], []).append(earlier[1])
    if own not in seconds:
        return None
    firsts = gather_candidates(scene, view, f, range(oi))
    ids = scene.ids[view][f]
    # Both places are grouped by the number of variables written before the name.
    return dict(
        first=dict(
            q=cover[0] - 1,
            gold=ids[cover[0]],
            cands=[c["first"] for c in firsts],
            gold_c=[c["key"] for c in firsts].index(own),
            n_first=len(firsts),
        ),
        second=dict(
            q=cover[0],
            gold=ids[cover[1]],
            cands=list(seconds.values()),
            gold_c=list(seconds).index(own),
            n_first=len(firsts),
        ),
    )


def masses(row, x):
    """Attention of every head on every candidate: [candidate, layer, head]."""
    import torch

    return torch.stack([row[:, :, positions].sum(-1) for positions in x["cands"]])


def passes(scene, model, view, functions, batch):
    """Yield (function, item, place, query, attention row [layer, head, token], prediction)."""
    import torch

    for s0 in range(0, len(functions), batch):
        chunk = functions[s0 : s0 + batch]
        ids, mask = scene.inputs(view, chunk)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        attention = torch.stack(out.attentions, 1).float()
        pred = out.logits.argmax(-1)
        for j, f in enumerate(chunk):
            for oi in scene.items[f]:
                pair = queries(scene, view, f, oi)
                if pair is None:
                    continue
                for place in PLACES:
                    x = pair[place]
                    yield f, oi, place, x, attention[j, :, :, x["q"], :], int(pred[j, x["q"]])


def rank(scene, model, layout, view, batch):
    """For each place, heads by mean attention on the correct variable, on half A."""
    total = {place: np.zeros((layout.L, layout.H)) for place in PLACES}
    n = 0
    for _, _, place, x, row, _ in passes(scene, model, view, scene.part("A"), batch):
        total[place] += row[:, :, x["cands"][x["gold_c"]]].sum(-1).cpu().numpy()
        n += place == "first"
    ranked = {}
    for place in PLACES:
        scores = total[place] / max(n, 1)
        ranked[place] = sorted(
            ((float(scores[l, h]), l, h) for l in range(layout.L) for h in range(layout.H)), reverse=True
        )
    return ranked, n


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to choose the familiar names")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    pool = frequent_names(env.GUARD.lexicon, a.id_pool)
    lost = add_view(
        "familiar", lambda rec, rng: familiar_mapping(rec, pool, rng), texts, occs, orig, recs, W, DM,
        a.rename_seed,
    )
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    groups = {}
    for place in PLACES:
        chosen = select_heads(ranked[place], a, layout)
        groups[place] = [(l, h) for _, l, h in chosen[: a.qk_heads]]
    print("heads for the first token %s, for the second token %s" % (groups["first"], groups["second"]), flush=True)

    views, arrays = {}, {}
    for view in VIEWS:
        rows = {place: [] for place in PLACES}
        for f, oi, place, x, row, pred in passes(scene, model, view, scene.part("B"), a.batch):
            mass = masses(row, x)
            cell = dict(fn=f, occ=oi, n_first=x["n_first"], n_cand=len(x["cands"]), right=pred == x["gold"])
            for name, heads in groups.items():
                score = sum(mass[:, l, h] for l, h in heads)
                total = float(score.sum())
                best = heads[0]
                cell[name + "_choice"] = int(score.argmax()) == x["gold_c"]
                cell[name + "_share"] = float(score[x["gold_c"]]) / total if total > 0 else 0.0
                cell[name + "_copy_score"] = float(mass[x["gold_c"], best[0], best[1]])
                cell[name + "_on_candidates"] = float(mass[:, best[0], best[1]].sum())
            rows[place].append(cell)
        views[view] = {place: summarize(rows[place]) for place in PLACES}
        for place in PLACES:
            for key in (rows[place][0] if rows[place] else ()):
                arrays["%s.%s.%s" % (view, place, key)] = np.array([r[key] for r in rows[place]])
        s = views[view]
        print(
            "%-9s %d items | first token: right %.3f, its heads' first choice %.3f, copy score %.3f | "
            "second token: right %.3f, its heads' first choice %.3f, copy score %.3f"
            % (
                view,
                s["first"]["n"],
                s["first"]["accuracy"],
                s["first"]["heads"]["first"]["first_choice"],
                s["first"]["heads"]["first"]["copy_score"],
                s["second"]["accuracy"],
                s["second"]["heads"]["second"]["first_choice"],
                s["second"]["heads"]["second"]["copy_score"],
            ),
            flush=True,
        )
    folder = Path(os.environ["RENAMING_WORK"]) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "continuation_items.npz", **arrays)
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        bos=bool(getattr(a, "bos", False)),
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_view=dict(familiar=lost),
        n_selection_items=n_selection,
        heads={place: ["L%d.H%d" % h for h in groups[place]] for place in PLACES},
        views=views,
        items_file="continuation_items.npz",
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def summarize(rows):
    """Means over the items of one place; heads are named by the place they were ranked for."""
    if not rows:
        return dict(n=0)
    mean = lambda key: float(np.mean([r[key] for r in rows]))  # noqa: E731
    return dict(
        n=len(rows),
        accuracy=mean("right"),
        chance=float(np.mean([1 / r["n_cand"] for r in rows])),
        candidates=mean("n_cand"),
        heads={
            name: dict(
                first_choice=mean(name + "_choice"),
                share=mean(name + "_share"),
                copy_score=mean(name + "_copy_score"),
                attention_on_candidates=mean(name + "_on_candidates"),
            )
            for name in PLACES
        },
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="continuation")


if __name__ == "__main__":
    sys.exit(main())
