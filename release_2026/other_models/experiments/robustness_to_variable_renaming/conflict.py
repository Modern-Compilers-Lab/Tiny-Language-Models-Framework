"""Conflict: what a name is worth, and which one wins when it disagrees with the structure.

The same items are scored under four namings of the local variables of a function:

  identity   the original names: they fit their context and their tokens are familiar;
  familiar   other frequent names of the training data: familiar tokens that do not fit;
  samelen    unseen names: tokens that neither fit nor are familiar;
  swapped    the names of the function exchanged among its variables: every name is familiar
             and expected in this function, but sits on a variable it does not describe.

The program is the same in all four. At a scored item the structure asks for the same
variable, the correct one. With exchanged names the name that the context expects belongs to
another variable, its twin. For the whole model, for the names alone (every variable hidden)
and for the copy heads we record whether the first choice among the variables is the correct
variable, the twin or another one; what is written; how probable the correct token and the
token of the original name are, with and without the variables.

Writes results/conflict.json and results/conflict_items.npz.
"""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import env
import numpy as np
from adapter import load_model, select_heads, source_label
from circuits import (
    Scene,
    add_view,
    familiar_mapping,
    frequent_names,
    load_recs,
    rank_copy_heads,
)
from pointer import Meter, item_queries, tokens_here

VIEWS = ("identity", "familiar", "samelen", "swapped")
CHOICES = ("correct", "twin", "other")
WRITTEN = ("correct", "twin", "other_variable", "not_a_variable")
GROUPS = ("copy_heads", "name_heads")


def exchange(names, rng):
    """Every name mapped to another one of the list (a permutation without fixed point)."""
    names = list(names)
    if len(names) < 2:
        return None
    for _ in range(64):
        shuffled = names[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(names, shuffled)):
            return dict(zip(names, shuffled))
    return dict(zip(names, names[1:] + names[:1]))


def solo_accuracy(scene, model, layout, view, part, batch):
    """For every head alone: how often most of its attention on variables is on the correct one."""
    import torch

    hits, n = np.zeros((layout.L, layout.H)), 0
    functions = scene.part(part)
    for s0 in range(0, len(functions), batch):
        chunk = functions[s0 : s0 + batch]
        ids, mask = scene.inputs(view, chunk)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        attention = torch.stack(out.attentions, 1).float()
        for j, f in enumerate(chunk):
            for x in item_queries(scene, view, [(f, oi) for oi in scene.items[f]]):
                row = attention[j, :, :, x["q"], :]
                mass = torch.stack([row[:, :, c["first"]].sum(-1) for c in x["cands"]])
                hits += (mass.argmax(0) == x["gold_c"]).cpu().numpy()
                n += 1
    return hits / max(n, 1)


def kind_of(choice, gold, twin):
    return 0 if choice == gold else 1 if choice == twin else 2


def written_kind(pred, gold_token, tokens, twin):
    """0 the correct variable, 1 the twin, 2 another variable, 3 not a variable."""
    if pred == gold_token:
        return 0
    if twin >= 0 and tokens[twin] is not None and pred == tokens[twin]:
        return 1
    return 2 if pred in {t for t in tokens if t is not None} else 3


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
    mappings = {}

    def mapper(rec, rng):
        mapping = exchange(rec["names"], rng)
        mappings[rec["src"]] = mapping
        return mapping

    pool = frequent_names(env.GUARD.lexicon, a.id_pool)
    lost = dict(
        swapped=add_view("swapped", mapper, texts, occs, orig, recs, W, DM, a.rename_seed),
        familiar=add_view(
            "familiar",
            lambda rec, rng: familiar_mapping(rec, pool, rng),
            texts,
            occs,
            orig,
            recs,
            W,
            DM,
            a.rename_seed,
        ),
    )
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    copy_heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    solo = solo_accuracy(scene, model, layout, "identity", "A", a.batch)
    order = np.argsort(-solo.ravel())[: a.qk_heads]
    name_heads = [(int(i) // layout.H, int(i) % layout.H) for i in order]
    print("copy heads %s; heads best with the original names (half A) %s" % (copy_heads, name_heads), flush=True)
    meter = Meter(scene, model, layout, tok, copy_heads, [a.qk_heads], dev)
    groups = dict(copy_heads=copy_heads, name_heads=name_heads)

    rows = {view: [] for view in VIEWS}
    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        for view in VIEWS:
            queries = item_queries(scene, view, chunk)
            for x in queries:
                text = scene.texts[view][x["f"]]
                # The last name is the one the original code has here.
                names = [c["name"] for c in x["cands"]] + [scene.name("identity", x["f"], x["oi"])]
                toks = tokens_here(tok, text, x["x"], names)
                x["expected"] = toks.pop()
                x["toks"] = toks
                x["toks"][x["gold_c"]] = x["gold"]
            run = meter.plain(view, queries)
            hid = meter.hidden(run, meter.positions(run, queries, "all"))
            att, _, logit, hid_logit = meter.candidates(run, queries, hid)
            logp = torch.log_softmax(run.logits, -1)
            hid_logp = torch.log_softmax(hid, -1)
            pred = run.logits.argmax(-1).tolist()
            hid_pred = hid.argmax(-1).tolist()
            for j, x in enumerate(queries):
                f = x["f"]
                keys = [c["key"] for c in x["cands"]]
                gold = x["gold_c"]
                # The twin wears, in the swapped view, the original name of the correct variable.
                inverse = {new: old for old, new in mappings[orig[f]].items()}
                twin_key = inverse[keys[gold]]
                twin = keys.index(twin_key) if twin_key in keys else -1
                toks = x["toks"]
                usable = torch.tensor(
                    [t is not None and (c == gold or t != x["gold"]) for c, t in enumerate(toks)],
                    device=run.ids.device,
                )
                minus = torch.full((), float("-inf"), device=run.ids.device)
                among = int(torch.where(usable, logit[j], minus).argmax())
                names_alone = int(torch.where(usable, hid_logit[j], minus).argmax())
                distinct = torch.tensor(sorted({t for t in toks if t is not None}), device=run.ids.device)
                expected = x["expected"]
                # A name that is written nowhere among the candidates: the model can only know
                # it from the context.
                absent = expected is not None and expected not in {t for t in toks if t is not None}
                row = dict(
                    fn=f,
                    occ=x["oi"],
                    n_cand=len(keys),
                    has_twin=twin >= 0,
                    right=pred[j] == x["gold"],
                    written=written_kind(pred[j], x["gold"], toks, twin),
                    among=kind_of(among, gold, twin),
                    names_alone=kind_of(names_alone, gold, twin),
                    logp=float(logp[j, x["gold"]]),
                    prior_logp=float(hid_logp[j, x["gold"]]),
                    p_variables=float(logp[j, distinct].exp().sum()),
                    prior_p_variables=float(hid_logp[j, distinct].exp().sum()),
                    prior_written=written_kind(hid_pred[j], x["gold"], toks, twin),
                    expected_absent=bool(absent),
                    writes_expected=bool(absent and pred[j] == expected),
                    prior_writes_expected=bool(absent and hid_pred[j] == expected),
                    expected_logp=float(logp[j, expected]) if absent else float("nan"),
                    prior_expected_logp=float(hid_logp[j, expected]) if absent else float("nan"),
                )
                for name, heads in groups.items():
                    score = sum(att[j][:, l, h] for l, h in heads)
                    total = float(score.sum())
                    row[name] = kind_of(int(score.argmax()), gold, twin)
                    row[name + "_share_correct"] = float(score[gold]) / total if total > 0 else 0.0
                    row[name + "_share_twin"] = float(score[twin]) / total if total > 0 and twin >= 0 else 0.0
                rows[view].append(row)
            del run
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    arrays = {}
    for view in VIEWS:
        for key in rows[view][0]:
            arrays[view + "." + key] = np.array([r[key] for r in rows[view]])
    folder = Path(os.environ["RENAMING_WORK"]) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "conflict_items.npz", **arrays)
    summary = summarize(arrays)
    for view in VIEWS:
        s = summary["all"][view]
        print(
            "%-9s right %.3f | among the variables %.3f | names alone %.3f | copy heads %.3f | "
            "not a variable %.3f | log p of the token without the variables %.2f"
            % (
                view,
                s["accuracy"],
                s["among"]["correct"],
                s["names_alone"]["correct"],
                s["copy_heads"]["correct"],
                s["writes"]["not_a_variable"],
                s["prior_logp"],
            ),
            flush=True,
        )
    s = summary["with_twin"]
    print(
        "items with a twin: %d; twin chosen among the variables: %.3f exchanged, %.3f original; "
        "by the copy heads: %.3f, %.3f"
        % (
            s["n"],
            s["swapped"]["among"]["twin"],
            s["identity"]["among"]["twin"],
            s["swapped"]["copy_heads"]["twin"],
            s["identity"]["copy_heads"]["twin"],
        ),
        flush=True,
    )
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        bos=bool(getattr(a, "bos", False)),
        views=list(VIEWS),
        id_pool=len(pool),
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_view=lost,
        n_selection_queries=n_selection,
        n_occurrences_splitB=len(occurrences),
        copy_heads=["L%d.H%d" % h for h in copy_heads],
        name_heads=["L%d.H%d" % h for h in name_heads],
        summary=summary,
        items_file="conflict_items.npz",
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def summarize(z):
    """Per naming: shares of first choices and of what is written, on all items and on those
    with a twin among the candidates."""
    views = [v for v in VIEWS if v + ".right" in z]

    def mean(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(values.mean()) if len(values) else None

    def shares(values, names):
        return {name: float((values == i).mean()) if len(values) else None for i, name in enumerate(names)}

    def block(mask):
        out = dict(n=int(mask.sum()))
        for view in views:
            g = lambda key: z[view + "." + key][mask]  # noqa: E731
            cell = dict(
                accuracy=mean(g("right")),
                writes=shares(g("written"), WRITTEN),
                among=shares(g("among"), CHOICES),
                names_alone=shares(g("names_alone"), CHOICES),
            )
            for key in GROUPS:
                cell[key] = shares(g(key), CHOICES)
                cell[key]["share_correct"] = mean(g(key + "_share_correct"))
                cell[key]["share_twin"] = mean(g(key + "_share_twin"))
            if view + ".logp" in z:
                absent = g("expected_absent").astype(bool)
                cell.update(
                    logp=mean(g("logp")),
                    prior_logp=mean(g("prior_logp")),
                    p_variables=mean(g("p_variables")),
                    prior_p_variables=mean(g("prior_p_variables")),
                    prior_writes=shares(g("prior_written"), WRITTEN),
                    expected_absent=mean(absent),
                    # Among the items whose original name is written nowhere before.
                    writes_expected=mean(g("writes_expected")[absent]),
                    prior_writes_expected=mean(g("prior_writes_expected")[absent]),
                    expected_logp=mean(g("expected_logp")[absent]),
                    prior_expected_logp=mean(g("prior_expected_logp")[absent]),
                    logp_where_expected_absent=mean(g("logp")[absent]),
                    prior_logp_where_expected_absent=mean(g("prior_logp")[absent]),
                )
            out[view] = cell
        return out

    has_twin = z["swapped.has_twin"].astype(bool)
    return dict(
        all=block(np.ones(len(has_twin), bool)),
        with_twin=block(has_twin),
        chance=float((1 / z["swapped.n_cand"]).mean()),
        chance_with_twin=float((1 / z["swapped.n_cand"][has_twin]).mean()) if has_twin.any() else None,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="conflict")


if __name__ == "__main__":
    sys.exit(main())
