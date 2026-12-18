"""Alias: the model never reads, and never has to start, an unfamiliar name.

A wrapper around a model replaces the local variables of the code by aliases that it chooses
from the structure of the code alone, lets the model predict, and maps the aliases back to the
real names. Because the aliases do not depend on the names they replace, the prediction is the
same whatever those names are: the accuracy measured here is the accuracy for any unseen
names. The module scores, on the items of the other experiments, several ways of choosing the
aliases next to the original names and to unseen names read as they are:

  generic   distinct names drawn from the most frequent training names that are one token,
            the same token after a space and after a bracket;
  role      a frequent training name of the same role (how the variable is first bound), as
            in rolematch.py; needs --roles;
  letters   single letters in order of first appearance;
  slots     reference tokens (slots.py) in order of first appearance; only for a model whose
            tokenizer has them;
  fitK      the name that the model itself expects for the variable: with every variable
            hidden, the generic name or letter that is most probable at the first K places
            where the variable is written (K = 1: where it is introduced). Only asked for
            explicitly (--alias-views). An alias chosen from K places is known only after the
            K-th; the summary also gives every view on the items for which all the aliases in
            sight were already known ("on_known_fitK"), where the wrapper could really have
            used them.

Writes results/alias.json and results/alias_items.npz.
"""

import os
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import env
import numpy as np
import slots as S
from adapter import load_model, select_heads, source_label
from circuits import Scene, add_view, frequent_names, load_recs, rank_copy_heads, reserved_names
from conflict import written_kind
from pointer import Meter, hiding_mask, item_queries, tokens_here

BASE = ("identity", "samelen")
WRITTEN = ("correct", "twin", "other_variable", "not_a_variable")
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def one_stable_token(tok, name):
    """The name is one token, and the same one after a space: either one token that carries
    the space, or the same token after a separate space token."""
    bare = tok(name, add_special_tokens=False)["input_ids"]
    spaced = tok(" " + name, add_special_tokens=False)["input_ids"]
    if len(bare) != 1 or tok.decode(bare) != name:
        return False
    if len(spaced) == 1:
        return tok.decode(spaced) == " " + name
    return len(spaced) == 2 and spaced[1] == bare[0] and tok.decode(spaced[:1]) == " "


def generic_pool(lexicon, tok, size):
    """The most frequent variable names of the training data that are one stable token."""
    out = []
    for name in frequent_names(lexicon, 3000):
        if one_stable_token(tok, name):
            out.append(name)
            if len(out) == size:
                break
    return out


def first_appearance(rec, DM):
    """The local variables of a function in the order in which they first appear."""
    order = []
    for _, _, key in DM.occurrences(rec["src"], rec["src"], rec["names"]):
        if key not in order:
            order.append(key)
    return order + [n for n in rec["names"] if n not in order]


def generic_mapping(rec, pool, rng):
    """Distinct aliases from the pool, absent from the function; None when too few are free."""
    taken = reserved_names(rec)
    free = [n for n in pool if n not in taken]
    if len(free) < len(rec["names"]):
        return None
    return dict(zip(rec["names"], rng.sample(free, len(rec["names"]))))


def letter_mapping(rec, order):
    """a, b, c, ... in order of first appearance, then aa, ab, ...; letters that the function
    already uses are skipped."""
    taken = reserved_names(rec)
    names = list(LETTERS) + [a + b for a in LETTERS for b in LETTERS]
    free = [n for n in names if n not in taken]
    if len(free) < len(order):
        return None
    return dict(zip(order, free))


def name_priors(scene, model, tok, view, candidates, places, batch):
    """For every function and variable: the log-probability of every candidate alias at each
    of the first `places` occurrences of the variable, with every variable hidden (None where
    the occurrence has no clean first token). {function: {variable: [row or None, ...]}}"""
    import torch

    spaced = torch.tensor([tok(" " + c, add_special_tokens=False)["input_ids"][-1] for c in candidates])
    bare = torch.tensor([tok(c, add_special_tokens=False)["input_ids"][0] for c in candidates])
    dtype = next(model.parameters()).dtype
    out = {}
    for s0 in range(0, len(scene.order), batch):
        chunk = scene.order[s0 : s0 + batch]
        ids, _ = scene.inputs(view, chunk)
        hide = torch.zeros_like(ids, dtype=torch.bool)
        for j, f in enumerate(chunk):
            for o in scene.lay[view][f]:
                hide[j, o["cover"]] = True
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=hiding_mask(hide, dtype)).logits.float()
        for j, f in enumerate(chunk):
            lay, seen = scene.lay[view][f], {}
            for oi, (_, _, key) in enumerate(scene.occs[f][view]):
                rows = seen.setdefault(key, [])
                if len(rows) >= places:
                    continue
                cover = lay[oi]["cover"]
                if not cover or cover[0] < 1 or not lay[oi]["name_ok"]:
                    rows.append(None)
                    continue
                first = tok.decode([scene.ids[view][f][cover[0]]])
                column = (spaced if first.startswith(" ") else bare).to(logits.device)
                rows.append(torch.log_softmax(logits[j, cover[0] - 1], -1)[column].cpu())
            out[f] = seen
    return out


def fitted_mapping(rec, order, priors, candidates, places):
    """For each variable, in order of first appearance, the free candidate that the model
    expects most at its first `places` occurrences; the first free candidate when the model
    was not asked (None when no candidate is left)."""
    import torch

    taken = reserved_names(rec)
    mapping = {}
    for name in order:
        rows = [r for r in (priors.get(name) or [])[:places] if r is not None]
        ranking = torch.stack(rows).sum(0).argsort(descending=True).tolist() if rows else range(len(candidates))
        choice = next((candidates[i] for i in ranking if candidates[i] not in taken), None)
        if choice is None:
            return None
        mapping[name] = choice
        taken.add(choice)
    return mapping


def known_before(spans, places):
    """For every occurrence of a function: True when the alias of every variable written
    before it was already fixed, that is, when that variable had been written `places` times
    (or as often as it ever is) before the occurrence."""
    where = {}
    for oi, (_, _, key) in enumerate(spans):
        where.setdefault(key, []).append(oi)
    first = {key: idx[0] for key, idx in where.items()}
    ready = {key: idx[min(places, len(idx)) - 1] for key, idx in where.items()}
    return [all(ready[k] < oi for k in first if first[k] < oi) for oi in range(len(spans))]


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to choose the generic names")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    pool = generic_pool(env.GUARD.lexicon, tok, a.alias_pool)
    orders = {}

    def order_of(rec):
        if rec["src"] not in orders:
            orders[rec["src"]] = first_appearance(rec, DM)
        return orders[rec["src"]]

    mappers = dict(
        generic=lambda rec, rng: generic_mapping(rec, pool, rng),
        letters=lambda rec, rng: letter_mapping(rec, order_of(rec)),
    )
    stats = Counter()
    if getattr(a, "roles", None):
        import roles as R
        from rolematch import role_mapping

        table = R.load(a.roles)
        mappers["role"] = lambda rec, rng: role_mapping(rec, table, rng, stats)
    if S.slot_ids(tok) is not None:
        mappers["slots"] = lambda rec, rng: S.slot_mapping(order_of(rec))
    fits = {}
    if getattr(a, "alias_views", None):
        wanted = [v for v in a.alias_views.split(",") if v]
        fits = {v: int(v[3:]) for v in wanted if v.startswith("fit") and v[3:].isdigit() and int(v[3:]) > 0}
        missing = [v for v in wanted if v not in mappers and v not in fits]
        if missing:
            raise ValueError(
                "alias views not available for this model and these options: %s" % ", ".join(missing)
            )
        chosen = {v: mappers[v] for v in wanted if v in mappers}
        if fits:
            chosen.setdefault("letters", mappers["letters"])
        mappers = chosen
    lost = {
        name: add_view(name, mapper, texts, occs, orig, recs, W, DM, a.rename_seed)
        for name, mapper in mappers.items()
    }
    t0 = time.time()
    if fits:
        # The model is asked once, with the letters as names and every variable hidden.
        candidates = [c for c in dict.fromkeys(list(LETTERS) + pool) if one_stable_token(tok, c)]
        first = Scene(tok, DM, texts, occs, sorted(occs), ("identity", "letters"), a, dev)
        priors = name_priors(first, model, tok, "letters", candidates, max(fits.values()), a.batch)
        by_source = {orig[f]: priors.get(f, {}) for f in occs}
        for name, places in fits.items():
            lost[name] = add_view(
                name,
                lambda rec, rng, places=places: fitted_mapping(
                    rec, order_of(rec), by_source[rec["src"]], candidates, places
                ),
                texts, occs, orig, recs, W, DM, a.rename_seed,
            )
        del first
    views = BASE + tuple(mappers) + tuple(fits)
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, views, a, dev)
    known = {
        name: {f: known_before(scene.occs[f]["identity"], places) for f in scene.order}
        for name, places in fits.items()
    }
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    copy_heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    print("views %s; generic pool of %d names: %s ..." % (list(views), len(pool), pool[:12]), flush=True)
    meter = Meter(scene, model, layout, tok, copy_heads, [a.qk_heads], dev)

    rows = {view: [] for view in views}
    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        for view in views:
            queries = item_queries(scene, view, chunk)
            for x in queries:
                text = scene.texts[view][x["f"]]
                x["toks"] = tokens_here(tok, text, x["x"], [c["name"] for c in x["cands"]])
                x["toks"][x["gold_c"]] = x["gold"]
            run = meter.plain(view, queries)
            hid = meter.hidden(run, meter.positions(run, queries, "all"))
            att, _, logit, _ = meter.candidates(run, queries, hid)
            logp = torch.log_softmax(run.logits, -1)
            hid_logp = torch.log_softmax(hid, -1)
            pred = run.logits.argmax(-1).tolist()
            for j, x in enumerate(queries):
                gold, toks = x["gold_c"], x["toks"]
                usable = torch.tensor(
                    [t is not None and (c == gold or t != x["gold"]) for c, t in enumerate(toks)],
                    device=run.ids.device,
                )
                minus = torch.full((), float("-inf"), device=run.ids.device)
                distinct = torch.tensor(sorted({t for t in toks if t is not None}), device=run.ids.device)
                score = sum(att[j][:, l, h] for l, h in copy_heads)
                rows[view].append(
                    dict(
                        fn=x["f"],
                        occ=x["oi"],
                        n_cand=len(toks),
                        right=pred[j] == x["gold"],
                        written=written_kind(pred[j], x["gold"], toks, -1),
                        among=int(torch.where(usable, logit[j], minus).argmax()) == gold,
                        heads=int(score.argmax()) == gold,
                        logp=float(logp[j, x["gold"]]),
                        prior_logp=float(hid_logp[j, x["gold"]]),
                        p_variables=float(logp[j, distinct].exp().sum()),
                    )
                )
            del run
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    arrays = {}
    for view in views:
        for key in rows[view][0]:
            arrays[view + "." + key] = np.array([r[key] for r in rows[view]])
    for name in fits:
        arrays["known." + name] = np.array([known[name][f][oi] for f, oi in occurrences])
    folder = Path(os.environ["RENAMING_WORK"]) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "alias_items.npz", **arrays)
    summary = summarize(arrays, views)
    for name in fits:
        summary["on_known_" + name] = summarize(arrays, views, arrays["known." + name])
        print(
            "items where the aliases of %s were already known: %d of %d; right: %s"
            % (name, int(arrays["known." + name].sum()), len(occurrences),
               ", ".join("%s %.3f" % (v, summary["on_known_" + name][v]["accuracy"]) for v in views)),
            flush=True,
        )
    for view in views:
        s = summary[view]
        kept = "undefined" if s["retention"] is None else "%.3f" % s["retention"]
        print(
            "%-9s right %.3f (retention %s) | among the variables %.3f | copy heads %.3f | "
            "not a variable %.3f | log p without the variables %.2f"
            % (view, s["accuracy"], kept, s["among"], s["heads"], s["writes"]["not_a_variable"],
               s["prior_logp"]),
            flush=True,
        )
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        bos=bool(getattr(a, "bos", False)),
        views=list(views),
        generic_pool=pool,
        role_levels=dict(stats),
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_view=lost,
        n_selection_queries=n_selection,
        n_occurrences_splitB=len(occurrences),
        copy_heads=["L%d.H%d" % h for h in copy_heads],
        summary=summary,
        items_file="alias_items.npz",
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def summarize(z, views, mask=None):
    """Per view: accuracy, retention of the items that are right with the original names, the
    choice among the variables, the heads' first choice and what is written; on the items of
    `mask` when one is given."""
    mask = np.ones(len(z["identity.right"]), bool) if mask is None else np.asarray(mask, bool)
    base = z["identity.right"].astype(bool)[mask]
    out = {}
    for view in views:
        g = lambda key: z[view + "." + key][mask]  # noqa: E731
        right = g("right").astype(bool)
        written = g("written")
        if not len(right):
            out[view] = dict(n=0)
            continue
        out[view] = dict(
            n=int(len(right)),
            accuracy=float(right.mean()),
            retention=float(right[base].mean()) if base.any() else None,
            among=float(g("among").mean()),
            heads=float(g("heads").mean()),
            writes={name: float((written == i).mean()) for i, name in enumerate(WRITTEN) if name != "twin"},
            logp=float(g("logp").mean()),
            prior_logp=float(g("prior_logp").mean()),
            p_variables=float(g("p_variables").mean()),
        )
    return out


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="alias")


if __name__ == "__main__":
    sys.exit(main())
