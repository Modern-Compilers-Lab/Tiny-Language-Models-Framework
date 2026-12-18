"""Routes: a structure term and a name term in the choice of a variable.

At the first token of a use of the variable a, the model scores every candidate variable v (a
local written earlier in the function) by the logit of the first token of its name, z(v). We
write z(v) = s(v) + m(n(v)):

  s   the structure term: it follows the variable, whatever the variable is called (where it
      was bound and used, how long ago, ...);
  m   the name term: it follows the string, whatever variable carries it (how well the name
      fits this place).

Exchanging the names of a and of one other candidate b, and nothing else, identifies both terms
for the pair. With D = z(a) - z(b) in the original code and in the code with the two names
exchanged,

  S = s(a) - s(b) = (D_orig + D_exch) / 2,     N = m(n(a)) - m(n(b)) = (D_orig - D_exch) / 2.

Views of the same functions:

  identity   the original names;
  samelen    unseen names of the same length (the paper's renaming): no name term to use;
  familiar   frequent training names in random roles (seen names that do not fit);
  pair1..K   the names of two locals of the function exchanged, the rest unchanged; one random
             pair per function and view;
  rand1..K   the same two locals renamed to random strings (their unseen names of the samelen
             view), the rest unchanged;
  randx1..K  the same two random strings, exchanged;
  rerand1..K, rerandx1..K  the same with a second, independent set of unseen strings: the
             agreement of two measurements with random strings is the ceiling of the tests.

rand and randx measure the structure term a second time, with names that say nothing, by the
same exchange: if s follows the variable, the two measurements agree, and the name terms of the
random strings cancel. For every pair view the decision is also scored on the original code with
the earlier occurrences of the two exchanged variables hidden from attention: what the code,
with the names of all the other variables, expects of each of the two strings.

A string that no variable carries here has no structure term, so its logit is its name term
alone. For every random view we therefore also record, without another pass, the logits of the
original names' first tokens (absent from that code, where a and b carry random strings), and
the logits of the view's random strings in the original code (where they are absent): the name
term of each string of the pair measured where it is not a variable, in a model that attends to
and copies as usual.

For every item and view we record the logit of every candidate's first token; the same with
every variable hidden from attention (the context alone); the attention of the copy heads on
each candidate; whether the most likely token is the right one; the candidates' logits when the
attention of the k best copy heads at the decision is spread evenly over the candidates (what the
heads copy is kept, their preference among the variables removed); and, for every one of these
passes, the scale by which the final normalisation divides the stream at the decision. Logits
times that scale (minus the token's constant offset) are sums of the components' contributions,
so two passes can be compared in the same units (routes_analysis.py, "raw" units).

Writes results/routes.json and results/routes_items.npz; routes_analysis.py reads them.
"""

import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import env
import numpy as np
import routes_analysis as RA
from adapter import load_model, select_heads, source_label
from circuits import Scene, add_view, familiar_mapping, forcing, frequent_names, load_recs, rank_copy_heads
from pointer import Meter, hiding_mask, item_queries, tokens_here

BASE_VIEWS = ("identity", "samelen", "familiar")


def pair_views(count):
    return tuple("pair%d" % (k + 1) for k in range(count))


def random_views(count, prefix="rand"):
    """rand1, randx1, rand2, randx2, ...: the pair of each pair view with random strings
    (prefix "rerand": a second, independent set of random strings)."""
    return tuple(v for k in range(count) for v in ("%s%d" % (prefix, k + 1), "%sx%d" % (prefix, k + 1)))


def swap_mapping(rec, rng, store):
    """The names of two locals exchanged; no change (an empty map) with fewer than two."""
    names = list(rec["names"])
    if len(names) < 2:
        store[rec["src"]] = None
        return {}
    a, b = rng.sample(names, 2)
    store[rec["src"]] = (a, b)
    return {a: b, b: a}


def unseen_names(texts, occs):
    """For every function, the name each local has in the samelen view."""
    out = {}
    for f in occs:
        names = {}
        for x, y, key in occs[f].get("samelen", ()):
            names.setdefault(key, texts["samelen"][f][x:y])
        out[f] = names
    return out


def random_pair_mapping(rec, pair, unseen, swap, store):
    """The two locals of `pair` renamed to their unseen names, exchanged when `swap`; the rest
    unchanged. The pair is recorded, or None when it cannot be renamed."""
    if pair is None or not unseen or pair[0] not in unseen or pair[1] not in unseen:
        store[rec["src"]] = None
        return {}
    a, b = pair
    store[rec["src"]] = pair
    ra, rb = unseen[a], unseen[b]
    return {a: rb, b: ra} if swap else {a: ra, b: rb}


def fresh_pair_mapping(rec, rng, pair, avoid, swap, store, drawn):
    """The two locals of `pair` renamed to a second set of unseen strings of the same length
    (drawn once, for the unexchanged view, then reused exchanged)."""
    from circuits import WORD

    src = rec["src"]
    if pair is None:
        store[src] = None
        return {}
    a, b = pair
    if not swap:
        taken = set(WORD.findall(src)) | set(avoid or {})
        names = {}
        for v in (a, b):
            new = None
            for _ in range(64):
                candidate = env.GUARD.draw(rng, len(v))
                if candidate not in taken:
                    new = candidate
                    break
            if new is None:
                store[src] = drawn[src] = None
                return {}
            names[v] = new
            taken.add(new)
        drawn[src] = names
    names = drawn.get(src)
    if names is None:
        store[src] = None
        return {}
    store[src] = pair
    return {a: names[b], b: names[a]} if swap else {a: names[a], b: names[b]}


def partner_of(keys, gold_c, pair):
    """Index among the candidates of the other variable of the exchanged pair, or -1 when the
    item's variable is not in the pair or the other one was not written before."""
    if pair is None or keys[gold_c] not in pair:
        return -1
    a, b = pair
    other = b if keys[gold_c] == a else a
    return keys.index(other) if other in keys else -1


@contextmanager
def final_stream(layout, out):
    """Record the input of the final normalisation (the residual stream) of the next pass."""

    def hook(mod, args):
        out["resid"] = args[0].detach()

    handle = layout.final_norm.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def plain_pass(scene, model, layout, view, queries):
    """One forward pass: the attention rows, the logits and the final stream at each decision."""
    import torch

    ids, mask = scene.inputs(view, [x["f"] for x in queries])
    bidx = torch.arange(len(queries), device=ids.device)
    q = torch.tensor([x["q"] for x in queries], device=ids.device)
    out = {}
    with final_stream(layout, out), torch.no_grad():
        result = model(input_ids=ids, attention_mask=mask, output_attentions=True)
    att = torch.stack([w[bidx, :, q, :] for w in result.attentions], 1).float()
    return SimpleNamespace(ids=ids, mask=mask, bidx=bidx, q=q, att=att, logits=result.logits[bidx, q].float(),
                           resid=out["resid"][bidx, q].float())


def hidden_pass(model, layout, run, hide, dtype):
    """Logits and final stream at the decisions when the positions in `hide` are invisible."""
    import torch

    out = {}
    with final_stream(layout, out), torch.no_grad():
        logits = model(input_ids=run.ids, attention_mask=hiding_mask(hide, dtype)).logits
    return logits[run.bidx, run.q].float(), out["resid"][run.bidx, run.q].float()


def forced_pass(model, layout, run, rows):
    """Logits and final stream when the given heads use the given attention rows at the decision."""
    import torch

    out = {}
    with forcing(layout, rows, run.q), final_stream(layout, out), torch.no_grad():
        logits = model(input_ids=run.ids, attention_mask=run.mask).logits
    return logits[run.bidx, run.q].float(), out["resid"][run.bidx, run.q].float()


def candidate_scores(run, queries, copy_heads):
    """Per item: the copy heads' attention on each candidate's first tokens, and each
    candidate's logit (NaN without a clean first token)."""
    import torch

    att_out, logit_out = [], []
    for j, x in enumerate(queries):
        rows = torch.stack([run.att[j, l, h] for l, h in copy_heads]).sum(0)
        att_out.append(torch.stack([rows[c["first"]].sum() for c in x["cands"]]))
        logit_out.append(pick(run.logits[j], x["toks"]))
    return att_out, logit_out


def pick(logits, toks):
    """The logits of the given tokens, NaN where a token is None."""
    import torch

    valid = torch.tensor([t is not None for t in toks], device=logits.device)
    tt = torch.tensor([t if t is not None else 0 for t in toks], device=logits.device)
    return torch.where(valid, logits[tt], torch.full((), float("nan"), device=logits.device))


def uniform_rows(shape, queries, device):
    """Attention rows [batch, token] that give every candidate the same total weight, split
    evenly over the first tokens of its earlier occurrences."""
    import torch

    rows = torch.zeros(shape, device=device)
    for j, x in enumerate(queries):
        n = len(x["cands"])
        for cand in x["cands"]:
            rows[j, cand["first"]] += 1.0 / (n * len(cand["first"]))
    return rows


def pair_hide_rows(shape, queries, pair_of, device):
    """Positions [batch, token] of every earlier occurrence of the two variables of each item's
    exchanged pair (nothing for a function without a pair)."""
    import torch

    rows = torch.zeros(shape, dtype=torch.bool, device=device)
    for j, x in enumerate(queries):
        pair = pair_of(x["f"])
        if pair is None:
            continue
        for cand in x["cands"]:
            if cand["key"] in pair:
                rows[j, cand["first"]] = True
                rows[j, cand["pieces"]] = True
    return rows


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
    pairs = pair_views(a.route_pairs)
    randoms = random_views(a.route_pairs)
    rerandoms = random_views(a.route_pairs, "rerand")
    exchanged = {view: {} for view in pairs + randoms + rerandoms}
    lost = dict(
        familiar=add_view(
            "familiar", lambda rec, rng: familiar_mapping(rec, pool, rng), texts, occs, orig, recs, W, DM,
            a.rename_seed,
        )
    )
    for view in pairs:
        lost[view] = add_view(
            view, lambda rec, rng, store=exchanged[view]: swap_mapping(rec, rng, store), texts, occs, orig,
            recs, W, DM, a.rename_seed,
        )
    # The unseen name of every local, per original source, for the random pairs.
    unseen = {orig[f]: names for f, names in unseen_names(texts, occs).items()}
    for k, view in enumerate(pairs):
        for rview, swap in (("rand%d" % (k + 1), False), ("randx%d" % (k + 1), True)):
            lost[rview] = add_view(
                rview,
                lambda rec, rng, pair_store=exchanged[view], store=exchanged[rview], swap=swap: random_pair_mapping(
                    rec, pair_store.get(rec["src"]), unseen.get(rec["src"]), swap, store),
                texts, occs, orig, recs, W, DM, a.rename_seed,
            )
        # A second, independent set of random strings for the same pair: how well two
        # measurements of the structure term with random strings agree sets the ceiling.
        drawn = {}
        for rview, swap in (("rerand%d" % (k + 1), False), ("rerandx%d" % (k + 1), True)):
            lost[rview] = add_view(
                rview,
                lambda rec, rng, pair_store=exchanged[view], store=exchanged[rview], swap=swap, drawn=drawn:
                fresh_pair_mapping(rec, rng, pair_store.get(rec["src"]), (unseen.get(rec["src"]) or {}).values(),
                                   swap, store, drawn),
                texts, occs, orig, recs, W, DM, a.rename_seed,
            )
    full = BASE_VIEWS + pairs
    # Views scored with only the two variables of their pair hidden: the exchanges (on the
    # original code) and the first random pairs (on their own code).
    hidden_pair = {view: "identity" for view in pairs}
    hidden_pair.update({"rand%d" % (k + 1): "self" for k in range(len(pairs))})
    views = full + randoms + rerandoms
    absent = set(randoms + rerandoms)
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, views, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    ranked = select_heads(ranked, a, layout)
    ks = sorted(set(a.ks))
    heads = [(l, h) for _, l, h in ranked[: max(max(ks), a.qk_heads)]]
    copy_heads = heads[: a.qk_heads]
    print("copy heads %s; spread over the candidates: k = %s" % (copy_heads, ks), flush=True)
    meter = Meter(scene, model, layout, tok, heads, ks, dev)
    readout = meter.readout
    offset = readout.offset()
    if not torch.is_tensor(offset):
        offset = torch.zeros(model.get_output_embeddings().weight.shape[0], device=dev)
    offset = offset.detach().float()

    def scale(resid):
        return readout.scale(resid).reshape(-1).float().cpu().numpy().astype(np.float32)

    store = {view: {} for view in views}

    def push(view, key, value):
        store[view].setdefault(key, []).append(value)

    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        identity = None
        for view in views:
            queries = item_queries(scene, view, chunk)
            for x in queries:
                text = scene.texts[view][x["f"]]
                x["toks"] = tokens_here(tok, text, x["x"], [c["name"] for c in x["cands"]])
                x["toks"][x["gold_c"]] = x["gold"]
            run = plain_pass(scene, model, layout, view, queries)
            att, logit = candidate_scores(run, queries, copy_heads)
            extra = {}
            if view in full:
                hid, hid_resid = hidden_pass(model, layout, run, meter.positions(run, queries, "all"), meter.dtype)
                extra["c_hid"] = [pick(hid[j], x["toks"]) for j, x in enumerate(queries)]
                extra["scale_hid"] = scale(hid_resid)
                rows = uniform_rows(run.ids.shape, queries, run.ids.device)
                for k in ks:
                    spread, spread_resid = forced_pass(model, layout, run, {head: rows for head in heads[:k]})
                    extra["c_u%d" % k] = [pick(spread[j], x["toks"]) for j, x in enumerate(queries)]
                    extra["scale_u%d" % k] = scale(spread_resid)
            if view == "identity":
                identity = (run, queries)
            if view in hidden_pair:
                # The two variables of the pair hidden: on the original code for an exchange (the
                # tokens of the original names), on its own code for a random pair.
                base_run, base_queries = identity if hidden_pair[view] == "identity" else (run, queries)
                hide = pair_hide_rows(base_run.ids.shape, base_queries,
                                      lambda f, store=exchanged[view]: store.get(orig[f]), base_run.ids.device)
                hidab, hidab_resid = hidden_pass(model, layout, base_run, hide, meter.dtype)
                extra["c_hidab"] = [pick(hidab[j], x["toks"]) for j, x in enumerate(base_queries)]
                extra["scale_hidab"] = scale(hidab_resid)
            if view in absent:
                # The strings of the pair where they are absent: the original names' tokens in this
                # code (a and b carry random strings), this view's tokens in the original code.
                id_run, id_queries = identity
                if [(x["f"], x["oi"]) for x in queries] != [(x["f"], x["oi"]) for x in id_queries]:
                    raise ValueError("The view %s does not hold the items of the original code" % view)
                extra["c_alt"] = [pick(run.logits[j], id_queries[j]["toks"]) for j in range(len(queries))]
                extra["c_alt_id"] = [pick(id_run.logits[j], x["toks"]) for j, x in enumerate(queries)]
            pred = run.logits.argmax(-1).tolist()
            run_scale = scale(run.resid)
            for j, x in enumerate(queries):
                f = x["f"]
                keys = [c["key"] for c in x["cands"]]
                pair = exchanged[view].get(orig[f]) if view in exchanged else None
                toks = x["toks"]
                push(view, "fn", f)
                push(view, "occ", x["oi"])
                push(view, "n_cand", len(keys))
                push(view, "gold_c", x["gold_c"])
                push(view, "gold_tok", x["gold"])
                push(view, "right", pred[j] == x["gold"])
                push(view, "partner", partner_of(keys, x["gold_c"], pair))
                push(view, "scale", run_scale[j])
                push(view, "c_tok", np.array([t if t is not None else -1 for t in toks], dtype=np.int64))
                # Tokens of each candidate's name where it first appears: exchanging two names of
                # different lengths moves every later position.
                push(view, "c_len", np.array([len(scene.cover(view, f, c["occ"][0])) for c in x["cands"]],
                                             dtype=np.int16))
                push(view, "c_off", pick(offset, toks).cpu().numpy().astype(np.float32))
                push(view, "c_logit", logit[j].cpu().numpy().astype(np.float32))
                push(view, "c_att", att[j].cpu().numpy().astype(np.float32))
                for key, values in extra.items():
                    if key.startswith("c_"):
                        push(view, key, values[j].cpu().numpy().astype(np.float32))
                    else:
                        push(view, key, values[j])
            if view != "identity":
                del run
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    arrays = dict(views=np.array(views), ks=np.array(ks, dtype=np.int16),
                  copy_heads=np.array(copy_heads, dtype=np.int16))
    for view in views:
        for key, values in store[view].items():
            arrays[view + "." + key] = np.concatenate(values) if key.startswith("c_") else np.array(values)
    folder = Path(os.environ["RENAMING_WORK"]) / "results"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "routes_items.npz", **arrays)
    summary = RA.summarize(arrays)
    for view in views:
        s = summary["views"][view]
        print("%-9s right %.3f | among the variables %.3f (chance %.3f)" % (view, s["accuracy"], s["among"], s["chance"]),
              flush=True)
    d = summary["decomposition"]
    if d["n"]:
        print(
            "pairs: %d | structure term %.2f, name term %.2f logits | corr(S, unseen names) %.2f, "
            "corr(N, context alone) %.2f | choice of b: %.3f original, %.3f exchanged"
            % (d["n"], d["S"]["mean"], d["N"]["mean"], d["S_vs_unseen"]["corr"], d["N_vs_context"]["corr"],
               d["choice"]["identity"]["b"], d["choice"]["exchanged"]["b"]),
            flush=True,
        )
        for units, cell in d.get("tests", {}).items():
            print("  %s units: %s" % (units, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cell.items()}),
                  flush=True)
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        bos=bool(getattr(a, "bos", False)),
        views=list(views),
        id_pool=len(pool),
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_view=lost,
        n_selection_queries=n_selection,
        n_occurrences_splitB=len(occurrences),
        copy_heads=["L%d.H%d" % h for h in copy_heads],
        spread_heads=["L%d.H%d" % h for h in heads[: max(ks)]],
        ks=ks,
        summary=summary,
        items_file="routes_items.npz",
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="routes")


if __name__ == "__main__":
    sys.exit(main())
