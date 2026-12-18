"""Predicted or copied: is a name still produced when its earlier occurrences are hidden?

Hides every earlier token of the variable from all later positions, in every layer and head.
"""

import random
import sys
import time
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import env
from adapter import load_model, select_heads, source_label
from circuits import (
    Scene,
    add_view,
    decade,
    decade_key,
    familiar_mapping,
    frequent_names,
    load_recs,
    rank_copy_heads,
)
from qkfail import context

MIN_SUPPORT = 30
VIEWS = ("identity", "samelen", "id_to_id")


def rate(k, n):
    return dict(k=int(k), n=int(n), rate=(k / n) if n >= MIN_SUPPORT else None)


@contextmanager
def blocking(model, layout, hidden):
    """Every head of every layer recomputes its attention so that a position p with
    hidden[b, p] is invisible to all positions after p. Needs GPT-BigCode.

    The head outputs are rebuilt from the layer's own queries, keys and values, as in
    circuits.forcing, so an all-False mask must reproduce the model.
    """
    import torch

    if layout.arch != "gpt_bigcode":
        raise ValueError("Hiding positions is implemented for GPT-BigCode only")
    cfg = model.config
    H, D, E = layout.H, layout.D, layout.E
    scaling = D**-0.5 if cfg.scale_attn_weights else 1.0
    store, handles = {}, []
    T = hidden.shape[1]
    later = torch.arange(T, device=hidden.device)
    later = later[:, None] > later[None, :]  # [query, key]: key strictly before query
    causal = torch.ones(T, T, dtype=torch.bool, device=hidden.device).tril()
    allowed = causal[None] & ~(hidden[:, None, :] & later[None])  # [batch, query, key]

    for l, attention in enumerate(layout.attentions):

        def keep(mod, args, out, l=l):
            store[l] = out

        def rebuild(mod, args, l=l):
            qkv = store.pop(l)
            B, t = qkv.shape[:2]
            if cfg.multi_query:
                q, k, v = qkv.split((E, D, D), dim=-1)
                q = q.reshape(B, t, H, D).transpose(1, 2)
                k, v = k[:, None], v[:, None]
            else:
                q, k, v = qkv.reshape(B, t, H, 3 * D).transpose(1, 2).split(D, dim=-1)
            scores = (q @ k.transpose(-1, -2)).float() * scaling
            scores = scores.masked_fill(~allowed[:, None, :t, :t], float("-inf"))
            weights = torch.softmax(scores, -1).to(v.dtype)
            out = (weights @ v).transpose(1, 2).reshape(B, t, H * D)
            return (out,) + tuple(args[1:])

        handles.append(attention.c_attn.register_forward_hook(keep))
        handles.append(layout.projections[l].register_forward_pre_hook(rebuild))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def hidden_rows(scene, view, chunk, size, device, positions):
    import torch

    rows = torch.zeros((len(chunk), size), dtype=torch.bool, device=device)
    for j, item in enumerate(chunk):
        p = positions(view, item)
        if p:
            rows[j, sorted(p)] = True
    return rows


def own_positions(scene):
    """Every token of the earlier occurrences of the item's own variable."""

    def positions(view, item):
        f, oi = item
        ctx = context(scene, view, f, oi)
        q = scene.query(view, f, oi)
        return {p for p in ctx.gold | ctx.gold_piece if p < q}

    return positions


def random_positions(scene, seed):
    """As many earlier positions as own_positions, none of them a variable token."""

    def positions(view, item):
        f, oi = item
        ctx = context(scene, view, f, oi)
        q = scene.query(view, f, oi)
        want = len({p for p in ctx.gold | ctx.gold_piece if p < q})
        names = set()
        for layout_ in scene.lay[view][f]:
            names.update(layout_["cover"])
        free = [p for p in range(1, q) if p not in names]
        rng = random.Random("%s|%s|%s|%s" % (seed, view, f, oi))
        return set(rng.sample(free, min(want, len(free))))

    return positions


def run_view(scene, model, layout, view, chunk, hidden=None):
    import torch

    ids, mask = scene.inputs(view, [f for f, _ in chunk])
    bidx = torch.arange(len(chunk), device=ids.device)
    q = scene.queries(view, chunk)
    with torch.no_grad():
        if hidden is None:
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        else:
            with blocking(model, layout, hidden):
                out = model(input_ids=ids, attention_mask=mask)
    return SimpleNamespace(ids=ids, mask=mask, bidx=bidx, q=q, out=out)


def first_mention_right(scene, view, f, oi, pred_row):
    """Right at the first occurrence of the item's variable, where nothing can be copied."""
    key = scene.occs[f][view][oi][2]
    for j, (_, _, k) in enumerate(scene.occs[f][view]):
        if k == key:
            cover = scene.lay[view][f][j]["cover"]
            if not cover or cover[0] < 1:
                return None
            return int(pred_row[cover[0] - 1]) == scene.ids[view][f][cover[0]]
    return None


class PredictionKinds:
    """What a wrong prediction on a renamed item is, compared with the original name."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def text(self, token):
        if token not in self.cache:
            self.cache[token] = self.tok.decode([token]).strip()
        return self.cache[token]

    def __call__(self, scene, f, oi, view, pred):
        word = self.text(pred)
        if word == self.text(scene.gold("identity", f, oi)):
            return "original_name"
        tokens = scene.ids[view][f]
        ctx = context(scene, view, f, oi)
        if any(self.text(tokens[p]) == word for p in ctx.other):
            return "other_variable"
        if any(self.text(tokens[p]) == word for p in ctx.gold_piece):
            return "own_later_piece"
        if word.isidentifier():
            return "other_identifier"
        return "other"


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to choose frequent names")
    lexicon = env.GUARD.lexicon
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    pool = frequent_names(lexicon, a.id_pool)
    add_view(
        "id_to_id",
        lambda rec, rng: familiar_mapping(rec, pool, rng),
        texts,
        occs,
        orig,
        recs,
        W,
        DM,
        a.rename_seed,
    )
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    print("copy heads (split A): %s" % heads, flush=True)
    own, control = own_positions(scene), random_positions(scene, a.seed)
    kinds = PredictionKinds(tok)

    selfcheck = {}
    rows = []
    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        result = {}
        for view in VIEWS:
            plain = run_view(scene, model, layout, view, chunk)
            size = plain.ids.shape[1]
            hide = hidden_rows(scene, view, chunk, size, dev, own)
            hidden = run_view(scene, model, layout, view, chunk, hide)
            cell = dict(
                plain=plain.out.logits.argmax(-1).cpu().numpy(),
                hidden=hidden.out.logits[hidden.bidx, hidden.q].argmax(-1).tolist(),
                q=plain.q.tolist(),
            )
            targets = scene.target_rows(view, chunk, size) > 0
            cell["copy"] = sum(
                (plain.out.attentions[l][plain.bidx, h, plain.q, :].float() * targets).sum(
                    -1
                )
                for l, h in heads
            ).tolist()
            if view == "identity":
                hide_c = hidden_rows(scene, view, chunk, size, dev, control)
                ctrl = run_view(scene, model, layout, view, chunk, hide_c)
                cell["control"] = ctrl.out.logits[ctrl.bidx, ctrl.q].argmax(-1).tolist()
                if s0 == 0:
                    selfcheck.update(
                        null_and_invariance(scene, model, layout, view, chunk, plain, hide)
                    )
            result[view] = cell
        for j, (f, oi) in enumerate(chunk):
            row = dict(function=f, occurrence=oi)
            for view in VIEWS:
                cell = result[view]
                gold = scene.gold(view, f, oi)
                q = cell["q"][j]
                row[view] = dict(
                    right=bool(cell["plain"][j, q] == gold),
                    hidden_right=bool(cell["hidden"][j] == gold),
                    copy=float(cell["copy"][j]),
                    first_mention=first_mention_right(scene, view, f, oi, cell["plain"][j]),
                    pred=int(cell["plain"][j, q]),
                )
            row["identity"]["control_right"] = bool(
                result["identity"]["control"][j] == scene.gold("identity", f, oi)
            )
            name = scene.name("id_to_id", f, oi)
            row["id_to_id"]["count"] = lexicon.variables.get(name, 0)
            for view in ("samelen", "id_to_id"):
                if row["identity"]["right"] and not row[view]["right"]:
                    row[view]["wrong_kind"] = kinds(scene, f, oi, view, row[view]["pred"])
            rows.append(row)
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )
    return summarize(rows, scene, model_dir, layout, a, heads, dropped, selfcheck, t0, lexicon)


def null_and_invariance(scene, model, layout, view, chunk, plain, hide):
    """An empty mask reproduces the model; with the mask on, changing the hidden tokens
    must not move the prediction at the decision."""
    import torch

    empty = torch.zeros_like(hide)
    again = run_view(scene, model, layout, view, chunk, empty)
    null_error = float((again.out.logits - plain.out.logits).abs().max())
    hidden = run_view(scene, model, layout, view, chunk, hide)
    swapped_ids = plain.ids.clone()
    generator = torch.Generator().manual_seed(0)
    noise = torch.randint(0, len(scene.tok), swapped_ids.shape, generator=generator)
    swapped_ids[hide] = noise.to(swapped_ids.device)[hide]
    with torch.no_grad(), blocking(model, layout, hide):
        swapped = model(input_ids=swapped_ids, attention_mask=plain.mask).logits
    at = hidden.bidx, hidden.q
    invariance = float((swapped[at] - hidden.out.logits[at]).abs().max())
    check = dict(
        null_mask_logit_error=null_error,
        hidden_tokens_change_decision_logits=invariance,
        hidden_positions_checked=int(hide.sum()),
    )
    if null_error > 1e-3 or invariance > 1e-3:
        raise ValueError(f"Hiding positions does not behave as intended: {check}")
    return check


def summarize(rows, scene, model_dir, layout, a, heads, dropped, selfcheck, t0, lexicon):
    import numpy as np

    n = len(rows)
    views = {}
    for view in VIEWS:
        cells = [r[view] for r in rows]
        views[view] = dict(
            accuracy=sum(c["right"] for c in cells) / max(1, n),
            accuracy_hidden=sum(c["hidden_right"] for c in cells) / max(1, n),
            copy_score_heads=float(np.mean([c["copy"] for c in cells])) if cells else None,
        )
    views["identity"]["accuracy_control_hidden"] = sum(
        r["identity"]["control_right"] for r in rows
    ) / max(1, n)

    right = [r for r in rows if r["identity"]["right"]]
    predicted = [r for r in right if r["identity"]["hidden_right"]]
    copied = [r for r in right if not r["identity"]["hidden_right"]]

    def kept(group, view):
        return rate(sum(r[view]["right"] for r in group), len(group))

    def mean(group, key):
        values = [r["identity"][key] for r in group if r["identity"][key] is not None]
        return float(np.mean(values)) if values else None

    split = {}
    for label, group in (("predicted", predicted), ("copied", copied)):
        split[label] = dict(
            n=len(group),
            share=len(group) / max(1, len(right)),
            retention_unseen=kept(group, "samelen"),
            retention_frequent=kept(group, "id_to_id"),
            copy_score_original=mean(group, "copy"),
            first_mention_right=mean(group, "first_mention"),
        )
    failures = {
        view: [r for r in right if not r[view]["right"]] for view in ("samelen", "id_to_id")
    }
    retained = {view: [r for r in right if r[view]["right"]] for view in ("samelen", "id_to_id")}
    by_outcome = {}
    for view in ("samelen", "id_to_id"):
        by_outcome[view] = dict(
            failures_predicted=rate(
                sum(r["identity"]["hidden_right"] for r in failures[view]), len(failures[view])
            ),
            retained_predicted=rate(
                sum(r["identity"]["hidden_right"] for r in retained[view]), len(retained[view])
            ),
            wrong_kind=dict(Counter(r[view]["wrong_kind"] for r in failures[view])),
            retained_hidden_right=rate(
                sum(r[view]["hidden_right"] for r in retained[view]), len(retained[view])
            ),
        )
    by_frequency = {}
    for r in right:
        label = decade(r["id_to_id"]["count"])
        cell = by_frequency.setdefault(label, [0, 0, 0])
        cell[0] += 1
        cell[1] += r["id_to_id"]["right"]
        cell[2] += r["id_to_id"]["hidden_right"]
    by_frequency = {
        k: dict(
            n=v[0],
            retention=v[1] / v[0],
            produced_without_copy=v[2] / v[0],
        )
        for k, v in sorted(by_frequency.items(), key=lambda x: decade_key(x[0]))
    }
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_occurrences_splitB=n,
        copy_heads=["L%d.H%d" % h for h in heads],
        views=views,
        original_right=len(right),
        split=split,
        by_outcome=by_outcome,
        frequent_by_count=by_frequency,
        selfcheck=selfcheck,
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )
    print(
        "split B: %d items; accuracy original %.3f, hidden %.3f (control %.3f); "
        "predicted %d, copied %d"
        % (
            n,
            views["identity"]["accuracy"],
            views["identity"]["accuracy_hidden"],
            views["identity"]["accuracy_control_hidden"],
            len(predicted),
            len(copied),
        ),
        flush=True,
    )
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="predcopy")


if __name__ == "__main__":
    sys.exit(main())
