"""A4: which earlier components tell a copy head where to look?

Patches familiar-name activations into the keys and queries of the copy heads.
"""

import random
import sys
import time
from collections import Counter
from types import SimpleNamespace

import env
from adapter import load_model, select_heads, source_label
from circuits import (
    Readout,
    Scene,
    add_view,
    check_decomposition,
    decomposition_error,
    forcing,
    frequent_names,
    load_recs,
    random_controls,
    rank_copy_heads,
    recording,
    reserved_names,
)

# Token counts with fewer unseen names would reuse the same few strings everywhere.
MIN_BANK = 50
SIDES = ("key", "query")


def signature(tok, name, cache):
    if name not in cache:
        cache[name] = (
            len(tok(name, add_special_tokens=False)["input_ids"]),
            len(tok(" " + name, add_special_tokens=False)["input_ids"]),
        )
    return cache[name]


def unseen_bank(tok, lexicon, seed, per_length=1000, lengths=range(3, 25)):
    """Names absent from training, grouped by token counts; drawn once for the whole run."""
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    bank, cache = {}, {}
    for length in lengths:
        names = {}
        for _ in range(20 * per_length):
            name = "".join(rng.choice(letters) for _ in range(length))
            if name not in lexicon:
                names[name] = None
                if len(names) == per_length:
                    break
        for name in names:
            bank.setdefault(signature(tok, name, cache), []).append(name)
    return bank


def name_pairs(rec, pool, bank, rng, tries=20):
    """A familiar and an unfamiliar name with equal token counts for each local variable.

    pool holds (name, token counts) of the frequent names that have a match in the bank.
    """
    taken = reserved_names(rec)
    familiar, unfamiliar = {}, {}
    for old in rec["names"]:
        found = None
        for _ in range(tries):
            f, want = rng.choice(pool)
            u = rng.choice(bank[want])
            if f not in taken and u not in taken:
                found = (f, u)
                break
        if not found:
            return None
        familiar[old], unfamiliar[old] = found
        taken.update(found)
    return familiar, unfamiliar


def aligned(scene, f):
    """True if the two views have the same tokens outside the names and the same layout."""
    a, b = scene.ids["familiar"][f], scene.ids["unfamiliar"][f]
    if len(a) != len(b):
        return False
    names = set()
    occurrences = len(scene.occs[f]["familiar"])
    for oi in range(occurrences):
        ca = scene.lay["familiar"][f][oi]["cover"]
        if ca != scene.lay["unfamiliar"][f][oi]["cover"]:
            return False
        names.update(ca)
    return all(x == y or i in names for i, (x, y) in enumerate(zip(a, b)))


def induction_scores(model, layout, tok, a, device):
    """Attention patterns on [R R] for random token sequences R, per head."""
    import numpy as np
    import torch

    size = min(40, layout.context // 2)
    rng = np.random.default_rng(a.seed)
    special = set(tok.all_special_ids)
    usable = [i for i in range(len(tok)) if i not in special]
    half = rng.choice(usable, size=(16, size))
    ids = torch.tensor(np.concatenate([half, half], 1), device=device)
    with torch.no_grad():
        out = model(input_ids=ids, output_attentions=True)
    positions = torch.arange(size, 2 * size - 1, device=device)
    induction, previous = [], []
    for attention in out.attentions:
        a_ = attention.float().mean(0)
        induction.append(a_[:, positions, positions - size + 1].mean(-1))
        previous.append(a_[:, positions, positions - 1].mean(-1))
    induction = torch.stack(induction).cpu().numpy()
    previous = torch.stack(previous).cpu().numpy()

    def top(matrix):
        order = np.argsort(-matrix.ravel())[:8]
        return [
            dict(
                layer=int(i // layout.H),
                head=int(i % layout.H),
                score=float(matrix.ravel()[i]),
            )
            for i in order
        ]

    return dict(
        sequence_length=size,
        induction_top=top(induction),
        previous_token_top=top(previous),
    )


class Effects:
    def __init__(self):
        self.cells = {}

    def add(self, key, attention, gap, repair):
        cell = self.cells.setdefault(key, [0, 0.0, 0.0, 0])
        cell[0] += len(gap)
        cell[1] += float(attention.sum())
        cell[2] += float(gap.sum())
        cell[3] += int(repair.sum())

    def row(self, key):
        n, attention, gap, repair = self.cells[key]
        return dict(
            n=n,
            delta_attention=attention / n,
            delta_gap=gap / n,
            repair_rate=repair / n,
        )


def score_snapshot(model_dir, a, device):
    import numpy as np
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("A4 needs --lexicon, to choose familiar and unfamiliar names")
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
    bank = unseen_bank(
        tok, lexicon, DM.hash_seed("bank", a.rename_seed), per_length=a.bank_per_length
    )
    cache, pairs = {}, {}
    usable = [(n, signature(tok, n, cache)) for n in pool]
    usable = [(n, want) for n, want in usable if len(bank.get(want, ())) >= MIN_BANK]
    if not usable:
        raise ValueError("No frequent name has unseen names of equal token count")
    print(
        "%d of %d frequent names have at least %d unseen names of equal token count"
        % (len(usable), len(pool), MIN_BANK),
        flush=True,
    )

    def pair_for(rec):
        if rec["src"] not in pairs:
            rng = random.Random(DM.hash_seed("pair", a.rename_seed, rec["src"]))
            pairs[rec["src"]] = name_pairs(rec, usable, bank, rng)
        return pairs[rec["src"]]

    def mapper(index):
        def choose(rec, rng):
            pair = pair_for(rec)
            return pair[index] if pair else None

        return choose

    no_pair = add_view(
        "familiar", mapper(0), texts, occs, orig, recs, W, DM, a.rename_seed
    )
    add_view("unfamiliar", mapper(1), texts, occs, orig, recs, W, DM, a.rename_seed)
    fn_ids = sorted(occs)
    if not fn_ids:
        raise ValueError(
            "No function has familiar and unfamiliar names of equal tokens"
        )
    views = ("familiar", "unfamiliar")
    scene = Scene(tok, DM, texts, occs, fn_ids, views, a, dev)
    misaligned = [f for f in scene.order if not aligned(scene, f)]
    bad = set(misaligned)
    scene.order = [f for f in scene.order if f not in bad]
    if not any(f in scene.split_a for f in scene.order) or all(
        f in scene.split_a for f in scene.order
    ):
        raise ValueError("Empty selection/evaluation split after aligning the pairs")
    print(
        "%d functions with aligned pairs (%d without names, %d misaligned)"
        % (len(scene.order), no_pair, len(misaligned)),
        flush=True,
    )
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "unfamiliar", a.batch)
    a.ks = [a.receivers]
    ranked = select_heads(ranked, a, layout)
    top = [(l, h) for _, l, h in ranked]
    receivers = top[: a.receivers]
    controls = random_controls(top, a.receivers, layout, a.seed)
    deepest = max(l for l, _ in receivers)
    print(
        "receivers (split A, %d queries): %s"
        % (n_selection, [(l, h, round(s, 3)) for s, l, h in ranked[: a.receivers]]),
        flush=True,
    )

    # Pairs to patch: the same decision, right with a familiar name and wrong with an unfamiliar one.
    occurrences = scene.occurrences("B")
    chosen, n_right = [], {"familiar": 0, "unfamiliar": 0}
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        fb = [f for f, _ in chunk]
        bidx = torch.arange(len(chunk), device=dev)
        preds = {}
        for view in views:
            ids, mask = scene.inputs(view, fb)
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=mask).logits
            q = scene.queries(view, chunk)
            preds[view] = logits[bidx, q].argmax(-1).tolist()
        for j, (f, oi) in enumerate(chunk):
            right_f = preds["familiar"][j] == scene.gold("familiar", f, oi)
            right_u = preds["unfamiliar"][j] == scene.gold("unfamiliar", f, oi)
            n_right["familiar"] += right_f
            n_right["unfamiliar"] += right_u
            if not right_u and (right_f or a.item_filter == "wrong"):
                chosen.append((f, oi))
    n_available = len(chosen)
    if a.max_items and len(chosen) > a.max_items:
        keep = np.random.default_rng(a.seed).permutation(len(chosen))[: a.max_items]
        chosen = [chosen[i] for i in sorted(keep)]
    print(
        "split B: %d occurrences; first-token accuracy familiar %.3f, unfamiliar %.3f; "
        "%d items to patch of %d"
        % (
            len(occurrences),
            n_right["familiar"] / max(1, len(occurrences)),
            n_right["unfamiliar"] / max(1, len(occurrences)),
            len(chosen),
            n_available,
        ),
        flush=True,
    )

    senders = ["all", "embed"]
    if a.senders == "all":
        for l in range(deepest):
            senders += [("head", l, h) for h in range(layout.H)] + [("mlp", l)]

    def label(sender):
        if isinstance(sender, str):
            return sender
        return "L%d.H%d" % sender[1:] if sender[0] == "head" else "L%d.MLP" % sender[1]

    def delta(sender, layer, clean, base):
        """Change of the residual stream at `layer` along the direct path of a sender."""
        if sender == "all":
            return clean.resid[layer] - base.resid[layer]
        if sender == "embed":
            return clean.resid[0] - base.resid[0]
        if sender[1] >= layer:
            return None
        if sender[0] == "mlp":
            return clean.mlp_out[sender[1]] - base.mlp_out[sender[1]]
        _, s, h = sender
        slice_ = (..., slice(h * layout.D, (h + 1) * layout.D))
        return layout.head_output(
            s, h, clean.head_inputs[s][slice_]
        ) - layout.head_output(s, h, base.head_inputs[s][slice_])

    readout = Readout(model, layout)
    effects, selfcheck = Effects(), {}
    for s0 in range(0, len(chosen), a.batch):
        chunk = chosen[s0 : s0 + a.batch]
        fb = [f for f, _ in chunk]
        bidx = torch.arange(len(chunk), device=dev)
        ids, mask = scene.inputs("unfamiliar", fb)
        clean_ids, clean_mask = scene.inputs("familiar", fb)
        q = scene.queries("unfamiliar", chunk)
        gold = torch.tensor(
            [scene.gold("unfamiliar", f, oi) for f, oi in chunk], device=dev
        )
        with recording(layout) as clean, torch.no_grad():
            model(input_ids=clean_ids, attention_mask=clean_mask)
        with recording(layout) as base, torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        base_logits = out.logits[bidx, q]
        pred = base_logits.argmax(-1)
        base_gap = (
            base_logits.gather(1, gold[:, None])[:, 0]
            - base_logits.gather(1, pred[:, None])[:, 0]
        )
        targets = scene.target_rows("unfamiliar", chunk, ids.shape[1])
        base_rows = {
            (l, h): out.attentions[l][bidx, h, q, :].float()
            for l, h in set(receivers) | set(controls)
        }

        def run_rows(rows):
            with forcing(layout, rows, q), torch.no_grad():
                return model(input_ids=ids, attention_mask=mask).logits[bidx, q]

        def measure(rows):
            logits = run_rows(rows)
            gap = (
                logits.gather(1, gold[:, None])[:, 0]
                - logits.gather(1, pred[:, None])[:, 0]
            )
            attention = sum(
                ((rows[head] - base_rows[head]) * (targets > 0)).sum(-1)
                for head in rows
            ) / len(rows)
            return attention, gap - base_gap, logits.argmax(-1) == gold

        def patched_rows(side, sender, heads):
            """Attention rows of `heads` when the sender's term reaches their key or query."""
            layers = sorted({l for l, _ in heads})
            handles, active = [], []
            with torch.no_grad():
                for l in layers:
                    change = (
                        delta(sender, l, clean, base) if sender is not None else 0.0
                    )
                    if change is None:
                        continue
                    active.append(l)
                    x = layout.input_norms[l](base.resid[l] + change)
                    for one in SIDES if side == "both" else (side,):
                        handles.append(layout.side_hook(l, one, x))
                    handles.append(
                        layout.projections[l].register_forward_hook(
                            lambda mod, args, output, l=l: base.attn_out[l]
                        )
                    )
                if not active:
                    return None
                try:
                    result = model(
                        input_ids=ids, attention_mask=mask, output_attentions=True
                    )
                finally:
                    for h in handles:
                        h.remove()
            return {
                (l, h): result.attentions[l][bidx, h, q, :].float()
                for l, h in heads
                if l in active
            }

        if s0 == 0:
            selfcheck["decomposition"] = decomposition_error(
                layout, readout, base, out.logits, bidx, q
            )
            check_decomposition(selfcheck["decomposition"])
            # The direct paths of all senders must add up to the whole stream.
            with torch.no_grad():
                total = delta("embed", deepest, clean, base).clone()
                for l in range(deepest):
                    total += delta(("mlp", l), deepest, clean, base)
                    for h in range(layout.H):
                        total += delta(("head", l, h), deepest, clean, base)
                sum_error = float(
                    (total - delta("all", deepest, clean, base)).abs().max()
                )
            selfcheck["sender_sum_error"] = sum_error
            if sum_error > 1e-2:
                raise ValueError(f"Senders do not add up to the stream: {sum_error}")
            # A patch with no change must leave the rows and the predictions alone.
            rows = patched_rows("key", None, receivers)
            row_error = max(
                float((rows[head] - base_rows[head]).abs().max()) for head in rows
            )
            same = run_rows(rows).argmax(-1).tolist() == pred.tolist()
            selfcheck["null_patch"] = dict(
                max_row_error=row_error, same_predictions=same
            )
            if row_error > 1e-4 or not same:
                raise ValueError(f"A patch with no change moved the model: {selfcheck}")
            # Both sides read from the familiar stream must give the familiar attention.
            with torch.no_grad():
                familiar = model(
                    input_ids=clean_ids,
                    attention_mask=clean_mask,
                    output_attentions=True,
                ).attentions
            rows = patched_rows("both", "all", receivers)
            both_error = max(
                float((rows[l, h] - familiar[l][bidx, h, q, :].float()).abs().max())
                for l, h in receivers
            )
            selfcheck["both_sides_error"] = both_error
            if both_error > 1e-3:
                raise ValueError(
                    f"The patch does not rebuild the attention: {both_error}"
                )

        gold_rows = {head: targets for head in receivers}
        effects.add(("ceiling", "forced_on_answers"), *measure(gold_rows))
        effects.add(("both", "all"), *measure(patched_rows("both", "all", receivers)))
        for side in SIDES:
            rows = patched_rows(side, "all", controls)
            effects.add((side, "random_receivers"), *measure(rows))
            for sender in senders:
                rows = patched_rows(side, sender, receivers)
                if rows:
                    effects.add((side, label(sender)), *measure(rows))
        print(
            "  %d/%d items (%.1f min)"
            % (min(s0 + a.batch, len(chosen)), len(chosen), (time.time() - t0) / 60),
            flush=True,
        )

    top_level = {}
    ranking = {}
    if chosen:
        top_level["ceiling_forced_on_answers"] = effects.row(
            ("ceiling", "forced_on_answers")
        )
        top_level["both_sides_all"] = effects.row(("both", "all"))
        for side in SIDES:
            cell = {
                name: effects.row((side, name))
                for name in ("all", "embed", "random_receivers")
            }
            top_level[side] = cell
            whole = cell["all"]["delta_gap"]
            rows = []
            for sender in senders:
                key = (side, label(sender))
                if key in effects.cells:
                    row = dict(sender=label(sender), **effects.row(key))
                    row["share_of_all"] = row["delta_gap"] / whole if whole else None
                    rows.append(row)
            ranking[side] = sorted(rows, key=lambda r: -r["delta_gap"])
    leaked = sum(n in lexicon for p in pairs.values() if p for n in p[1].values())
    if leaked:
        raise ValueError("An unfamiliar name of this run occurs in the training data")
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_names=no_pair,
        familiar_names_usable=len(usable),
        familiar_names_total=len(pool),
        familiar_token_counts=dict(
            Counter(str(want[1]) for _, want in usable).most_common()
        ),
        n_functions_misaligned=len(misaligned),
        n_occurrences_splitB=len(occurrences),
        acc_familiar_splitB=n_right["familiar"] / max(1, len(occurrences)),
        acc_unfamiliar_splitB=n_right["unfamiliar"] / max(1, len(occurrences)),
        item_filter=a.item_filter,
        n_pairs_available=n_available,
        n_pairs=len(chosen),
        receivers=[dict(layer=l, head=h) for l, h in receivers],
        random_receivers=[dict(layer=l, head=h) for l, h in controls],
        shared_keys=layout.arch == "gpt_bigcode" and bool(layout.config.multi_query),
        top_level=top_level,
        senders=ranking,
        candidates=induction_scores(model, layout, tok, a, dev),
        selfcheck=selfcheck,
        names=dict(
            env.names_report(),
            pair_names=sum(len(p[1]) for p in pairs.values() if p),
            unfamiliar_in_lexicon=leaked,
            familiar_outside_pool=sum(
                n not in pool for p in pairs.values() if p for n in p[0].values()
            ),
        ),
        minutes=(time.time() - t0) / 60,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="upstream")


if __name__ == "__main__":
    sys.exit(main())
