"""Which earlier components build the copy heads' choice, and what they encode.

Splits the score margins by single component, mean-ablates each component in the copy
heads' keys or queries, and probes assignment and role labels at variable positions.
"""

import ast
import re
import sys
import time
from collections import Counter, defaultdict
from types import SimpleNamespace

import env
import numpy as np
import roles as R
from adapter import load_model, select_heads, source_label
from circuits import Scene, forcing, load_recs, rank_copy_heads, recording
from qkfail import Kinds, ScoreParts, Split, classify, forward, part_group

GROUPS = ("retained_original", "retained_renamed", "failure_original", "failure_renamed")
SIDES = ("key", "query")
FEATURES = ("token", "mlps", "heads", "stream", "key")
TINY = 1e-30


def assigned_offsets(DM, text):
    """Character offsets of the names that are written (parameters, targets, except names)."""
    tree = ast.parse(text)
    starts = DM._line_starts(text)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            out.add(DM._off(text, starts, node.lineno, node.col_offset))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            out.add(DM._off(text, starts, node.lineno, node.col_offset))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            x0 = DM._off(text, starts, node.lineno, node.col_offset)
            m = re.compile(r"\bas\s+(" + re.escape(node.name) + r")\b").search(text, x0)
            if m:
                out.add(m.start(1))
    return out


class Labels:
    """Per occurrence: written or read; per variable: the kind of its role."""

    def __init__(self, scene, DM, recs, orig):
        self.scene, self.written, self.kinds, self.index = scene, {}, {}, {}
        for f in scene.order:
            rec = recs[orig[f]]
            found = R.source_roles(rec["src"], rec["names"])
            self.kinds[f] = {k: R.kind(v) for k, v in found.items()}
            for view in scene.views:
                offsets = assigned_offsets(DM, scene.texts[view][f])
                self.written[view, f] = [x in offsets for x, _, _ in scene.occs[f][view]]
                self.index[view, f] = {
                    lay["cover"][0]: oi
                    for oi, lay in enumerate(scene.lay[view][f])
                    if lay["cover"]
                }

    def at(self, view, f, position):
        """(occurrence index, written, kind) of the occurrence starting at a token, or None."""
        oi = self.index[view, f].get(position)
        if oi is None:
            return None
        key = self.scene.occs[f][view][oi][2]
        return oi, self.written[view, f][oi], self.kinds[f].get(key, "other")


def sender_list(layout, deepest):
    senders = ["token", "position", "all_heads", "all_mlps"]
    for s in range(deepest):
        senders += [("head", s, h) for h in range(layout.H)] + [("mlp", s)]
    return senders


def sender_label(sender):
    if isinstance(sender, str):
        return sender
    return "L%d.H%d" % sender[1:] if sender[0] == "head" else "L%d.MLP" % sender[1]


def sender_layer(sender):
    return -1 if isinstance(sender, str) else sender[1]


class Means:
    """Mean output of each sender, over all tokens (key side) or over decisions (query side)."""

    def __init__(self, layout, model):
        self.layout, self.model = layout, model
        self.sums = {side: defaultdict(lambda: 0.0) for side in SIDES}
        self.n = {side: 0 for side in SIDES}

    def add(self, rec, ids, mask, decisions):
        import torch

        with torch.no_grad():
            self._add(rec, ids, mask, decisions)

    def _add(self, rec, ids, mask, decisions):
        import torch

        lay = self.layout
        wte, wpe = self.model.transformer.wte, self.model.transformer.wpe
        T = ids.shape[1]
        pos = torch.arange(T, device=ids.device)
        for side in SIDES:
            if side == "key":
                pick = mask.bool()
            else:
                pick = torch.zeros_like(mask, dtype=torch.bool)
                for j, qs in enumerate(decisions):
                    pick[j, qs] = True
            n = int(pick.sum())
            if not n:
                continue
            self.n[side] += n
            total = self.sums[side]
            total["token"] = total["token"] + wte(ids)[pick].sum(0)
            total["position"] = total["position"] + wpe(pos)[None].expand(len(ids), -1, -1)[pick].sum(0)
            for s in range(lay.L):
                total["heads_in", s] = total["heads_in", s] + rec.head_inputs[s][pick].sum(0)
                total["attn", s] = total["attn", s] + rec.attn_out[s][pick].sum(0)
                total["mlp", s] = total["mlp", s] + rec.mlp_out[s][pick].sum(0)

    def mean(self, side, sender, layer):
        lay, total, n = self.layout, self.sums[side], self.n[side]
        if sender in ("token", "position"):
            return total[sender] / n
        if sender == "all_heads":
            return sum(total["attn", s] for s in range(layer)) / n
        if sender == "all_mlps":
            return sum(total["mlp", s] for s in range(layer)) / n
        if sender[0] == "mlp":
            return total["mlp", sender[1]] / n
        _, s, h = sender
        x = total["heads_in", s][h * lay.D : (h + 1) * lay.D] / n
        return lay.head_output(s, h, x)


def sender_output(model, layout, run, sender, layer):
    """What a sender writes at every position, [batch, tokens, width]."""
    import torch

    rec = run.rec
    if sender == "token":
        return model.transformer.wte(run.ids)
    if sender == "position":
        T = run.ids.shape[1]
        return model.transformer.wpe(torch.arange(T, device=run.ids.device))[None].expand(
            len(run.ids), -1, -1
        )
    if sender == "all_heads":
        return sum(rec.attn_out[s] for s in range(layer))
    if sender == "all_mlps":
        return sum(rec.mlp_out[s] for s in range(layer))
    if sender[0] == "mlp":
        return rec.mlp_out[sender[1]]
    _, s, h = sender
    return layout.head_output(s, h, rec.head_inputs[s][..., h * layout.D : (h + 1) * layout.D])


def ablated_rows(model, layout, run, heads, side, sender, view_means):
    """Rows of the copy heads when the sender's output in their key or query input is
    replaced by its mean; the layers keep their recorded outputs."""
    import torch

    handles, active = [], []
    with torch.no_grad():
        for l in sorted({l for l, _ in heads}):
            if sender is not None and sender_layer(sender) >= l:
                continue
            delta = torch.zeros_like(run.rec.resid[l])
            if sender is not None:
                actual = sender_output(model, layout, run, sender, l)
                mean = view_means.mean(side, sender, l)
                if side == "key":
                    delta = mean - actual
                else:
                    delta[run.bidx, run.q] = mean - actual[run.bidx, run.q]
            active.append(l)
            x = layout.input_norms[l](run.rec.resid[l] + delta)
            handles.append(layout.side_hook(l, side, x))
            handles.append(
                layout.projections[l].register_forward_hook(
                    lambda mod, args, output, l=l: run.rec.attn_out[l]
                )
            )
        try:
            out = model(input_ids=run.ids, attention_mask=run.mask, output_attentions=True)
        finally:
            for h in handles:
                h.remove()
    rows = {}
    for l, h in heads:
        source = out.attentions[l] if l in active else run.out.attentions[l]
        rows[l, h] = source[run.bidx, h, run.q, :].float()
    return rows


def evaluate(model, layout, run, rows, heads, gold_mask):
    import torch

    with forcing(layout, rows, run.q), torch.no_grad():
        logits = model(input_ids=run.ids, attention_mask=run.mask).logits[run.bidx, run.q]
    right = logits.argmax(-1) == run.gold
    base = sum((run.out.attentions[l][run.bidx, h, run.q, :].float() * gold_mask).sum(-1) for l, h in heads)
    after = sum((rows[l, h] * gold_mask).sum(-1) for l, h in heads)
    return (after - base) / len(heads), right


def fit_probe(x_train, y_train, x_test, y_test, classes, seed=0, steps=300):
    """Logistic regression on standardized features; test accuracy and majority baseline."""
    import torch

    if len(set(y_train.tolist())) < 2 or len(x_test) == 0:
        return None
    torch.manual_seed(seed)
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    xt, xs = (x_train - mu) / sd, (x_test - mu) / sd
    w = torch.zeros(x_train.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xt @ w + b, y_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float(((xs @ w + b).argmax(-1) == y_test).float().mean())
    majority = Counter(y_train.tolist()).most_common(1)[0][0]
    return dict(
        accuracy=acc,
        majority_baseline=float((y_test == majority).float().mean()),
        n_train=len(y_train),
        n_test=len(y_test),
    )


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    views = ("identity", "samelen")
    scene = Scene(tok, DM, texts, occs, fn_ids, views, a, dev)
    parts, kinds = ScoreParts(model, layout), Kinds(tok)
    if not parts.supported:
        raise ValueError("The margin split needs learned absolute positions (GPT-BigCode)")
    labels = Labels(scene, DM, recs, orig)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    names = ["L%d.H%d" % head for head in heads]
    lead_layer, lead_head = heads[0]
    deepest = max(l for l, _ in heads)
    print("copy heads (split A): %s" % names, flush=True)

    # Half A: sender means for the ablation, and probe examples from both halves.
    means = {view: Means(layout, model) for view in views}
    probe = {(view, part): defaultdict(list) for view in views for part in ("A", "B")}
    for part in ("A", "B"):
        functions = scene.part(part)
        for view in views:
            for s0 in range(0, len(functions), a.batch):
                chunk = functions[s0 : s0 + a.batch]
                ids, mask = scene.inputs(view, chunk)
                with recording(layout) as rec, torch.no_grad():
                    model(input_ids=ids, attention_mask=mask)
                    keys = layout.project(
                        lead_layer, layout.input_norms[lead_layer](rec.resid[lead_layer])
                    )[1][..., lead_head, :]
                    mlps = sum(rec.mlp_out[s] for s in range(lead_layer))
                    attn = sum(rec.attn_out[s] for s in range(lead_layer))
                    emb = model.transformer.wte(ids)
                if part == "A":
                    decisions = [
                        [scene.query(view, f, oi) for oi in scene.items[f]] for f in chunk
                    ]
                    means[view].add(rec, ids, mask, decisions)
                cell = probe[view, part]
                for j, f in enumerate(chunk):
                    for position in labels.index[view, f]:
                        found = labels.at(view, f, position)
                        if found is None:
                            continue
                        _, written, kind = found
                        cell["written"].append(int(written))
                        cell["kind"].append(R.KINDS.index(kind) if kind in R.KINDS else len(R.KINDS))
                        cell["token"].append(emb[j, position].cpu())
                        cell["mlps"].append(mlps[j, position].cpu())
                        cell["heads"].append(attn[j, position].cpu())
                        cell["stream"].append(rec.resid[lead_layer][j, position].cpu())
                        cell["key"].append(keys[j, position].cpu())
    probes = {}
    for view in views:
        train, test = probe[view, "A"], probe[view, "B"]
        if not train["written"] or not test["written"]:
            continue
        probes[view] = {}
        for target, classes in (("written", 2), ("kind", len(R.KINDS) + 1)):
            y_train = torch.tensor(train[target])
            y_test = torch.tensor(test[target])
            probes[view][target] = {
                feature: fit_probe(
                    torch.stack(train[feature]).float(),
                    y_train,
                    torch.stack(test[feature]).float(),
                    y_test,
                    classes,
                    seed=a.seed,
                )
                for feature in FEATURES
            }
    del probe
    print("probes done (%.1f min)" % ((time.time() - t0) / 60), flush=True)

    # Half B: margin split by single component, and labels of the positions involved.
    splits = {(head, g): Split() for head in heads for g in GROUPS}
    item_labels = defaultdict(list)
    lead_parts = defaultdict(list)
    members = {"original_correct": [], "retained": [], "failure": []}
    check = dict(margin_error=0.0, margins_checked=0)
    occurrences = scene.occurrences("B")

    def observe(group, run, j, head):
        l, h = head
        q = int(run.q[j])
        row = run.out.attentions[l][j, h, q, :].float()
        ctx = run.ctx[j]
        gold = sorted(ctx.gold)
        if not gold:
            return
        g = gold[int(row[gold].argmax())]
        masked = row.clone()
        masked[gold] = -1.0
        masked[q + 1 :] = -1.0
        d = int(masked.argmax())
        part_names, matrix, _ = parts.margin(run, l, h, j, g, d)
        if row[g] > TINY and row[d] > TINY:
            real = float(torch.log(row[g]) - torch.log(row[d]))
            check["margin_error"] = max(check["margin_error"], abs(float(matrix.sum()) - real))
            check["margins_checked"] += 1
        splits[head, group].add(part_names, matrix)
        if head != heads[0]:
            return
        f, _ = run.chunk[j]
        own = labels.at(run.view, f, g)
        other = labels.at(run.view, f, d)
        category = classify(d, ctx, run.tokens[j], kinds)
        record = dict(
            category=category,
            gold_written=own[1] if own else None,
            rival_written=other[1] if other else None,
            same_kind=(other[2] == own[2]) if (own and other) else None,
            rival_more_recent=d > g,
        )
        item_labels[group].append(record)
        key = matrix.sum(0)
        grouped = Counter()
        for name, value in zip(part_names, key):
            grouped[part_group(name)] += float(value)
        lead_parts[group].append(dict(record, **{"key_" + k: v for k, v in grouped.items()}))

    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        original = forward(scene, model, layout, "identity", chunk)
        renamed = forward(scene, model, layout, "samelen", chunk)
        for j, item in enumerate(chunk):
            right_o = bool(original.pred[j] == original.gold[j])
            right_r = bool(renamed.pred[j] == renamed.gold[j])
            if not right_o:
                continue
            members["original_correct"].append(item)
            if right_r:
                members["retained"].append(item)
                seen = (("retained_original", original), ("retained_renamed", renamed))
            else:
                members["failure"].append(item)
                seen = (("failure_original", original), ("failure_renamed", renamed))
            for group, run in seen:
                for head in heads:
                    observe(group, run, j, head)
        if (s0 // a.batch) % 25 == 0:
            print(
                "  margins %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )
    if check["margins_checked"] and check["margin_error"] > 1e-2:
        raise ValueError(f"The margin split does not rebuild the scores: {check}")

    # Mean ablation of each sender in the copy heads' keys or queries.
    rng = np.random.default_rng(a.seed)

    def capped(items):
        if a.max_items and len(items) > a.max_items:
            keep = sorted(rng.permutation(len(items))[: a.max_items])
            return [items[i] for i in keep]
        return items

    senders = sender_list(layout, deepest)
    effects = defaultdict(lambda: [0, 0.0, 0])
    base_right = Counter()
    selfcheck = {}
    plan = (
        ("original_correct", "identity"),
        ("retained", "samelen"),
        ("failure", "samelen"),
    )
    chosen = {group: capped(members[group]) for group, _ in plan}
    for group, view in plan:
        items = chosen[group]
        for s0 in range(0, len(items), a.batch):
            chunk = items[s0 : s0 + a.batch]
            run = forward(scene, model, layout, view, chunk)
            gold_mask = scene.target_rows(view, chunk, run.ids.shape[1]) > 0
            base_right[group] += int((run.pred == run.gold).sum())
            if not selfcheck:
                rows = ablated_rows(model, layout, run, heads, "key", None, means[view])
                error = max(
                    float((rows[l, h] - run.out.attentions[l][run.bidx, h, run.q, :].float()).abs().max())
                    for l, h in heads
                )
                _, right = evaluate(model, layout, run, rows, heads, gold_mask)
                same = right.tolist() == (run.pred == run.gold).tolist()
                with torch.no_grad():
                    total = sum(
                        sender_output(model, layout, run, sender, deepest)
                        for sender in ("token", "position", "all_heads", "all_mlps")
                    )
                sum_error = float((total - run.rec.resid[deepest]).abs().max())
                selfcheck = dict(null_row_error=error, null_same=same, sender_sum_error=sum_error)
                if error > 1e-4 or not same or sum_error > 1e-2:
                    raise ValueError(f"The ablation does not behave as intended: {selfcheck}")
            for side in SIDES:
                for sender in senders:
                    rows = ablated_rows(model, layout, run, heads, side, sender, means[view])
                    change, right = evaluate(model, layout, run, rows, heads, gold_mask)
                    cell = effects[group, side, sender_label(sender)]
                    cell[0] += len(chunk)
                    cell[1] += float(change.sum())
                    cell[2] += int(right.sum())
        print(
            "  ablation %s: %d items (%.1f min)" % (group, len(items), (time.time() - t0) / 60),
            flush=True,
        )

    ablation = {}
    for group, _ in plan:
        ablation[group] = {}
        for side in SIDES:
            rows = []
            for sender in senders:
                cell = effects.get((group, side, sender_label(sender)))
                if not cell or not cell[0]:
                    continue
                rows.append(
                    dict(
                        sender=sender_label(sender),
                        n=cell[0],
                        attention_change=cell[1] / cell[0],
                        accuracy=cell[2] / cell[0],
                    )
                )
            ablation[group][side] = sorted(rows, key=lambda r: r["attention_change"])
            single = [r for r in rows if r["sender"].startswith("L")]
            if single:
                ablation[group][side + "_single_median"] = dict(
                    attention_change=float(np.median([r["attention_change"] for r in single])),
                    accuracy=float(np.median([r["accuracy"] for r in single])),
                )

    heads_out = []
    for head, name in zip(heads, names):
        cell = dict(head=name, margin={}, key_side={}, query_side={})
        for group in GROUPS:
            split = splits[head, group]
            if not split.n:
                continue
            cell["margin"][group] = dict(n=split.n, mean=split.margin / split.n)
            cell["key_side"][group] = split.mean("key")
            cell["query_side"][group] = split.mean("query")
        separating = {}
        for side in ("key_side", "query_side"):
            fail = cell[side].get("failure_renamed", {})
            kept = cell[side].get("retained_renamed", {})
            rows = [
                dict(part=k, failure=fail.get(k, 0.0), retained=kept.get(k, 0.0),
                     difference=fail.get(k, 0.0) - kept.get(k, 0.0))
                for k in set(fail) | set(kept)
            ]
            separating[side] = sorted(rows, key=lambda r: r["difference"])[: a.qk_top]
        cell["most_negative_in_failures"] = separating
        heads_out.append(cell)

    def share(records, key, value=True):
        known = [r[key] for r in records if r[key] is not None]
        return dict(n=len(known), share=(sum(x == value for x in known) / len(known)) if known else None)

    label_summary = {}
    for group in GROUPS:
        records = item_labels[group]
        variables = [r for r in records if r["category"] == "other_variable"]
        label_summary[group] = dict(
            n=len(records),
            rival_category=dict(Counter(r["category"] for r in records)),
            gold_written=share(records, "gold_written"),
            rival_written=share(variables, "rival_written"),
            same_kind=share(variables, "same_kind"),
            rival_more_recent=share(variables, "rival_more_recent"),
        )
    conditional = {}
    for group in ("failure_renamed", "retained_renamed", "failure_original", "retained_original"):
        rows = [r for r in lead_parts[group] if r["category"] == "other_variable"]
        conditional[group] = {}
        for label in ("rival_written", "same_kind", "rival_more_recent"):
            for value in (True, False):
                pick = [r for r in rows if r[label] == value]
                if pick:
                    conditional[group]["%s=%s" % (label, value)] = dict(
                        n=len(pick),
                        **{
                            k: float(np.mean([r.get(k, 0.0) for r in pick]))
                            for k in ("key_token", "key_mlp", "key_heads")
                        },
                    )
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_occurrences_splitB=len(occurrences),
        copy_heads=names,
        groups={k: len(v) for k, v in members.items()},
        heads=heads_out,
        labels=label_summary,
        lead_key_parts_by_label=conditional,
        ablation=ablation,
        ablation_items={group: len(chosen[group]) for group, _ in plan},
        ablation_base_accuracy={
            group: base_right[group] / max(1, len(chosen[group])) for group, _ in plan
        },
        probes=probes,
        probe_layer=lead_layer,
        kinds=list(R.KINDS) + ["other"],
        selfcheck=dict(selfcheck, **check),
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )
    print("features done: groups %s (%.1f min)" % (result["groups"], result["minutes"]), flush=True)
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="features")


if __name__ == "__main__":
    sys.exit(main())
