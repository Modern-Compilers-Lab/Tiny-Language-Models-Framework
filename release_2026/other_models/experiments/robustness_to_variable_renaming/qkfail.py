"""Why a copy head attends to the wrong position after renaming.

QK1 splits the score margin by residual-stream part, QK2 measures how separable the keys
are, QK3 sorts the wrong positions, QK5 edits the keys of the earlier occurrences.
"""

import re
import sys
import time
from collections import Counter, defaultdict
from types import SimpleNamespace

import env
import numpy as np
from adapter import load_model, select_heads, source_label
from circuits import (
    Scene,
    decade,
    decade_key,
    forcing,
    load_token_counts,
    rank_copy_heads,
    recording,
)

GROUPS = ("token", "position", "heads", "mlp", "bias")
CATEGORIES = (
    "gold",
    "gold_piece",
    "other_variable",
    "other_variable_piece",
    "first_position",
    "same_token",
    "delimiter",
    "identifier",
    "other",
)
IDENTIFIER = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*$")
# Below this attention weight a log ratio is not trusted (float32 underflow).
TINY = 1e-30
LABELS = ("failure_renamed", "failure_original", "retained")
# Random directions averaged in the QK5 control; one alone can help or hurt by chance.
N_RANDOM = 3


def context(scene, view, f, oi):
    """Earlier positions of the item's own variable and of the other variables."""
    own = scene.occs[f][view][oi][2]
    ctx = SimpleNamespace(
        gold=set(), gold_piece=set(), other=set(), other_piece=set(), latest={}
    )
    for j in range(oi):
        cover = scene.lay[view][f][j]["cover"]
        if not cover:
            continue
        var = scene.occs[f][view][j][2]
        if var == own:
            ctx.gold.add(cover[0])
            ctx.gold_piece.update(cover[1:])
        else:
            ctx.other.add(cover[0])
            ctx.other_piece.update(cover[1:])
        ctx.latest[var] = cover[0]
    ctx.name_tokens = {scene.ids[view][f][p] for p in scene.cover(view, f, oi)}
    return ctx


class Kinds:
    """Delimiter, identifier or other, for each token id; decoded once."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def __call__(self, token):
        if token not in self.cache:
            text = self.tok.decode([token])
            stripped = text.strip()
            if not stripped or not any(c.isalnum() or c == "_" for c in stripped):
                kind = "delimiter"
            elif IDENTIFIER.match(text):
                kind = "identifier"
            else:
                kind = "other"
            self.cache[token] = kind
        return self.cache[token]


def classify(p, ctx, tokens, kinds):
    if p in ctx.gold:
        return "gold"
    if p in ctx.gold_piece:
        return "gold_piece"
    if p in ctx.other:
        return "other_variable"
    if p in ctx.other_piece:
        return "other_variable_piece"
    if p == 0:
        return "first_position"
    if tokens[p] in ctx.name_tokens:
        return "same_token"
    return kinds(tokens[p])


def forward(scene, model, layout, view, chunk):
    import torch

    ids, mask = scene.inputs(view, [f for f, _ in chunk])
    with recording(layout) as rec, torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
    run = SimpleNamespace(view=view, chunk=chunk, ids=ids, mask=mask, rec=rec, out=out)
    run.bidx = torch.arange(len(chunk), device=ids.device)
    run.q = scene.queries(view, chunk)
    run.gold = torch.tensor(
        [scene.gold(view, f, oi) for f, oi in chunk], device=ids.device
    )
    run.pred = out.logits[run.bidx, run.q].argmax(-1)
    run.ctx = [context(scene, view, f, oi) for f, oi in chunk]
    run.tokens = ids.tolist()
    run.keys = {}
    return run


def keys_of(layout, run, l):
    """Keys of layer l at every position, [batch, token, head, head_dim], before any rotation."""
    if l not in run.keys:
        import torch

        with torch.no_grad():
            x = layout.input_norms[l](run.rec.resid[l])
            run.keys[l] = layout.project(l, x)[1]
    return run.keys[l]


def part_group(name):
    if name in ("token", "position"):
        return name
    if ".H" in name:
        return "heads"
    if name.endswith(".MLP"):
        return "mlp"
    return "bias"


class ScoreParts:
    """QK1: a head's score margin as a sum over pairs of residual-stream parts.

    With the norm's scale taken from the real run, query and key are linear in the parts,
    so the margin splits exactly. Needs learned absolute positions (GPT-BigCode).
    """

    def __init__(self, model, layout):
        self.layout = layout
        self.supported = layout.arch == "gpt_bigcode"
        if self.supported:
            self.wte, self.wpe = model.transformer.wte, model.transformer.wpe
            self.scale = layout.D**-0.5 if model.config.scale_attn_weights else 1.0

    def parts(self, run, l, j, pos):
        import torch

        lay, rec = self.layout, run.rec
        idx = torch.tensor(pos, device=run.ids.device)
        names = ["token", "position"]
        vecs = [self.wte(run.ids[j, idx]), self.wpe(idx)]
        for s in range(l):
            x = rec.head_inputs[s][j, idx]
            for h in range(lay.H):
                names.append("L%d.H%d" % (s, h))
                vecs.append(lay.head_output(s, h, x[:, h * lay.D : (h + 1) * lay.D]))
            bias = lay.projections[s].bias
            if bias is not None:
                names.append("L%d.attn_bias" % s)
                vecs.append(bias.expand(len(pos), -1))
            names.append("L%d.MLP" % s)
            vecs.append(rec.mlp_out[s][j, idx])
        return names, torch.stack(vecs)

    def margin(self, run, l, h, j, g, d):
        import torch

        with torch.no_grad():
            return self._margin(run, l, h, j, g, d)

    def _margin(self, run, l, h, j, g, d):
        """Score at g minus score at d, as a [query part, key part] matrix; and the error
        of rebuilding the stream from the parts."""
        import torch

        lay = self.layout
        q = int(run.q[j])
        names, vecs = self.parts(run, l, j, [q, g, d])
        stream = run.rec.resid[l][j, [q, g, d]]
        error = float((vecs.sum(0) - stream).abs().max())
        norm = lay.input_norms[l]
        sigma = torch.sqrt(stream.var(-1, keepdim=True, unbiased=False) + norm.eps)
        linear = (vecs - vecs.mean(-1, keepdim=True)) / sigma * norm.weight
        zero = torch.zeros_like(stream[0])
        q0 = lay.project(l, zero)[0][h]
        beta = norm.bias if norm.bias is not None else zero
        q_bias = lay.project(l, beta)[0][h]
        qs, ks, _ = lay.project(l, linear)
        query = torch.cat([qs[:, 0, h] - q0, q_bias[None]])
        # The key bias is the same at g and d, so its column is zero.
        key = torch.cat([ks[:, 1, h] - ks[:, 2, h], torch.zeros_like(q0)[None]])
        matrix = query @ key.T * self.scale
        return names + ["bias"], matrix.double().cpu().numpy(), error


class Split:
    """Running sums of QK1 margin matrices: by group pair and by single part."""

    def __init__(self):
        self.n, self.margin = 0, 0.0
        self.matrix = np.zeros((len(GROUPS), len(GROUPS)))
        self.key, self.query = defaultdict(float), defaultdict(float)

    def add(self, names, matrix):
        onehot = np.zeros((len(names), len(GROUPS)))
        onehot[np.arange(len(names)), [GROUPS.index(part_group(n)) for n in names]] = 1
        self.n += 1
        self.margin += float(matrix.sum())
        self.matrix += onehot.T @ matrix @ onehot
        for name, v in zip(names, matrix.sum(0)):
            self.key[name] += float(v)
        for name, v in zip(names, matrix.sum(1)):
            self.query[name] += float(v)

    def summary(self):
        if not self.n:
            return dict(n=0)
        m = self.matrix / self.n
        return dict(
            n=self.n,
            margin=self.margin / self.n,
            by_group={
                "query_" + a: {"key_" + b: float(m[i, k]) for k, b in enumerate(GROUPS)}
                for i, a in enumerate(GROUPS)
            },
            query_side={g: float(m[i].sum()) for i, g in enumerate(GROUPS)},
            key_side={g: float(m[:, k].sum()) for k, g in enumerate(GROUPS)},
        )

    def mean(self, side):
        table = self.key if side == "key" else self.query
        return {k: v / self.n for k, v in table.items()} if self.n else {}


def part_changes(renamed, original, top):
    """Parts whose mean margin contribution drops most from original to renamed names."""
    out = {}
    for side in ("key", "query"):
        r, o = renamed.mean(side), original.mean(side)
        rows = [
            dict(part=k, original=o.get(k, 0.0), renamed=v, change=v - o.get(k, 0.0))
            for k, v in r.items()
        ]
        out[side] = sorted(rows, key=lambda x: x["change"])[:top]
    return out


def coarse(category):
    if category in ("other_variable", "other_variable_piece"):
        return "other_variable"
    if category in ("first_position", "delimiter"):
        return "sink_like"
    return "other"


def mean_of(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


QK2_KEYS = (
    "gold_mass",
    "margin_vs_other",
    "gold_key_norm",
    "other_key_norm",
    "gold_other_cos",
    "variable_key_cos",
    "gold_embed_norm",
)


def fit_directions(scene, model, layout, counts, layers, batch, embed_norms):
    """Mean stream at frequent minus rare name tokens, per layer, on split A."""
    import torch

    xs, toks = {l: [] for l in layers}, []
    part = scene.part("A")
    for view in scene.views:
        for s0 in range(0, len(part), batch):
            functions = part[s0 : s0 + batch]
            ids, mask = scene.inputs(view, functions)
            with recording(layout) as rec, torch.no_grad():
                model(input_ids=ids, attention_mask=mask)
            for j, f in enumerate(functions):
                firsts = sorted(
                    {o["cover"][0] for o in scene.lay[view][f] if o["cover"]}
                )
                for l in layers:
                    xs[l].append(rec.resid[l][j, firsts])
                toks += [scene.ids[view][f][p] for p in firsts]
    y = np.log1p(counts[np.array(toks)].astype(float))
    order = np.argsort(y, kind="stable")
    third = len(order) // 3
    if third < 1:
        raise ValueError("Too few name tokens on split A to fit a frequency direction")
    rare = torch.tensor(order[:third], device=embed_norms.device)
    frequent = torch.tensor(order[-third:], device=embed_norms.device)
    directions, report = {}, {}
    for l in layers:
        x = torch.cat(xs[l])
        u = x[frequent].mean(0) - x[rare].mean(0)
        directions[l] = u
        report["L%d" % l] = dict(
            norm=float(u.norm()), stream_norm=float(x.norm(dim=-1).mean())
        )
    tokens = torch.tensor(toks, device=embed_norms.device)
    target = float(embed_norms[tokens[frequent]].mean())
    fit = dict(
        n_tokens=len(toks),
        n_per_third=third,
        log_count_rare_mean=float(y[order[:third]].mean()),
        log_count_frequent_mean=float(y[order[-third:]].mean()),
        frequent_embed_norm=target,
        rare_embed_norm=float(embed_norms[tokens[rare]].mean()),
        layers=report,
    )
    return directions, target, fit


def key_rows(model, layout, run, heads, deltas):
    """Rows of the heads when the keys of each layer read the stream plus deltas[layer].

    The hooked layers return their recorded output, so nothing else in the model moves.
    """
    import torch

    handles = []
    with torch.no_grad():
        for l in sorted(deltas):
            x = layout.input_norms[l](run.rec.resid[l] + deltas[l])
            handles.append(layout.side_hook(l, "key", x))
            handles.append(
                layout.projections[l].register_forward_hook(
                    lambda mod, args, output, l=l: run.rec.attn_out[l]
                )
            )
        try:
            out = model(
                input_ids=run.ids, attention_mask=run.mask, output_attentions=True
            )
        finally:
            for handle in handles:
                handle.remove()
    return {(l, h): out.attentions[l][run.bidx, h, run.q, :].float() for l, h in heads}


def predict(model, layout, run, rows):
    """Predictions at the queries when the heads in rows use those attention rows."""
    import torch

    with forcing(layout, rows, run.q), torch.no_grad():
        logits = model(input_ids=run.ids, attention_mask=run.mask).logits
    return logits[run.bidx, run.q].argmax(-1)


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    _, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    counts = load_token_counts(a, tok)
    a.max_len = min(a.max_len, layout.context)
    scene = Scene(tok, DM, texts, occs, fn_ids, ("identity", "samelen"), a, dev)
    t0 = time.time()

    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    layers = sorted({l for l, _ in heads})
    names = ["L%d.H%d" % head for head in heads]
    print("copy heads (split A, %d queries): %s" % (n_selection, names), flush=True)
    embedding = model.get_input_embeddings().weight.detach()
    embed_norms = embedding.norm(dim=-1)
    parts, kinds = ScoreParts(model, layout), Kinds(tok)

    qk1 = {head: {label: Split() for label in LABELS} for head in heads}
    qk1_distractor = {head: defaultdict(Split) for head in heads}
    qk2 = {head: defaultdict(list) for head in heads}
    qk3 = {head: {label: Counter() for label in LABELS} for head in heads}
    qk3_detail = {head: defaultdict(list) for head in heads}
    check = dict(parts_error=0.0, margin_error=0.0, margins_checked=0)
    failures, retained = [], []

    def observe(label, run, j, head):
        l, h = head
        q = int(run.q[j])
        row = run.out.attentions[l][j, h, q, :].float()
        ctx = run.ctx[j]
        gold = sorted(ctx.gold)
        g = gold[int(row[gold].argmax())]
        masked = row.clone()
        masked[gold] = -1.0
        masked[q + 1 :] = -1.0
        d = int(masked.argmax())
        top = int(row[: q + 1].argmax())
        category = classify(top, ctx, run.tokens[j], kinds)
        qk3[head][label][category] += 1
        if label == "failure_renamed":
            detail = qk3_detail[head]
            detail["distance_top"].append(q - top)
            detail["distance_gold"].append(q - g)
            if category == "other_variable":
                detail["most_recent_variable"].append(top == max(ctx.other))
            gold_count = counts[int(run.gold[j])]
            detail["top_token_more_frequent"].append(
                bool(counts[run.tokens[j][top]] > gold_count)
            )
        if parts.supported:
            part_names, matrix, error = parts.margin(run, l, h, j, g, d)
            check["parts_error"] = max(check["parts_error"], error)
            if row[g] > TINY and row[d] > TINY:
                real = float(torch.log(row[g]) - torch.log(row[d]))
                check["margin_error"] = max(
                    check["margin_error"], abs(float(matrix.sum()) - real)
                )
                check["margins_checked"] += 1
            qk1[head][label].add(part_names, matrix)
            if label == "failure_renamed":
                d_category = classify(d, ctx, run.tokens[j], kinds)
                qk1_distractor[head][coarse(d_category)].add(part_names, matrix)
        keys = keys_of(layout, run, l)[j, :, h, :]
        # Keys share a large common part; cosines are taken around the row's mean key.
        centred = keys - keys[: q + 1].mean(0)
        log_row = torch.log(row.clamp_min(TINY))
        other = sorted(ctx.other)
        latest = sorted(ctx.latest.values())
        record = dict(
            gold_mass=float(row[gold].sum()),
            gold_key_norm=float(keys[g].norm()),
            gold_embed_norm=float(embed_norms[run.tokens[j][g]]),
            decade=decade(int(counts[int(run.gold[j])])),
        )
        if other:
            k_other = keys[other]
            record["margin_vs_other"] = float(log_row[g] - log_row[other].max())
            record["other_key_norm"] = float(k_other.norm(dim=-1).mean())
            record["gold_other_cos"] = float(
                torch.nn.functional.cosine_similarity(
                    centred[g][None], centred[other]
                ).max()
            )
        if len(latest) > 1:
            unit = torch.nn.functional.normalize(centred[latest], dim=-1)
            cos = unit @ unit.T
            n = len(latest)
            record["variable_key_cos"] = float((cos.sum() - n) / (n * (n - 1)))
        qk2[head][label].append(record)

    occurrences = scene.occurrences("B")
    n_ok = {"identity": 0, "samelen": 0}
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        original = forward(scene, model, layout, "identity", chunk)
        renamed = forward(scene, model, layout, "samelen", chunk)
        for j, item in enumerate(chunk):
            right_o = bool(original.pred[j] == original.gold[j])
            right_r = bool(renamed.pred[j] == renamed.gold[j])
            n_ok["identity"] += right_o
            n_ok["samelen"] += right_r
            # "wrong" keeps items the model also gets wrong with the original names.
            if not (right_o or a.item_filter == "wrong"):
                continue
            if right_r:
                retained.append(item)
                seen = [("retained", renamed)]
            else:
                failures.append(item)
                seen = [("failure_renamed", renamed), ("failure_original", original)]
            for label, run in seen:
                for head in heads:
                    observe(label, run, j, head)
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%d failures, %.1f min)"
                % (
                    min(s0 + a.batch, len(occurrences)),
                    len(occurrences),
                    len(failures),
                    (time.time() - t0) / 60,
                ),
                flush=True,
            )
    if parts.supported and max(check["parts_error"], check["margin_error"]) > 1e-2:
        raise ValueError(f"QK1 decomposition does not rebuild the scores: {check}")

    # QK5 and the QK3 knockout, on a capped sample of the failures and retained items.
    directions, target_norm, fit = fit_directions(
        scene, model, layout, counts, layers, a.batch, embed_norms
    )
    generator = torch.Generator().manual_seed(a.seed)
    random_dirs = {}
    for l in layers:
        r = torch.randn(N_RANDOM, layout.E, generator=generator).to(dev)
        random_dirs[l] = r / r.norm(dim=-1, keepdim=True) * directions[l].norm()
    rng = np.random.default_rng(a.seed)

    def capped(items):
        if a.qk_items and len(items) > a.qk_items:
            keep = sorted(rng.permutation(len(items))[: a.qk_items])
            return [items[i] for i in keep]
        return items

    variants = [("none", None, 0.0, 0)]
    for alpha in a.steer_alphas:
        variants += [("frequency_x%g" % alpha, "direction", alpha, 0)]
        variants += [
            ("random_x%g" % alpha, "random", alpha, i) for i in range(N_RANDOM)
        ]
    variants += [("embedding_norm", "norm", 1.0, 0)]
    steer = {name: defaultdict(float) for name, *_ in variants}
    knock = defaultdict(lambda: [0, 0, 0])
    validation = ([], [])
    selfcheck = {}

    def deltas_for(run, kind, alpha, index):
        out = {}
        for l in layers:
            delta = torch.zeros_like(run.rec.resid[l])
            for j, ctx in enumerate(run.ctx):
                for p in ctx.gold:
                    if kind == "direction":
                        delta[j, p] = alpha * directions[l]
                    elif kind == "random":
                        delta[j, p] = alpha * random_dirs[l][index]
                    elif kind == "norm":
                        e = embedding[run.tokens[j][p]]
                        delta[j, p] = e * (target_norm / float(e.norm()) - 1.0)
            out[l] = delta
        return out

    for group, items in (("failure", capped(failures)), ("retained", capped(retained))):
        for s0 in range(0, len(items), a.batch):
            chunk = items[s0 : s0 + a.batch]
            run = forward(scene, model, layout, "samelen", chunk)
            gold_mask = scene.target_rows("samelen", chunk, run.ids.shape[1]) > 0
            base = {
                (l, h): run.out.attentions[l][run.bidx, h, run.q, :].float()
                for l, h in heads
            }
            for j, ctx in enumerate(run.ctx):
                for l in layers:
                    unit = directions[l] / directions[l].norm()
                    for p in ctx.gold:
                        validation[0].append(float(run.rec.resid[l][j, p] @ unit))
                        validation[1].append(np.log1p(float(counts[run.tokens[j][p]])))
            for name, kind, alpha, index in variants:
                if name == "none" and selfcheck:
                    continue
                deltas = deltas_for(run, kind, alpha, index)
                rows = key_rows(model, layout, run, heads, deltas)
                pred = predict(model, layout, run, rows)
                if name == "none":
                    row_error = max(
                        float((rows[head] - base[head]).abs().max()) for head in heads
                    )
                    same = pred.tolist() == run.pred.tolist()
                    selfcheck = dict(null_edit_row_error=row_error, null_edit_same=same)
                    if row_error > 1e-4 or not same:
                        raise ValueError(
                            f"An empty key edit moved the model: {selfcheck}"
                        )
                    continue
                cell = steer[name]
                right = pred == run.gold
                cell[group + "_n"] += len(chunk)
                cell[group + "_right"] += int(right.sum())
                for head in heads:
                    mass = (rows[head] * gold_mask).sum(-1)
                    cell[group + "_mass_change"] += float(
                        (mass - (base[head] * gold_mask).sum(-1)).sum()
                    ) / len(heads)
                    top = rows[head].argmax(-1)
                    cell[group + "_gold_top"] += float(
                        gold_mask[run.bidx, top].float().sum()
                    ) / len(heads)
            if group != "failure":
                continue
            # Knockout: each copy head loses its top position when that is not a gold one.
            rows = {}
            for head in heads:
                row = base[head].clone()
                top = row.argmax(-1)
                wrong = ~gold_mask[run.bidx, top]
                row[run.bidx[wrong], top[wrong]] = 0.0
                rows[head] = row / row.sum(-1, keepdim=True)
            pred = predict(model, layout, run, rows)
            lead = heads[0]
            for j, ctx in enumerate(run.ctx):
                top = int(base[lead][j].argmax())
                category = classify(top, ctx, run.tokens[j], kinds)
                cell = knock[category]
                cell[0] += 1
                cell[1] += int(pred[j] == run.gold[j])
                cell[2] += int(gold_mask[j, int(rows[lead][j].argmax())])
        print(
            "  QK5 %s: %d items (%.1f min)"
            % (group, len(items), (time.time() - t0) / 60),
            flush=True,
        )

    def steer_summary(name):
        cell = steer[name]
        # Random variants run once per direction; rates are means over the directions.
        repeats = N_RANDOM if name.startswith("random") else 1
        out = {}
        for group in ("failure", "retained"):
            n = cell[group + "_n"]
            if not n:
                continue
            right = cell[group + "_right"] / n
            out[group] = dict(
                n=int(n) // repeats,
                gold_attention_change=cell[group + "_mass_change"] / n,
                gold_top=cell[group + "_gold_top"] / n,
                **({"repair": right} if group == "failure" else {"damage": 1 - right}),
            )
        return out

    def knock_row(cells):
        n = sum(c[0] for c in cells)
        return dict(
            n=n,
            repair=sum(c[1] for c in cells) / n if n else None,
            gold_top_after=sum(c[2] for c in cells) / n if n else None,
        )

    heads_out = []
    for head, name in zip(heads, names):
        cell = dict(head=name)
        if parts.supported:
            splits = qk1[head]
            cell["qk1"] = dict(
                **{label: splits[label].summary() for label in LABELS},
                by_distractor={
                    k: v.summary() for k, v in sorted(qk1_distractor[head].items())
                },
                largest_drops=part_changes(
                    splits["failure_renamed"], splits["failure_original"], a.qk_top
                ),
            )
        records = qk2[head]
        cell["qk2"] = {
            label: dict(
                n=len(records[label]),
                **{k: mean_of([r.get(k) for r in records[label]]) for k in QK2_KEYS},
            )
            for label in LABELS
        }
        bins = {}
        for label in ("failure_renamed", "retained"):
            for r in records[label]:
                bins.setdefault(r["decade"], {}).setdefault(label, []).append(r)
        cell["qk2"]["by_frequency"] = {
            b: {
                label: dict(
                    n=len(rs), **{k: mean_of([r.get(k) for r in rs]) for k in QK2_KEYS}
                )
                for label, rs in bins[b].items()
            }
            for b in sorted(bins, key=decade_key)
        }
        shares = {}
        for label in LABELS:
            total = sum(qk3[head][label].values())
            shares[label] = dict(
                n=total,
                **{
                    c: qk3[head][label][c] / total if total else None
                    for c in CATEGORIES
                },
            )
        detail = qk3_detail[head]
        shares["failure_detail"] = dict(
            median_distance_top=float(np.median(detail["distance_top"]))
            if detail["distance_top"]
            else None,
            median_distance_gold=float(np.median(detail["distance_gold"]))
            if detail["distance_gold"]
            else None,
            other_variable_is_most_recent=mean_of(
                [float(x) for x in detail["most_recent_variable"]]
            ),
            top_token_more_frequent_than_gold=mean_of(
                [float(x) for x in detail["top_token_more_frequent"]]
            ),
        )
        cell["qk3"] = shares
        heads_out.append(cell)

    r = None
    if (
        len(validation[0]) > 2
        and np.std(validation[0]) > 0
        and np.std(validation[1]) > 0
    ):
        r = float(np.corrcoef(validation[0], validation[1])[0, 1])
    print(
        "split B: %d occurrences; accuracy original %.3f, renamed %.3f; %d failures"
        % (
            len(occurrences),
            n_ok["identity"] / max(1, len(occurrences)),
            n_ok["samelen"] / max(1, len(occurrences)),
            len(failures),
        ),
        flush=True,
    )
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_selection_queries=n_selection,
        n_occurrences_splitB=len(occurrences),
        acc_original_splitB=n_ok["identity"] / max(1, len(occurrences)),
        acc_renamed_splitB=n_ok["samelen"] / max(1, len(occurrences)),
        n_failures=len(failures),
        n_retained=len(retained),
        copy_heads=names,
        qk1_supported=parts.supported,
        heads=heads_out,
        knockout=dict(
            lead_head=names[0],
            all=knock_row(list(knock.values())),
            by_category={k: knock_row([v]) for k, v in sorted(knock.items())},
        ),
        qk5=dict(
            fit=dict(fit, validation_r=r, n_validation=len(validation[0])),
            n_random_directions=N_RANDOM,
            variants={name: steer_summary(name) for name in list(steer)[1:]},
        ),
        selfcheck=dict(selfcheck, **check),
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="qkfail")


if __name__ == "__main__":
    sys.exit(main())
