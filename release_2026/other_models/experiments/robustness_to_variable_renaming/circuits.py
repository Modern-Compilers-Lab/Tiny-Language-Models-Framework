"""Shared parts of the A3, A4 and ID-to-ID experiments.

Items and splits, head ranking, recording, forced attention and logit readout.
"""

import builtins
import keyword
import math
import random
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

SKIP_NAMES = {"self", "cls", "_"}
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class Scene:
    def __init__(self, tok, DM, texts, occs, fn_ids, views, a, device, align=False):
        self.tok, self.views, self.device = tok, tuple(views), device
        self.texts, self.occs = texts, occs
        self.max_len = a.max_len
        self.ids, self.lay = {}, {}
        # With a BOS token every text starts with it; its empty span belongs to no name.
        bos = bool(getattr(a, "bos", False))
        if bos and tok.bos_token_id is None:
            raise ValueError("--bos needs a tokenizer with a BOS token")
        start_ids = [tok.bos_token_id] if bos else []
        start_spans = [(0, 0)] if bos else []
        for v in self.views:
            enc = tok(
                [texts[v][f] for f in fn_ids],
                truncation=True,
                max_length=a.max_len - len(start_ids),
                return_offsets_mapping=True,
                add_special_tokens=False,
            )
            self.ids[v] = {
                f: start_ids + enc["input_ids"][j] for j, f in enumerate(fn_ids)
            }
            self.lay[v] = {
                f: DM.token_layout(
                    texts[v][f],
                    start_spans + [tuple(o) for o in enc["offset_mapping"][j]],
                    occs[f][v],
                )[1]
                for j, f in enumerate(fn_ids)
            }
        first = self.views[0]
        self.items = {}
        for f in fn_ids:
            seen, kept = set(), []
            for oi, (_, _, k) in enumerate(occs[f][first]):
                if k in seen and all(
                    self.lay[v][f][oi]["name_ok"]
                    and self.lay[v][f][oi]["cover"][0] >= 1
                    and self.lay[v][f][oi]["cover"][-1] + 1 < len(self.ids[v][f])
                    for v in self.views
                ):
                    kept.append(oi)
                seen.add(k)
            self.items[f] = kept
        perm = np.random.default_rng(a.split_seed).permutation(len(fn_ids))
        self.split_a = {fn_ids[i] for i in perm[: len(fn_ids) // 2]}
        self.order = [
            f
            for f in sorted(fn_ids, key=lambda f: len(self.ids[first][f]), reverse=True)
            if self.items[f]
        ]
        if not self.order:
            raise ValueError(
                "No eligible repeated-name items; increase n/max_len or check tokenizer/corpus"
            )
        if not any(f in self.split_a for f in self.order) or all(
            f in self.split_a for f in self.order
        ):
            raise ValueError("Empty selection/evaluation split")

    def part(self, name):
        return [f for f in self.order if (f in self.split_a) == (name == "A")]

    def occurrences(self, part):
        return [(f, oi) for f in self.part(part) for oi in self.items[f]]

    def cover(self, view, f, oi):
        return self.lay[view][f][oi]["cover"]

    def query(self, view, f, oi):
        return self.cover(view, f, oi)[0] - 1

    def gold(self, view, f, oi):
        return self.ids[view][f][self.cover(view, f, oi)[0]]

    def name(self, view, f, oi):
        x, y, _ = self.occs[f][view][oi]
        return self.texts[view][f][x:y]

    def answers(self, view, f, oi, same=True):
        """First tokens of earlier occurrences of the same variable, or of the others."""
        k = self.occs[f][view][oi][2]
        return [
            self.lay[view][f][j]["cover"][0]
            for j in range(oi)
            if (self.occs[f][view][j][2] == k) == same and self.lay[view][f][j]["cover"]
        ]

    def inputs(self, view, functions):
        size = max(len(self.ids[view][f]) for f in functions)
        pad = self.tok.pad_token_id
        ids = torch.full((len(functions), size), pad, dtype=torch.long)
        mask = torch.zeros((len(functions), size), dtype=torch.long)
        for j, f in enumerate(functions):
            row = self.ids[view][f]
            ids[j, : len(row)] = torch.tensor(row)
            mask[j, : len(row)] = 1
        return ids.to(self.device), mask.to(self.device)

    def target_rows(self, view, chunk, size, same=True):
        rows = torch.zeros((len(chunk), size), device=self.device)
        for j, (f, oi) in enumerate(chunk):
            targets = self.answers(view, f, oi, same)
            if targets:
                rows[j, targets] = 1.0 / len(targets)
        return rows

    def queries(self, view, chunk):
        return torch.tensor(
            [self.query(view, f, oi) for f, oi in chunk], device=self.device
        )


def rank_copy_heads(scene, model, layout, view, batch):
    """Heads by mean attention on the answer positions, measured on half A of a view."""
    total, n = np.zeros((layout.L, layout.H)), 0
    part = scene.part("A")
    for s0 in range(0, len(part), batch):
        functions = part[s0 : s0 + batch]
        ids, mask = scene.inputs(view, functions)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        attention = torch.stack(out.attentions, 1).float()
        for j, f in enumerate(functions):
            for oi in scene.items[f]:
                targets = scene.answers(view, f, oi)
                if targets:
                    q = scene.query(view, f, oi)
                    total += attention[j, :, :, q, targets].sum(-1).cpu().numpy()
                    n += 1
    scores = total / max(n, 1)
    ranked = sorted(
        ((float(scores[l, h]), l, h) for l in range(layout.L) for h in range(layout.H)),
        reverse=True,
    )
    return ranked, n


def random_controls(top, k, layout, seed):
    """k heads outside the top k, from the same layers when a layer has a free head."""
    rng = np.random.default_rng(seed)
    taken, picked = set(top[:k]), []
    for l, _ in top[:k]:
        free = [h for h in range(layout.H) if (l, h) not in taken]
        if free:
            head = (l, int(rng.choice(free)))
        else:
            head = next(
                (ll, hh)
                for ll in range(layout.L)
                for hh in range(layout.H)
                if (ll, hh) not in taken
            )
        taken.add(head)
        picked.append(head)
    return picked


class Recording:
    def __init__(self):
        self.resid, self.head_inputs, self.attn_out, self.mlp_out = {}, {}, {}, {}
        self.values, self.final = {}, None


@contextmanager
def recording(layout):
    """Record residual stream, head outputs, MLP outputs and value vectors of a forward pass."""
    rec, handles = Recording(), []

    def final(mod, args):
        rec.final = args[0].detach()

    handles.append(layout.final_norm.register_forward_pre_hook(final))
    handles += layout.value_hooks(lambda l, v: rec.values.__setitem__(l, v.detach()))
    for l in range(layout.L):

        def norm(mod, args, l=l):
            rec.resid[l] = args[0].detach()

        def proj_in(mod, args, l=l):
            rec.head_inputs[l] = args[0].detach()

        def proj_out(mod, args, out, l=l):
            rec.attn_out[l] = out.detach()

        def mlp(mod, args, out, l=l):
            rec.mlp_out[l] = out.detach()

        handles.append(layout.input_norms[l].register_forward_pre_hook(norm))
        handles.append(layout.projections[l].register_forward_pre_hook(proj_in))
        handles.append(layout.projections[l].register_forward_hook(proj_out))
        handles.append(layout.mlps[l].register_forward_hook(mlp))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


@contextmanager
def forcing(layout, rows, pos):
    """Recompute heads at one position per batch row from the given attention rows.

    rows maps (layer, head) to [batch, tokens]. As in force.py, each head output is the row
    applied to the model's own value vectors; the layers above are recomputed.
    """
    layers = {l for l, _ in rows}
    values = {}
    handles = layout.value_hooks(
        lambda l, v: values.__setitem__(l, v) if l in layers else None
    )
    D = layout.D
    for l in layers:
        heads = [h for ll, h in rows if ll == l]

        def pre(mod, args, l=l, heads=heads):
            x = args[0].clone()
            b = torch.arange(x.shape[0], device=x.device)
            for h in heads:
                w = rows[(l, h)]
                x[b, pos, h * D : (h + 1) * D] = torch.einsum(
                    "bt,btd->bd", w, values[l][:, : w.shape[1], h, :]
                )
            return (x,) + tuple(args[1:])

        handles.append(layout.projections[l].register_forward_pre_hook(pre))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class Readout:
    """The final norm and unembedding as a linear map, with the norm's scale held fixed.

    With the scale of a real run, the components of the final residual stream sum exactly to
    the logits, which is what makes direct logit attribution a decomposition.
    """

    def __init__(self, model, layout):
        self.norm = layout.final_norm
        self.unembed = model.get_output_embeddings()
        self.centered = isinstance(self.norm, torch.nn.LayerNorm)

    def scale(self, resid):
        if self.centered:
            variance = resid.var(-1, keepdim=True, unbiased=False)
            return torch.sqrt(variance + self.norm.eps)
        eps = self.norm.variance_epsilon
        return torch.sqrt(resid.pow(2).mean(-1, keepdim=True) + eps)

    def logits(self, component, scale=1.0):
        x = component
        if self.centered:
            x = x - x.mean(-1, keepdim=True)
        return (x / scale * self.norm.weight) @ self.unembed.weight.T

    def offset(self):
        out = 0.0
        if self.centered and self.norm.bias is not None:
            out = self.norm.bias @ self.unembed.weight.T
        if self.unembed.bias is not None:
            out = out + self.unembed.bias
        return out


@torch.no_grad()
def decomposition_error(layout, readout, rec, logits, bidx, q):
    """Largest differences when rebuilding the residual stream and the logits from components."""
    total = rec.resid[0].clone()
    heads_error = 0.0
    for l in range(layout.L):
        total += rec.attn_out[l] + rec.mlp_out[l]
        rebuilt = sum(
            layout.head_output(
                l, h, rec.head_inputs[l][..., h * layout.D : (h + 1) * layout.D]
            )
            for h in range(layout.H)
        )
        bias = layout.projections[l].bias
        if bias is not None:
            rebuilt = rebuilt + bias
        heads_error = max(heads_error, float((rebuilt - rec.attn_out[l]).abs().max()))
    resid_error = float((total - rec.final).abs().max())
    scale = readout.scale(rec.final[bidx, q])
    read = readout.logits(rec.final[bidx, q], scale) + readout.offset()
    logit_error = float((read - logits[bidx, q]).abs().max())
    return dict(
        residual=resid_error,
        heads=heads_error,
        logits=logit_error,
        tolerance=1e-2,
        # Largest entry of the stream: in large models a few positions (the BOS token) have
        # entries in the hundreds, and float32 sums of 30 layers are exact to about 1e-5 of that.
        magnitude=float(rec.final.abs().max()),
    )


def check_decomposition(result):
    stream = max(result["tolerance"], 1e-4 * result.get("magnitude", 0.0))
    if max(result["residual"], result["heads"]) > stream or result["logits"] > result["tolerance"]:
        raise ValueError(f"Residual stream decomposition failed: {result}")


def rank_of(scores, index):
    """1-based rank of index[b] in each row of scores [batch, n]."""
    own = scores.gather(1, index.unsqueeze(1))
    return (scores > own).sum(1) + 1


def decade(count):
    """Frequency bin of a training count: "0", "1e0", "1e1", ..."""
    return "0" if count <= 0 else "1e%d" % math.floor(math.log10(count))


def decade_key(label):
    return -1 if label == "0" else int(label[2:])


def wilson_free_rate(k, n):
    return dict(k=int(k), n=int(n), rate=k / n if n else None)


def load_token_counts(a, tok):
    if not getattr(a, "lexicon", None):
        raise ValueError("This experiment needs --lexicon, for training frequencies")
    path = Path(a.lexicon) / "token_counts.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run lexicon.py with --tokenizer and list this "
            "model's training JSONL first"
        )
    counts = np.load(path)
    if len(counts) < len(tok):
        raise ValueError("token_counts.npy was built with a different tokenizer")
    return counts


def frequent_names(lexicon, size):
    """The most frequent variable names of the training data that can replace a local."""
    excluded = set(dir(builtins)) | set(keyword.kwlist) | SKIP_NAMES
    excluded |= set(getattr(sys, "stdlib_module_names", ()))
    names = [
        n
        for n in sorted(lexicon.variables, key=lambda x: (-lexicon.variables[x], x))
        if n not in excluded and not (n.startswith("__") and n.endswith("__"))
    ]
    if not names:
        raise ValueError("The lexicon has no usable variable names")
    return names[:size]


def reserved_names(rec):
    """Every word of a function, so that a new name can only be copied from its renamed uses."""
    return set(WORD.findall(rec["src"])) | set(rec["names"]) | set(rec["others"])


def familiar_mapping(rec, pool, rng):
    """Same-length frequent names for the locals of one function, or None on a collision."""
    taken = reserved_names(rec)
    by_length = {}
    for name in pool:
        by_length.setdefault(len(name), []).append(name)
    mapping = {}
    for old in rec["names"]:
        lengths = sorted(by_length, key=lambda n: (abs(n - len(old)), n))
        new = None
        for length in lengths:
            free = [n for n in by_length[length] if n not in taken]
            if free:
                new = rng.choice(free)
                break
        if new is None:
            return None
        mapping[old] = new
        taken.add(new)
    return mapping


def load_recs(a, W):
    import json

    with open(Path(W.CACHE) / "real6_corpus.json") as f:
        recs = json.load(f)["recs"][: a.n]
    return {r["src"]: r for r in recs}


def add_view(name, mapper, texts, occs, orig, recs, W, DM, seed):
    """Add a renamed view to the output of real6_occs; functions that fail are removed."""
    texts[name] = dict(enumerate(texts["identity"]))
    dropped = 0
    for f in list(occs):
        rec = recs[orig[f]]
        rng = random.Random(DM.hash_seed(name, seed, rec["src"]))
        mapping = mapper(rec, rng)
        view = None
        if mapping is not None:
            view = W._real6_apply(rec["src"], mapping)
            if not W._alpha_ok(rec["src"], view, mapping):
                view = None
        spans = DM.occurrences(orig[f], view, rec["names"]) if view else None
        same = (
            spans is not None
            and [k for _, _, k in spans] == [k for _, _, k in occs[f]["identity"]]
            and DM.segments(view, spans) == DM.segments(orig[f], occs[f]["identity"])
        )
        if not same:
            del occs[f]
            dropped += 1
            continue
        texts[name][f] = view
        occs[f][name] = spans
    return dropped
