"""Pointer: do the copy heads fail to retrieve a name, or do they hedge among variables?

At the first token of a name the model cannot match anything: the name is not written yet.
This module treats the copy heads as a pointer over the variables of the function and
records, for every scored item and every candidate variable, the attention it receives, the
logit its first token gets directly from that attention, its final logit and its logit when
no variable can be copied (every variable token hidden). It then edits the attention of the
copy heads without using the answer (sharper, variables only, the head's own first choice)
and with it (the paper's forced attention, and mixtures towards it), at the scored items and
at control positions where no variable follows.

Writes results/pointer.json (summary) and results/pointer_items.npz (all records).
"""

import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import env
import numpy as np
import pointer_analysis as PA
import roles as R
from adapter import load_model, select_heads, source_label
from circuits import (
    Readout,
    Scene,
    check_decomposition,
    decomposition_error,
    forcing,
    load_recs,
    rank_copy_heads,
    recording,
)
from features import assigned_offsets
from qkfail import Kinds

VIEWS = ("identity", "samelen")
KIND_INDEX = {k: i for i, k in enumerate(R.KINDS)}
PRED_KINDS = ("gold", "other_candidate", "other_identifier", "not_identifier")


def hiding_mask(hidden, dtype):
    """Additive attention mask [batch, 1, query, key]: causal, and a position p with
    hidden[b, p] is invisible to every position after p. Works for every architecture."""
    import torch

    T = hidden.shape[1]
    index = torch.arange(T, device=hidden.device)
    later = index[:, None] > index[None, :]
    causal = index[:, None] >= index[None, :]
    allowed = causal[None] & ~(hidden[:, None, :] & later[None])
    mask = torch.zeros(hidden.shape[0], 1, T, T, dtype=dtype, device=hidden.device)
    return mask.masked_fill(~allowed[:, None], torch.finfo(dtype).min)


def tokens_here(tok, text, x, names):
    """The first token each name would have if written at character x of text.

    None when that token does not start at x (it also covers characters before the name).
    """
    enc = tok(
        [text[:x] + name for name in names],
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    out = []
    for ids, offsets in zip(enc["input_ids"], enc["offset_mapping"]):
        k = len(ids) - 1
        while k > 0 and offsets[k - 1][1] > x:
            k -= 1
        a, b = offsets[k]
        piece = text[a:x] if b > x else ""
        # Leading whitespace belongs to the token; anything else before x is a straddle.
        out.append(ids[k] if b > x and not piece.strip() else None)
    return out


def gather_candidates(scene, view, f, earlier):
    """Variables seen in the occurrences `earlier`, in order of first appearance."""
    by_key = {}
    for j in earlier:
        cover = scene.lay[view][f][j]["cover"]
        if not cover:
            continue
        x, y, key = scene.occs[f][view][j]
        cand = by_key.setdefault(
            key,
            dict(key=key, first=[], pieces=[], occ=[], name=scene.texts[view][f][x:y]),
        )
        cand["first"].append(cover[0])
        cand["pieces"] += cover[1:]
        cand["occ"].append(j)
    return list(by_key.values())


def item_queries(scene, view, chunk):
    out = []
    for f, oi in chunk:
        cands = gather_candidates(scene, view, f, range(oi))
        own = scene.occs[f][view][oi][2]
        out.append(
            dict(
                f=f,
                oi=oi,
                q=scene.query(view, f, oi),
                gold=scene.gold(view, f, oi),
                cands=cands,
                gold_c=[c["key"] for c in cands].index(own),
                x=scene.occs[f][view][oi][0],
            )
        )
    return out


def control_queries(scene, view, functions, per_function, seed):
    """Positions where the next token is not part of a local variable, after at least one
    variable has been written."""
    out = []
    for f in functions:
        lay = scene.lay[view][f]
        covered = {p for o in lay for p in o["cover"]}
        firsts = [o["cover"][0] for o in lay if o["cover"]]
        if not firsts:
            continue
        size = len(scene.ids[view][f])
        free = [p for p in range(min(firsts) + 1, size - 1) if p + 1 not in covered]
        rng = random.Random("%s|%s|%s" % (seed, view, f))
        for p in sorted(rng.sample(free, min(per_function, len(free)))):
            earlier = [j for j, o in enumerate(lay) if o["cover"] and o["cover"][-1] <= p]
            cands = gather_candidates(scene, view, f, earlier)
            if cands:
                out.append(
                    dict(f=f, oi=-1, q=p, gold=scene.ids[view][f][p + 1], cands=cands, gold_c=-1)
                )
    return out


def logit_stats(logits, gold):
    """Right, log-probability of the correct token, and its logit minus the best other."""
    import torch

    own = logits.gather(1, gold[:, None])[:, 0]
    mask = torch.nn.functional.one_hot(gold, logits.shape[1]).bool()
    best = logits.masked_fill(mask, float("-inf")).max(1).values
    logp = torch.log_softmax(logits, -1).gather(1, gold[:, None])[:, 0]
    return (logits.argmax(-1) == gold).cpu().numpy(), logp.cpu().numpy(), (own - best).cpu().numpy()


class Meter:
    """Forward passes and attention edits at one query position per batch row."""

    def __init__(self, scene, model, layout, tok, ranked, ks, device):
        self.scene, self.model, self.layout, self.tok = scene, model, layout, tok
        self.device = device
        self.readout = Readout(model, layout)
        self.unembed = model.get_output_embeddings().weight.detach()
        self.norm_weight = self.readout.norm.weight.detach()
        self.proj = [
            p.weight.detach().reshape(layout.E, layout.H, layout.D) for p in layout.projections
        ]
        self.ranked = ranked
        self.ks = ks
        self.kinds = Kinds(tok)
        self.dtype = next(model.parameters()).dtype
        self.interventions = list(PA.INTERVENTIONS)

    def plain(self, view, queries):
        import torch

        ids, mask = self.scene.inputs(view, [x["f"] for x in queries])
        bidx = torch.arange(len(queries), device=ids.device)
        q = torch.tensor([x["q"] for x in queries], device=ids.device)
        gold = torch.tensor([x["gold"] for x in queries], device=ids.device)
        with recording(self.layout) as rec, torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, output_attentions=True)
        att = torch.stack([w[bidx, :, q, :] for w in out.attentions], 1).float()
        return SimpleNamespace(
            ids=ids,
            mask=mask,
            bidx=bidx,
            q=q,
            gold=gold,
            rec=rec,
            att=att,
            logits=out.logits[bidx, q].float(),
            full=out.logits,
        )

    def hidden(self, run, hide):
        """Logits at the queries when the positions in `hide` are invisible afterwards."""
        import torch

        with torch.no_grad():
            out = self.model(input_ids=run.ids, attention_mask=hiding_mask(hide, self.dtype))
        return out.logits[run.bidx, run.q].float()

    def forced(self, run, rows):
        import torch

        with forcing(self.layout, rows, run.q), torch.no_grad():
            logits = self.model(input_ids=run.ids, attention_mask=run.mask).logits
        return logits[run.bidx, run.q].float()

    def positions(self, run, queries, which):
        """Boolean rows [batch, token]: first tokens of the candidates ("first"), every token
        of them ("all") or of the correct variable only ("own")."""
        import torch

        rows = torch.zeros(run.ids.shape, dtype=torch.bool, device=run.ids.device)
        for j, x in enumerate(queries):
            for c, cand in enumerate(x["cands"]):
                if which == "own" and c != x["gold_c"]:
                    continue
                rows[j, cand["first"]] = True
                if which != "first":
                    rows[j, cand["pieces"]] = True
        return rows

    def edits(self, run, queries, cand_att, k, oracle):
        """Attention rows of the k highest-ranked copy heads under every intervention."""
        import torch

        heads = self.ranked[:k]
        base = {head: run.att[:, head[0], head[1], :] for head in heads}
        first = self.positions(run, queries, "first").float()
        choice = []
        chosen = torch.zeros_like(first)
        for j, x in enumerate(queries):
            score = sum(cand_att[j][:, l, h] for l, h in heads)
            c = int(score.argmax())
            choice.append(c)
            positions = x["cands"][c]["first"]
            chosen[j, positions] = 1.0 / len(positions)
        out = {}
        for name in self.interventions:
            if oracle is None and (name == "oracle" or name.startswith("mix")):
                continue
            rows = {}
            for head in heads:
                row = base[head]
                if name.startswith("sharp"):
                    new = row.clamp_min(0) ** float(name[5:])
                    new = new / new.sum(-1, keepdim=True)
                elif name == "varsonly":
                    new = row * first
                    total = new.sum(-1, keepdim=True)
                    uniform = first / first.sum(-1, keepdim=True)
                    new = torch.where(total > 1e-12, new / total.clamp_min(1e-12), uniform)
                elif name == "selfforce":
                    new = chosen
                elif name == "oracle":
                    new = oracle
                else:
                    weight = float(name[3:]) / 100
                    new = (1 - weight) * row + weight * oracle
                rows[head] = new
            out[name] = rows
        return out, choice

    def candidates(self, run, queries, hid):
        """Per item: attention [cand, layer, head], direct logit from that attention to the
        candidate's own token, and the candidate's logits with and without the variables."""
        import torch

        lay = self.layout
        att_out, dla_out, logit_out, hid_out = [], [], [], []
        weight = self.norm_weight
        for j, x in enumerate(queries):
            cands = x["cands"]
            M = torch.zeros(len(cands), run.ids.shape[1], device=run.ids.device)
            for c, cand in enumerate(cands):
                M[c, cand["first"]] = 1.0
            a = run.att[j]
            att = torch.einsum("ct,lht->clh", M, a)
            att_out.append(att)
            toks = x.get("toks")
            if toks is None:
                dla_out.append(None)
                logit_out.append(None)
                hid_out.append(None)
                continue
            valid = torch.tensor([t is not None for t in toks], device=run.ids.device)
            tt = torch.tensor([t if t is not None else 0 for t in toks], device=run.ids.device)
            scale = self.readout.scale(run.rec.final[j, x["q"]]).detach()
            r = self.unembed[tt] * weight / scale
            if self.readout.centered:
                r = r - r.mean(-1, keepdim=True)
            dla = torch.empty(len(cands), lay.L, lay.H, device=run.ids.device)
            for l in range(lay.L):
                mixed = torch.einsum("ct,ht,thd->chd", M, a[l], run.rec.values[l][j].float())
                dla[:, l] = torch.einsum("chd,ehd,ce->ch", mixed, self.proj[l], r)
            nan = torch.full((), float("nan"), device=run.ids.device)
            dla_out.append(torch.where(valid[:, None, None], dla, nan))
            logit_out.append(torch.where(valid, run.logits[j, tt], nan))
            hid_out.append(torch.where(valid, hid[j, tt], nan) if hid is not None else None)
        return att_out, dla_out, logit_out, hid_out

    def selfcheck(self, run, queries):
        """Empty edits must reproduce the model, and attention times values the head outputs."""
        import torch

        lay = self.layout
        empty = torch.zeros(run.ids.shape, dtype=torch.bool, device=run.ids.device)
        null_mask = float((self.hidden(run, empty) - run.logits).abs().max())
        hide = self.positions(run, queries, "all")
        hidden = self.hidden(run, hide)
        swapped = run.ids.clone()
        noise = torch.randint(0, len(self.tok), swapped.shape, generator=torch.Generator().manual_seed(0))
        # The token at the decision is never replaced: with some tokenizers it also covers the
        # end of the variable written just before (as in "a," followed by a name), and the
        # decision reads its own token whatever is hidden.
        change = hide.clone()
        change[run.bidx, run.q] = False
        swapped[change] = noise.to(swapped.device)[change]
        with torch.no_grad():
            other = self.model(input_ids=swapped, attention_mask=hiding_mask(hide, self.dtype))
        invariance = float((other.logits[run.bidx, run.q].float() - hidden).abs().max())
        heads = self.ranked[: max(self.ks)]
        own = {head: run.att[:, head[0], head[1], :] for head in heads}
        null_force = float((self.forced(run, own) - run.logits).abs().max())
        rebuilt = 0.0
        for l in range(lay.L):
            mixed = torch.einsum("bht,bthd->bhd", run.att[:, l], run.rec.values[l].float())
            real = run.rec.head_inputs[l][run.bidx, run.q].float().reshape(-1, lay.H, lay.D)
            rebuilt = max(rebuilt, float((mixed - real).abs().max()))
        decomposition = decomposition_error(
            lay, self.readout, run.rec, run.full.float(), run.bidx, run.q
        )
        check_decomposition(decomposition)
        check = dict(
            null_mask_logit_error=null_mask,
            hidden_tokens_change_decision_logits=invariance,
            hidden_positions_checked=int(hide.sum()),
            null_force_logit_error=null_force,
            attention_times_values_error=rebuilt,
            decomposition=decomposition,
        )
        # Models with very large stream entries (see decomposition_error) repeat a forward
        # pass less exactly in float32; the limit follows.
        loose = decomposition["magnitude"] > 100
        if max(null_mask, invariance, null_force) > (2e-2 if loose else 2e-3) or rebuilt > (
            1e-2 if loose else 1e-3
        ):
            raise ValueError(f"Pointer self-check failed: {check}")
        return check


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
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    ranked = select_heads(ranked, a, layout)
    ks = sorted(a.ks)
    heads = [(l, h) for _, l, h in ranked[: max(max(ks), 16)]]
    print("copy heads (split A, %d queries): %s" % (n_selection, heads[: max(ks)]), flush=True)
    meter = Meter(scene, model, layout, tok, heads, ks, dev)
    names = meter.interventions

    kinds = {
        f: R.source_roles(recs[orig[f]]["src"], recs[orig[f]]["names"]) for f in scene.order
    }
    written = {}
    for view in VIEWS:
        for f in scene.order:
            offsets = assigned_offsets(DM, scene.texts[view][f])
            written[view, f] = [x in offsets for x, _, _ in scene.occs[f][view]]

    store = {view: {} for view in VIEWS}
    selfcheck = {}
    token_check = dict(gold_retokenized=0, gold_mismatch=0, candidates=0, straddling=0)

    def push(view, name, value):
        store[view].setdefault(name, []).append(value)

    def interventions(view, run, queries, cand_att, prefix, oracle):
        right = np.zeros((len(queries), len(ks), len(names)), dtype=bool)
        logp = np.full((len(queries), len(ks), len(names)), np.nan, dtype=np.float32)
        margin = np.full_like(logp, np.nan)
        choice = np.zeros((len(queries), len(ks)), dtype=np.int16)
        for ki, k in enumerate(ks):
            edits, chosen = meter.edits(run, queries, cand_att, k, oracle)
            choice[:, ki] = chosen
            for ni, name in enumerate(names):
                if name not in edits:
                    continue
                r, lp, m = logit_stats(meter.forced(run, edits[name]), run.gold)
                right[:, ki, ni], logp[:, ki, ni], margin[:, ki, ni] = r, lp, m
        push(view, prefix + "int_right", right)
        push(view, prefix + "int_logp", logp)
        push(view, prefix + "int_margin", margin)
        push(view, prefix + "self_choice", choice)

    def pred_kind(pred, gold, cand_tokens):
        if pred == gold:
            return 0
        if pred in cand_tokens:
            return 1
        return 2 if meter.kinds(pred) == "identifier" else 3

    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        for view in VIEWS:
            queries = item_queries(scene, view, chunk)
            for x in queries:
                text = scene.texts[view][x["f"]]
                x["toks"] = tokens_here(tok, text, x["x"], [c["name"] for c in x["cands"]])
                token_check["gold_retokenized"] += 1
                token_check["gold_mismatch"] += x["toks"][x["gold_c"]] != x["gold"]
                token_check["candidates"] += len(x["toks"])
                token_check["straddling"] += sum(t is None for t in x["toks"])
                # The scored token is the one in the text, whatever the retokenization says.
                x["toks"][x["gold_c"]] = x["gold"]
            run = meter.plain(view, queries)
            if s0 == 0:
                selfcheck[view] = meter.selfcheck(run, queries)
            hid = meter.hidden(run, meter.positions(run, queries, "all"))
            own = meter.hidden(run, meter.positions(run, queries, "own"))
            att, dla, logit, hid_logit = meter.candidates(run, queries, hid)
            right, logp, margin = logit_stats(run.logits, run.gold)
            h_right, h_logp, h_margin = logit_stats(hid, run.gold)
            o_right, o_logp, o_margin = logit_stats(own, run.gold)
            probs = torch.softmax(run.logits, -1)
            hid_probs = torch.softmax(hid, -1)
            pred, hid_pred = run.logits.argmax(-1).tolist(), hid.argmax(-1).tolist()
            decode = tok.decode
            for j, x in enumerate(queries):
                f, oi, cands = x["f"], x["oi"], x["cands"]
                valid = sorted({t for t in x["toks"] if t is not None})
                index = torch.tensor(valid, device=run.ids.device)
                masked = run.logits[j].clone()
                masked[index] = float("-inf")
                hid_masked = hid[j].clone()
                hid_masked[index] = float("-inf")
                gold_text = decode([x["gold"]]).strip()
                tokens = scene.ids[view][f]
                item = dict(
                    fn=f,
                    occ=oi,
                    q=x["q"],
                    n_cand=len(cands),
                    gold_c=x["gold_c"],
                    n_locals=len(recs[orig[f]]["names"]),
                    gold_tok=x["gold"],
                    prev_tok=tokens[x["q"]],
                    gold_written=written[view, f][oi],
                    same_token=any(
                        decode([tokens[p]]).strip() == gold_text
                        for p in cands[x["gold_c"]]["first"]
                    ),
                    right=right[j],
                    logp=logp[j],
                    margin=margin[j],
                    pred_kind=pred_kind(pred[j], x["gold"], valid),
                    p_cands=float(probs[j, index].sum()),
                    best_out=float(masked.max()),
                    gold_logit=float(run.logits[j, x["gold"]]),
                    hid_right=h_right[j],
                    hid_logp=h_logp[j],
                    hid_margin=h_margin[j],
                    hid_pred_kind=pred_kind(hid_pred[j], x["gold"], valid),
                    hid_p_cands=float(hid_probs[j, index].sum()),
                    hid_best_out=float(hid_masked.max()),
                    hid_gold_logit=float(hid[j, x["gold"]]),
                    own_right=o_right[j],
                    own_logp=o_logp[j],
                    own_margin=o_margin[j],
                )
                for key, value in item.items():
                    push(view, key, value)
                line_start = scene.texts[view][f].rfind("\n", 0, x["x"])
                for c, cand in enumerate(cands):
                    flags = [written[view, f][o] for o in cand["occ"]]
                    last = scene.occs[f][view][cand["occ"][-1]]
                    row = dict(
                        is_gold=c == x["gold_c"],
                        tok=-1 if x["toks"][c] is None else x["toks"][c],
                        n_occ=len(cand["first"]),
                        dist_last=x["q"] - max(cand["first"]),
                        dist_first=x["q"] - min(cand["first"]),
                        kind=KIND_INDEX.get(R.kind(kinds[f].get(cand["key"], "other")), len(KIND_INDEX)),
                        last_written=flags[-1],
                        n_written=sum(flags),
                        same_line=last[0] > line_start,
                    )
                    for key, value in row.items():
                        push(view, "c_" + key, value)
                push(view, "c_att", att[j].cpu().numpy().astype(np.float16))
                push(view, "c_dla", dla[j].cpu().numpy().astype(np.float16))
                push(view, "c_logit", logit[j].cpu().numpy().astype(np.float32))
                push(view, "c_hid_logit", hid_logit[j].cpu().numpy().astype(np.float32))
            oracle = scene.target_rows(view, chunk, run.ids.shape[1])
            interventions(view, run, queries, att, "", oracle)
            del run
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    # Control positions: the same edits where no variable follows.
    for view in VIEWS:
        controls = control_queries(scene, view, scene.part("B"), a.pointer_controls, a.seed)
        for s0 in range(0, len(controls), a.batch):
            queries = controls[s0 : s0 + a.batch]
            run = meter.plain(view, queries)
            att, _, _, _ = meter.candidates(run, queries, None)
            right, logp, _ = logit_stats(run.logits, run.gold)
            for j, x in enumerate(queries):
                row = dict(
                    fn=x["f"],
                    q=x["q"],
                    next_tok=x["gold"],
                    next_kind=("delimiter", "identifier", "other").index(meter.kinds(x["gold"])),
                    n_cand=len(x["cands"]),
                    right=right[j],
                    logp=logp[j],
                )
                for key, value in row.items():
                    push(view, "x_" + key, value)
                push(view, "x_var_att", att[j].sum(0).cpu().numpy().astype(np.float16))
            interventions(view, run, queries, att, "x_", None)
            del run
        print(
            "  %s: %d control positions (%.1f min)" % (view, len(controls), (time.time() - t0) / 60),
            flush=True,
        )

    if token_check["gold_mismatch"] > 0.002 * token_check["gold_retokenized"]:
        raise ValueError(f"Candidate tokens do not match the text: {token_check}")

    arrays = dict(
        heads=np.array(heads, dtype=np.int16),
        ks=np.array(ks, dtype=np.int16),
        interventions=np.array(names),
        views=np.array(VIEWS),
        shape=np.array([layout.L, layout.H], dtype=np.int16),
    )
    stacked = ("c_att", "c_dla", "c_logit", "c_hid_logit")
    for view in VIEWS:
        for key, values in store[view].items():
            if key in stacked or key.endswith(("int_right", "int_logp", "int_margin", "self_choice")):
                value = np.concatenate(values)
            elif key == "x_var_att":
                value = np.stack(values)
            else:
                value = np.array(values)
            arrays[view + "." + key] = value
    folder = Path(os.environ["RENAMING_WORK"]) / "results"
    np.savez_compressed(folder / "pointer_items.npz", **arrays)
    summary = PA.analyze(arrays)
    for view in VIEWS:
        print(
            "%s: accuracy %.3f; pointer picks the variable %.3f (chance %.3f); "
            "accuracy with every variable hidden %.3f"
            % (
                view,
                summary[view]["accuracy"],
                summary[view]["pointer"]["k%d" % ks[0]]["top1"],
                summary[view]["chance"],
                summary[view]["hidden_all"]["accuracy"],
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
        copy_heads=["L%d.H%d" % head for head in heads],
        ks=ks,
        interventions=names,
        items_file="pointer_items.npz",
        summary=summary,
        selfcheck=dict(selfcheck, tokens=token_check),
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="pointer")


if __name__ == "__main__":
    sys.exit(main())
