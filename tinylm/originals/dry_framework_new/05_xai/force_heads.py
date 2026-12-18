#!/usr/bin/env python3
"""
Forcing the copy heads to look at the name  (one checkpoint)
Paper Sec. 4.4 and Table 5 (Appendix E.1); the paper reports k = 3.

    CUDA_VISIBLE_DEVICES=0 python3 force_heads.py --pct 0.5 --seed 2345

The mirror of cumulative_ablation.py: same probes, same EVAL half, same head ranking
(read from the copy_score.py npz, i.e. the SELECTION half). Ablation takes the top-k
heads away; forcing hands them the attention row the explanation says they should have.

At the query (the last letter of the name, the position where the model must write '=')
the chosen heads' attention row is REPLACED by equal weight on a set of earlier positions,
and the head's output is recomputed exactly the way the model computes it, sum_j a_j v_j.
Nothing else in the model changes. Three conditions, for k = 1 .. --max-k:

    copy_this     the top-k copy heads  -> the delimiters after THIS name's earlier
                                           occurrences (the `targets` column of the probe)
    random_this   k random heads from the SAME layers -> the same positions
    copy_other    the top-k copy heads  -> ANOTHER name's delimiters

Measured on the OOD probes the untouched model gets wrong (it does not write '='):
    rescue_rate = the fraction that now write '='
    broke_rate  = the fraction of the probes it had right that now go wrong

Self-check: giving the chosen heads their OWN attention row must reproduce the model.
The largest logit difference and the fraction of changed predictions are written out.

Outputs (in --out-dir)
    force_pct{P}_seed{S}_summary.csv   one row per (probe file, k, condition, draw)
    force_pct{P}_seed{S}.npz           per-probe predictions, baseline and forced
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer
from copy_score import load_model, SPLIT_SEED
from ablate_heads import as_ablate_dict, stable_seed
from cumulative_ablation import ranking_from_npz

DELIMS = {"=", "?"}


# -----------------------------------------------------------------------------
# forward pass with a forced attention row at the last position
# -----------------------------------------------------------------------------
@torch.no_grad()
def forced_logits(model, inp, msk, w, by_layer, self_check):
    """Logits at the last position. For every head in `by_layer` the attention row of
    the LAST position is replaced by `w` [B, T] (rows sum to 1) and the head's output
    recomputed as sum_j w_j v_j. With self_check=True the head's own row is used
    instead, which must leave the model unchanged.

    Only the last position is touched: the model is causal, so no earlier position and
    no earlier layer can see the change, and the result is exact."""
    B, T = inp.shape
    x = model.token_embedding_table(inp)
    pos = torch.arange(T, device=inp.device)
    dist = -torch.abs(pos[None, :] - pos[:, None]).view(1, 1, T, T).float()
    causal = torch.triu(torch.full((T, T), float("-inf"), device=inp.device),
                        diagonal=1).view(1, 1, T, T)
    pad = (1.0 - msk).view(B, 1, 1, T) * -1e9
    for li, blk in enumerate(model.blocks):
        sa = blk.sa
        h = blk.ln1(x)
        q, k, v = sa.c_attn(h).split(sa.n_embd, dim=2)
        q = q.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        k = k.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        v = v.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(sa.head_size)
        att = F.softmax(s + sa.m * dist + causal + pad, dim=-1)
        y = att @ v                                          # [B, H, T, hd]
        if li in by_layer:
            y = y.clone()
            for hh in by_layer[li]:
                row = att[:, hh, -1, :] if self_check else w
                y[:, hh, -1, :] = torch.einsum("bt,btd->bd", row, v[:, hh])
        y = y.transpose(1, 2).contiguous().view(B, T, sa.n_embd)
        x = x + sa.c_proj(y)
        x = x + blk.ffwd(blk.ln2(x))
    return model.lm_head(model.ln_f(x[:, -1, :]))


@torch.no_grad()
def predict(model, items, key, heads, device, batch_size, self_check=False):
    """-> logits [n, V] at the query, with `heads` forced onto item[key] positions."""
    by_layer = as_ablate_dict(heads)
    n = len(items)
    V = model.lm_head.out_features
    out = np.zeros((n, V), dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(items[i]["ids"]))
    for b0 in range(0, n, batch_size):
        sel = order[b0:b0 + batch_size]
        seqs = [items[i]["ids"] for i in sel]
        T = max(len(s) for s in seqs)
        inp = torch.zeros((len(sel), T), dtype=torch.long, device=device)
        msk = torch.zeros((len(sel), T), dtype=torch.float32, device=device)
        w = torch.zeros((len(sel), T), dtype=torch.float32, device=device)
        for r, i in enumerate(sel):
            off = T - len(seqs[r])
            inp[r, off:] = torch.tensor(seqs[r], dtype=torch.long, device=device)
            msk[r, off:] = 1.0
            tg = items[i][key]
            if tg:
                cols = torch.tensor([off + t for t in tg], device=device)
                w[r, cols] = 1.0 / len(tg)
        out[sel] = forced_logits(model, inp, msk, w, by_layer, self_check).float().cpu().numpy()
    return out


# -----------------------------------------------------------------------------
# probes
# -----------------------------------------------------------------------------
def is_letter(t):
    return len(t) == 1 and t.isalpha()


def letter_runs(toks, end):
    """[(name, start, stop), ...] for every run of single letters ending at or before `end`."""
    runs, i = [], 0
    while i < end:
        if is_letter(toks[i]):
            j = i
            while j < len(toks) and is_letter(toks[j]):
                j += 1
            if j <= end:
                runs.append(("".join(toks[i:j]), i, j))
            i = j
        else:
            i += 1
    return runs


def other_targets(toks, name_start, name):
    """Delimiter positions of ANOTHER identifier occurring before the probe's name.
    Preference: same length as `name`, then most occurrences, then closest to the query."""
    cand = {}
    for s, _, j in letter_runs(toks, name_start):
        if s == name or j >= len(toks) or toks[j] not in DELIMS:
            continue
        cand.setdefault(s, []).append(j)
    if not cand:
        return []
    best = sorted(cand.items(),
                  key=lambda kv: (len(kv[0]) != len(name), -len(kv[1]), -max(kv[1])))
    return best[0][1]


def build_items(d, tok, block_size):
    """-> list of {ids, this, other}, plus counters."""
    items, drop = [], {"no_target": 0, "truncated_out": 0}
    for row in d.itertuples():
        toks = str(row.prefix_OOD).split(" ")
        tg = [int(x) for x in str(row.targets).split()] if str(row.targets) not in ("", "nan") else []
        if not tg:
            drop["no_target"] += 1
            items.append(None)
            continue
        ot = other_targets(toks, int(row.name_start), str(row.name_OOD))
        ids = [tok.encod_map[t] for t in toks]
        if len(ids) > block_size:                       # keep the last block_size tokens
            cut = len(ids) - block_size
            ids = ids[cut:]
            tg = [x - cut for x in tg if x - cut >= 0]
            ot = [x - cut for x in ot if x - cut >= 0]
            if not tg:
                drop["truncated_out"] += 1
                items.append(None)
                continue
        items.append({"ids": ids, "this": tg, "other": ot})
    return items, drop


def random_same_layers(heads, n_head, rng, exclude):
    """k random heads, one per layer of `heads`, avoiding every ranked head in `exclude`."""
    out = []
    for l, _ in heads:
        for _ in range(1000):
            h = int(rng.integers(n_head))
            if (l, h) not in exclude and (l, h) not in out:
                out.append((l, h))
                break
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


SUMMARY_COLS = [
    "model_pct", "model_seed", "probe_seed", "k", "condition", "draw", "heads",
    "n_probes", "n_fail", "n_rescued", "rescue_rate", "rescue_lo", "rescue_hi",
    "n_ok", "n_broke", "broke_rate",
    "base_acc_eq", "forced_acc_eq",
    "selfcheck_max_logit_diff", "selfcheck_pred_changed",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--runs-dir", "--train-dir", dest="runs_dir", default="../work/runs")
    ap.add_argument("--probe-dir", default="../work/results/copy_probes")
    ap.add_argument("--probe-seeds", nargs="+", default=["2345", "97346", "4089576"])
    ap.add_argument("--copy-dir", default="../work/results/xai/copy",
                    help="holds copy_pct{P}_seed{S}.npz, used for the head ranking")
    ap.add_argument("--out-dir", default="../work/results/xai/force")
    ap.add_argument("--max-k", type=int, default=15)
    ap.add_argument("--n-rand", type=int, default=5, help="random head sets per k")
    ap.add_argument("--n-probes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", "shard023.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"force_pct{args.pct}_seed{args.seed}"
    summ_path = os.path.join(args.out_dir, f"{tag}_summary.csv")
    if os.path.exists(summ_path):
        print(f"exists, skipping: {summ_path}")
        return

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    tok = TinypyTokenizer()
    eq_id = tok.encod_map["="]
    model, block_size = load_model(ckpt, tok.vocab_size, device)
    L, H = model.n_layer, model.n_head
    npz_path = os.path.join(args.copy_dir, f"copy_pct{args.pct}_seed{args.seed}.npz")
    print(f"pct {args.pct} seed {args.seed} | {ckpt}", flush=True)

    rows, out_npz = [], {}
    for ps in args.probe_seeds:
        t0 = time.time()
        order, scores = ranking_from_npz(npz_path, ps)
        top = order[:args.max_k]

        df = pd.read_csv(os.path.join(args.probe_dir, f"copy_probes_seed{ps}.csv"))
        if args.n_probes and len(df) > args.n_probes:       # same sample as copy_score.py
            df = df.sample(n=args.n_probes, random_state=SPLIT_SEED).reset_index(drop=True)
        uniq = np.array(sorted(df["idx"].unique()))
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(uniq))
        sel_idx = set(uniq[perm[: len(uniq) // 2]].tolist())
        d = df[~df["idx"].isin(sel_idx).to_numpy()].reset_index(drop=True)   # EVAL half

        items, drop = build_items(d, tok, block_size)
        keep = np.array([it is not None for it in items])
        items = [it for it in items if it is not None]
        has_other = np.array([bool(it["other"]) for it in items])
        n = len(items)

        ref = predict(model, items, "this", [], device, args.batch_size)
        base = ref.argmax(1)
        fail = base != eq_id
        ok = ~fail
        base_acc = float(ok.mean())

        chk = predict(model, items, "this", top, device, args.batch_size, self_check=True)
        sc_diff = float(np.abs(chk - ref).max())
        sc_chg = float((chk.argmax(1) != base).mean())

        rng = np.random.default_rng(stable_seed(args.pct, args.seed, ps))
        excl = set(top)
        print(f"  probes {ps}: n={n} (dropped {drop}) | base '=' {base_acc:.3f} | "
              f"failures {int(fail.sum())} | with another name {int(has_other.sum())} | "
              f"self-check max|dlogit| {sc_diff:.2e} pred changed {sc_chg:.4f}", flush=True)

        pred_this = np.zeros((args.max_k, n), dtype=np.int16)
        pred_other = np.zeros((args.max_k, n), dtype=np.int16)

        def add(k, cond, heads, pred, sub):
            f = fail & sub
            o = ok & sub
            nres = int((pred[f] == eq_id).sum())
            nbrk = int((pred[o] != eq_id).sum())
            lo, hi = wilson(nres, int(f.sum()))
            rows.append({
                "model_pct": args.pct, "model_seed": args.seed, "probe_seed": ps,
                "k": k, "condition": cond, "draw": -1,
                "heads": " ".join(f"L{l}H{h}" for l, h in heads),
                "n_probes": int(sub.sum()), "n_fail": int(f.sum()), "n_rescued": nres,
                "rescue_rate": nres / max(1, int(f.sum())), "rescue_lo": lo, "rescue_hi": hi,
                "n_ok": int(o.sum()), "n_broke": nbrk,
                "broke_rate": nbrk / max(1, int(o.sum())),
                "base_acc_eq": float((base[sub] == eq_id).mean()),
                "forced_acc_eq": float((pred[sub] == eq_id).mean()),
                "selfcheck_max_logit_diff": sc_diff, "selfcheck_pred_changed": sc_chg,
            })
            return rows[-1]

        allp = np.ones(n, dtype=bool)
        for k in range(1, args.max_k + 1):
            heads = order[:k]
            p_this = predict(model, items, "this", heads, device, args.batch_size).argmax(1)
            p_other = predict(model, items, "other", heads, device, args.batch_size).argmax(1)
            pred_this[k - 1] = p_this
            pred_other[k - 1] = p_other

            r1 = add(k, "copy_this", heads, p_this, allp)
            add(k, "copy_this_sub", heads, p_this, has_other)    # matched to copy_other
            r3 = add(k, "copy_other", heads, p_other, has_other)

            rr = []
            for dnum in range(args.n_rand):
                rh = random_same_layers(heads, H, rng, excl)
                p_r = predict(model, items, "this", rh, device, args.batch_size).argmax(1)
                row = add(k, "random_this", rh, p_r, allp)
                row["draw"] = dnum
                rr.append(row["rescue_rate"])
            print(f"    k={k:2d} | copy->this {r1['rescue_rate']:.3f} "
                  f"({r1['n_rescued']}/{r1['n_fail']}) | random->this {np.mean(rr):.3f} "
                  f"| copy->other {r3['rescue_rate']:.3f} | broke {r1['broke_rate']:.3f}",
                  flush=True)

        out_npz.update({
            f"p{ps}_base_pred": base.astype(np.int16),
            f"p{ps}_pred_this": pred_this, f"p{ps}_pred_other": pred_other,
            f"p{ps}_has_other": has_other, f"p{ps}_keep": keep,
            f"p{ps}_idx": d["idx"].to_numpy()[keep], f"p{ps}_k": d["k"].to_numpy()[keep],
            f"p{ps}_order": np.array(top), f"p{ps}_scores": np.array(scores[:args.max_k]),
        })
        print(f"  probes {ps} done in {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **out_npz)
    pd.DataFrame(rows, columns=SUMMARY_COLS).to_csv(summ_path, index=False)
    print(f"DONE {tag} -> {summ_path}", flush=True)


if __name__ == "__main__":
    main()