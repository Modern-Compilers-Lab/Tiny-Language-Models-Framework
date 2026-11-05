#!/usr/bin/env python3
"""
Does zeroing the copy heads break the name-boundary decision?  (one checkpoint)
Paper Sec. 4.3, Fig. 4.

    CUDA_VISIBLE_DEVICES=0 python3 ablate_heads.py --pct 10 --seed 2345

Same probes as copy_score.py, EVAL HALF only (the half the heads were NOT selected on).
One number per condition: the fraction of probes where the model's next token is '='.

    baseline   untouched model
    ablated    this model's own TOP-3 copy heads zeroed (read from the copy summary)
    random     --n-rand draws of 3 other heads, zeroed the same way

Baseline and ablated are measured on OOD and ID prefixes; the random draws on OOD only
(ID is the control for the selected set, and 50 extra ID passes buy nothing).

Zeroing a head = its slice of the attention output is set to 0 before the output
projection, so the head contributes nothing to the residual stream at any position.

Outputs (in --out-dir)
    ablate_pct{P}_seed{S}_summary.csv   one row per probe file
    ablate_pct{P}_seed{S}.npz           every random draw's heads and accuracy
"""

import argparse
import math
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer
from copy_score import GPT, load_model, SPLIT_SEED

K_ABLATE = 3


def stable_seed(*parts):
    """Deterministic RNG seed for the random-head controls. (Python's hash() of a
    string is salted per process, so it cannot be used to seed reproducibly.)"""
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


@torch.no_grad()
def forward_last_ablated(model, idx, mask, ablate):
    """Logits at the last position, with `ablate` = {layer: [heads]} zeroed."""
    B, T = idx.shape
    x = model.token_embedding_table(idx)
    pos = torch.arange(T, device=idx.device)
    dist = -torch.abs(pos[None, :] - pos[:, None]).view(1, 1, T, T).float()
    causal = torch.triu(torch.full((T, T), float("-inf"), device=idx.device),
                        diagonal=1).view(1, 1, T, T)
    pad = (1.0 - mask).view(B, 1, 1, T) * -1e9
    for li, blk in enumerate(model.blocks):
        sa = blk.sa
        h = blk.ln1(x)
        q, k, v = sa.c_attn(h).split(sa.n_embd, dim=2)
        q = q.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        k = k.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        v = v.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(sa.head_size)
        att = F.softmax(s + sa.m * dist + causal + pad, dim=-1)
        y = att @ v                                    # [B, H, T, hd]
        if li in ablate:
            y = y.clone()
            for hh in ablate[li]:
                y[:, hh] = 0.0
        y = y.transpose(1, 2).contiguous().view(B, T, sa.n_embd)
        x = x + sa.c_proj(y)
        x = x + blk.ffwd(blk.ln2(x))
    return model.lm_head(model.ln_f(x[:, -1, :]))


def as_ablate_dict(heads):
    d = {}
    for l, h in heads:
        d.setdefault(l, []).append(h)
    return d


@torch.no_grad()
def acc_eq(model, prefixes, device, batch_size, block_size, heads, eq_id):
    """Fraction of probes whose predicted next token is '=', with `heads` zeroed."""
    ablate = as_ablate_dict(heads)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    ok = 0
    for b0 in range(0, len(order), batch_size):
        seqs = [prefixes[i][-block_size:] for i in order[b0:b0 + batch_size]]
        T = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), T), dtype=torch.float32, device=device)
        for r, s in enumerate(seqs):
            inp[r, T - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
            msk[r, T - len(s):] = 1.0
        ok += int((forward_last_ablated(model, inp, msk, ablate).argmax(-1) == eq_id).sum())
    return ok / max(1, len(prefixes))


def parse_heads(s):
    out = []
    for t in str(s).split():
        l, h = t[1:].split("H")
        out.append((int(l), int(h)))
    return out


def draw_random(n_sets, k, exclude, n_layer, n_head, rng):
    excl = set(exclude)
    out = []
    while len(out) < n_sets:
        s = []
        while len(s) < k:
            c = (int(rng.integers(n_layer)), int(rng.integers(n_head)))
            if c not in excl and c not in s:
                s.append(c)
        out.append(sorted(s))
    return out


SUMMARY_COLS = [
    "model_pct", "model_seed", "probe_seed", "n_eval", "heads_ablated",
    "base_OOD", "ablated_OOD", "drop_OOD",
    "base_ID", "ablated_ID", "drop_ID",
    "rand_mean_OOD", "rand_sd_OOD", "rand_worst_OOD", "rand_mean_drop_OOD",
    "rand_worst_drop_OOD", "n_rand", "specific",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--runs-dir", "--train-dir", dest="runs_dir", default="../work/runs")
    ap.add_argument("--probe-dir", default="../work/results/copy_probes")
    ap.add_argument("--probe-seeds", nargs="+", default=["2345", "97346", "4089576"])
    ap.add_argument("--copy-summary", default="../work/results/xai/copy/copy_summary_all.csv",
                    help="where the selected heads come from")
    ap.add_argument("--out-dir", default="../work/results/xai/ablation")
    ap.add_argument("--k", type=int, default=K_ABLATE)
    ap.add_argument("--n-rand", type=int, default=50)
    ap.add_argument("--n-probes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", "shard023.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"ablate_pct{args.pct}_seed{args.seed}"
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

    sel = pd.read_csv(args.copy_summary)
    sel["model_pct"] = sel["model_pct"].astype(float)
    print(f"pct {args.pct} seed {args.seed} | {ckpt}", flush=True)

    npz, summary = {}, []
    for ps in args.probe_seeds:
        t0 = time.time()
        row = sel[(sel.model_pct == float(args.pct)) & (sel.model_seed.astype(str) == str(args.seed))
                  & (sel.probe_seed.astype(str) == str(ps))]
        if row.empty:
            raise SystemExit(f"no copy-summary row for pct {args.pct} seed {args.seed} probes {ps}")
        heads = parse_heads(row.iloc[0]["heads"])[:args.k]

        df = pd.read_csv(os.path.join(args.probe_dir, f"copy_probes_seed{ps}.csv"))
        if args.n_probes and len(df) > args.n_probes:          # same sample as copy_score.py
            df = df.sample(n=args.n_probes, random_state=SPLIT_SEED).reset_index(drop=True)
        uniq = np.array(sorted(df["idx"].unique()))
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(uniq))
        sel_idx = set(uniq[perm[: len(uniq) // 2]].tolist())
        ev = ~df["idx"].isin(sel_idx).to_numpy()               # EVAL half only
        d = df[ev]
        enc = {v: [[tok.encod_map[t] for t in p.split(" ")] for p in d[f"prefix_{v}"]]
               for v in ("OOD", "ID")}

        base_o = acc_eq(model, enc["OOD"], device, args.batch_size, block_size, [], eq_id)
        base_i = acc_eq(model, enc["ID"], device, args.batch_size, block_size, [], eq_id)
        abl_o = acc_eq(model, enc["OOD"], device, args.batch_size, block_size, heads, eq_id)
        abl_i = acc_eq(model, enc["ID"], device, args.batch_size, block_size, heads, eq_id)

        rng = np.random.default_rng(stable_seed(args.pct, args.seed, ps))
        rsets = draw_random(args.n_rand, args.k, heads, L, H, rng)
        racc = np.array([acc_eq(model, enc["OOD"], device, args.batch_size, block_size, rs, eq_id)
                         for rs in rsets])

        drop_o, drop_i = base_o - abl_o, base_i - abl_i
        worst = base_o - racc.min()                            # biggest drop any random set gave
        summary.append({
            "model_pct": args.pct, "model_seed": args.seed, "probe_seed": ps,
            "n_eval": int(ev.sum()),
            "heads_ablated": " ".join(f"L{l}H{h}" for l, h in heads),
            "base_OOD": base_o, "ablated_OOD": abl_o, "drop_OOD": drop_o,
            "base_ID": base_i, "ablated_ID": abl_i, "drop_ID": drop_i,
            "rand_mean_OOD": float(racc.mean()), "rand_sd_OOD": float(racc.std()),
            "rand_worst_OOD": float(racc.min()),
            "rand_mean_drop_OOD": float(base_o - racc.mean()),
            "rand_worst_drop_OOD": float(worst),
            "n_rand": args.n_rand, "specific": bool(drop_o > worst),
        })
        npz[f"p{ps}_rand_acc"] = racc
        npz[f"p{ps}_rand_heads"] = np.array(rsets)
        print(f"  probes {ps}: base {base_o:.3f} -> ablated {abl_o:.3f} (drop {drop_o:.3f}) | "
              f"random mean {racc.mean():.3f} worst {racc.min():.3f} | "
              f"ID {base_i:.3f} -> {abl_i:.3f} | {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **npz)
    pd.DataFrame(summary, columns=SUMMARY_COLS).to_csv(summ_path, index=False)
    print(f"DONE {tag} -> {summ_path}", flush=True)


if __name__ == "__main__":
    main()