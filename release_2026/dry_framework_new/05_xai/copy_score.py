#!/usr/bin/env python3
"""
Copy score at the 0.5 model's failure points, for ONE checkpoint.

    CUDA_VISIBLE_DEVICES=0 python3 copy_score.py --pct 10 --seed 2345

Paper Sec. 4.3, Fig. 3 (copy score of the top head, OOD vs ID, per diversity).

Probes  {probe_dir}/copy_probes_seed{S}.csv  (build_copy_probes.py), for every S in
        --probe-seeds. Each probe is a prefix ending on the last letter of a name; the
        next token should be '='. `targets` = positions of the token right after every
        EARLIER occurrence of that name, i.e. where the answer already sits in context.
        Every probe exists twice, OOD names and ID names, token-aligned.

What is measured, per probe, for every one of the 12 x 16 heads:
    copy score = attention mass from the query (last name letter) to `targets`
and, from the same forward pass, the model's next token at the query ('=' or a letter).

Head selection (k fixed in advance): probes are split 50/50 by snippet
(fixed seed). The top-k heads are chosen on the SELECTION half using OOD prefixes and
scored on the disjoint EVAL half, for OOD and ID with the SAME heads. Nothing here sees
an intervention.

Outputs (in --out-dir)
    copy_pct{P}_seed{S}.npz          per probe-file: scores [n, 12, 16] (float16) for OOD and
                                     ID, predicted token, p('='), idx, k, split -- so any
                                     later cut (k, name length, half) needs no rerun
    copy_pct{P}_seed{S}_summary.csv  one row per probe file, see SUMMARY_COLS
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer

K_HEADS = 4
SPLIT_SEED = 0


# -----------------------------------------------------------------------------
# Model: same parameter names as the trainer, forward re-written to expose attention
# -----------------------------------------------------------------------------
def get_alibi_slope(num_heads):
    x = (2 ** 8) ** (1 / num_heads)
    return torch.tensor([1 / x ** (i + 1) for i in range(num_heads)])


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head, self.n_embd, self.head_size = n_head, n_embd, n_embd // n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.register_buffer("m", get_alibi_slope(n_head).view(1, n_head, 1, 1))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd, 4 * n_embd, bias=False), nn.SiLU(),
                                 nn.Linear(4 * n_embd, n_embd, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)
        self.ln2 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)


class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd=384, n_head=16, n_layer=12):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, bias=False)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.n_layer, self.n_head = n_layer, n_head

    @torch.no_grad()
    def forward_last(self, idx, mask):
        """Left-padded batch -> (logits at the LAST position [B, V],
        attention rows of the LAST position for every layer/head [B, L, H, T]).
        Math is identical to the training forward (SDPA default scale 1/sqrt(hd),
        ALiBi, causal mask); padding keys are masked out."""
        B, T = idx.shape
        x = self.token_embedding_table(idx)
        pos = torch.arange(T, device=idx.device)
        dist = -torch.abs(pos[None, :] - pos[:, None]).view(1, 1, T, T).float()
        causal = torch.triu(torch.full((T, T), float("-inf"), device=idx.device),
                            diagonal=1).view(1, 1, T, T)
        pad = (1.0 - mask).view(B, 1, 1, T) * -1e9
        rows = []
        for blk in self.blocks:
            sa = blk.sa
            h = blk.ln1(x)
            q, k, v = sa.c_attn(h).split(sa.n_embd, dim=2)
            q = q.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
            k = k.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
            v = v.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
            s = (q @ k.transpose(-2, -1)) / math.sqrt(sa.head_size)
            att = F.softmax(s + sa.m * dist + causal + pad, dim=-1)
            rows.append(att[:, :, -1, :])
            y = (att @ v).transpose(1, 2).contiguous().view(B, T, sa.n_embd)
            x = x + sa.c_proj(y)
            x = x + blk.ffwd(blk.ln2(x))
        logits = self.lm_head(self.ln_f(x[:, -1, :]))
        return logits, torch.stack(rows, dim=1)


def load_model(path, vocab_size, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    m = GPT(cfg.get("vocab_size", vocab_size), cfg.get("n_embd", 384),
            cfg.get("n_head", 16), cfg.get("n_layer", 12))
    m.load_state_dict(state, strict=True)
    return m.to(device).eval().float(), cfg.get("block_size", 512)


# -----------------------------------------------------------------------------
def score_prefixes(model, prefixes, targets, device, batch_size, block_size):
    """-> scores [n, L, H] float32, pred ids [n], p_eq [n], truncated flags [n]"""
    n = len(prefixes)
    L, H = model.n_layer, model.n_head
    scores = np.zeros((n, L, H), dtype=np.float32)
    pred = np.zeros(n, dtype=np.int64)
    probs = np.zeros((n,), dtype=np.float32)
    trunc = np.zeros(n, dtype=bool)
    order = sorted(range(n), key=lambda i: len(prefixes[i]))
    for b0 in range(0, n, batch_size):
        sel = order[b0:b0 + batch_size]
        seqs, tgts = [], []
        for i in sel:
            s, t = prefixes[i], targets[i]
            if len(s) > block_size:                 # keep the last block_size tokens
                cut = len(s) - block_size
                s, t = s[cut:], [x - cut for x in t if x - cut >= 0]
                trunc[i] = True
            seqs.append(s)
            tgts.append(t)
        T = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), T), dtype=torch.float32, device=device)
        for r, s in enumerate(seqs):
            inp[r, T - len(s):] = torch.tensor(s, dtype=torch.long, device=device)
            msk[r, T - len(s):] = 1.0
        logits, att = model.forward_last(inp, msk)            # att [B, L, H, T]
        p = F.softmax(logits.float(), dim=-1)
        am = logits.argmax(-1)
        for r, i in enumerate(sel):
            off = T - len(seqs[r])
            if tgts[r]:
                cols = torch.tensor([off + x for x in tgts[r]], device=device)
                scores[i] = att[r][:, :, cols].sum(-1).float().cpu().numpy()
            pred[i] = int(am[r])
            probs[i] = float(p[r, EQ_ID])
    return scores, pred, probs, trunc


def select_heads(mean_mat, k):
    flat = [(float(mean_mat[l, h]), l, h) for l in range(mean_mat.shape[0])
            for h in range(mean_mat.shape[1])]
    flat.sort(reverse=True)
    return [(l, h) for _, l, h in flat[:k]], [s for s, _, _ in flat[:k]]


SUMMARY_COLS = [
    "model_pct", "model_seed", "probe_seed", "probes_from_this_model",
    "n_available", "n_sel", "n_eval", "n_truncated", "heads", "sel_scores",
    "copy_top1_OOD", "copy_top4_OOD", "copy_top1_ID", "copy_top4_ID",
    "acc_eq_OOD", "letter_OOD", "p_eq_OOD", "acc_eq_ID", "letter_ID", "p_eq_ID",
    "max_head_OOD", "max_head_score_OOD",
]


def main():
    global EQ_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="default: {runs}/run_stage1_pct{pct}_seed{seed}/checkpoints/shard023.pt")
    ap.add_argument("--runs-dir", "--train-dir", dest="runs_dir", default="../work/runs")
    ap.add_argument("--probe-dir", default="../work/results/copy_probes")
    ap.add_argument("--probe-seeds", nargs="+", default=["2345", "97346", "4089576"])
    ap.add_argument("--probe-pct", default="0.5", help="whose failures defined the probes")
    ap.add_argument("--out-dir", default="../work/results/xai/copy")
    ap.add_argument("--k", type=int, default=K_HEADS)
    ap.add_argument("--n-probes", type=int, default=2048,
                    help="probes sampled per probe file (fixed seed): half select heads, "
                         "half are scored. 0 = use all")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", "shard023.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"copy_pct{args.pct}_seed{args.seed}"
    summ_path = os.path.join(args.out_dir, f"{tag}_summary.csv")
    if os.path.exists(summ_path):
        print(f"exists, skipping: {summ_path}")
        return

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False          # plain fp32 attention weights
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    tok = TinypyTokenizer()
    EQ_ID = tok.encod_map["="]
    letter_ids = np.array([tok.encod_map[c] for c in "abcdefghijklmnopqrstuvwxyz"])

    model, block_size = load_model(ckpt, tok.vocab_size, device)
    L, H = model.n_layer, model.n_head
    print(f"pct {args.pct} seed {args.seed} | {ckpt}", flush=True)

    npz, summary = {}, []
    for ps in args.probe_seeds:
        t0 = time.time()
        df = pd.read_csv(os.path.join(args.probe_dir, f"copy_probes_seed{ps}.csv"))
        n_avail = len(df)
        if args.n_probes and n_avail > args.n_probes:      # same sample for every model
            df = df.sample(n=args.n_probes, random_state=SPLIT_SEED).reset_index(drop=True)
        targets = [[int(x) for x in str(t).split()] if str(t) not in ("", "nan") else []
                   for t in df["targets"]]
        enc = {v: [[tok.encod_map[t] for t in p.split(" ")] for p in df[f"prefix_{v}"]]
               for v in ("OOD", "ID")}
        for v in ("OOD", "ID"):
            bad = [i for i, s in enumerate(enc[v]) if len(s) != df["n_tok"].iat[i]]
            if bad:
                raise SystemExit(f"{v} prefix length != n_tok for {len(bad)} probes")

        # 50/50 split by snippet, fixed seed, identical for every model
        uniq = np.array(sorted(df["idx"].unique()))
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(uniq))
        sel_idx = set(uniq[perm[: len(uniq) // 2]].tolist())
        is_sel = df["idx"].isin(sel_idx).to_numpy()

        res = {}
        for v in ("OOD", "ID"):
            res[v] = score_prefixes(model, enc[v], targets, device, args.batch_size, block_size)

        sc_o, pr_o, pe_o, tr_o = res["OOD"]
        sc_i, pr_i, pe_i, tr_i = res["ID"]
        heads, sel_scores = select_heads(sc_o[is_sel].mean(0), args.k)
        ev = ~is_sel
        hl = [l for l, _ in heads]
        hh = [h for _, h in heads]
        eval_o = sc_o[ev][:, hl, hh]             # [n_eval, k]
        eval_i = sc_i[ev][:, hl, hh]
        mo = sc_o[ev].mean(0)
        ml, mh = np.unravel_index(mo.argmax(), mo.shape)

        row = {
            "model_pct": args.pct, "model_seed": args.seed, "probe_seed": ps,
            "probes_from_this_model": str(args.pct) == args.probe_pct and str(args.seed) == str(ps),
            "n_available": n_avail, "n_sel": int(is_sel.sum()), "n_eval": int(ev.sum()),
            "n_truncated": int(tr_o.sum()),
            "heads": " ".join(f"L{l}H{h}" for l, h in heads),
            "sel_scores": " ".join(f"{s:.4f}" for s in sel_scores),
            "copy_top1_OOD": float(eval_o[:, 0].mean()), "copy_top4_OOD": float(eval_o.mean()),
            "copy_top1_ID": float(eval_i[:, 0].mean()), "copy_top4_ID": float(eval_i.mean()),
            "acc_eq_OOD": float((pr_o[ev] == EQ_ID).mean()),
            "letter_OOD": float(np.isin(pr_o[ev], letter_ids).mean()),
            "p_eq_OOD": float(pe_o[ev].mean()),
            "acc_eq_ID": float((pr_i[ev] == EQ_ID).mean()),
            "letter_ID": float(np.isin(pr_i[ev], letter_ids).mean()),
            "p_eq_ID": float(pe_i[ev].mean()),
            "max_head_OOD": f"L{ml}H{mh}", "max_head_score_OOD": float(mo[ml, mh]),
        }
        summary.append(row)
        npz.update({
            f"p{ps}_scores_OOD": sc_o.astype(np.float16), f"p{ps}_scores_ID": sc_i.astype(np.float16),
            f"p{ps}_pred_OOD": pr_o, f"p{ps}_pred_ID": pr_i,
            f"p{ps}_peq_OOD": pe_o, f"p{ps}_peq_ID": pe_i,
            f"p{ps}_idx": df["idx"].to_numpy(), f"p{ps}_k": df["k"].to_numpy(),
            f"p{ps}_namelen": df["name_OOD"].str.len().to_numpy(),
            f"p{ps}_is_sel": is_sel, f"p{ps}_heads": np.array(heads),
        })
        print(f"  probes seed {ps}: n={len(df)} | heads {row['heads']} | "
              f"copy top1 OOD {row['copy_top1_OOD']:.3f} ID {row['copy_top1_ID']:.3f} | "
              f"'=' OOD {row['acc_eq_OOD']:.3f} ID {row['acc_eq_ID']:.3f} | "
              f"{time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **npz)
    pd.DataFrame(summary, columns=SUMMARY_COLS).to_csv(summ_path, index=False)
    print(f"DONE {tag} -> {summ_path}", flush=True)


if __name__ == "__main__":
    main()