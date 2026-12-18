#!/usr/bin/env python3
"""
How many heads carry the name-boundary decision?  (one checkpoint)
Paper Sec. 4.3, Fig. 5.

    CUDA_VISIBLE_DEVICES=0 python3 cumulative_ablation.py --pct 20 --seed 2345

For k = 1 .. --max-k:
    top-k     zero the k highest copy-score heads of THIS model
    random    zero --n-rand random sets of k heads, drawn from the non-selected ones
Measured on the EVAL half (1,024 probes), as the fraction of probes whose next token
is '='. The top-k line is also measured on ID prefixes, as a control.

The head ranking is read from the copy_score.py npz (mean copy score over the SELECTION
half, OOD prefixes), so nothing here uses the probes it is scored on to rank heads.

Outputs (in --out-dir)
    cumabl_pct{P}_seed{S}_summary.csv   one row per (probe file, k)
    cumabl_pct{P}_seed{S}.npz           every random draw's accuracy and heads
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer
from copy_score import load_model, SPLIT_SEED
from ablate_heads import acc_eq, draw_random, stable_seed


def ranking_from_npz(path, ps):
    """-> [(layer, head), ...] all 192 heads, best copy score first."""
    z = np.load(path)
    sc = z[f"p{ps}_scores_OOD"][z[f"p{ps}_is_sel"]].mean(0).astype(np.float64)
    L, H = sc.shape
    flat = sorted(((float(sc[l, h]), l, h) for l in range(L) for h in range(H)), reverse=True)
    return [(l, h) for _, l, h in flat], [s for s, _, _ in flat]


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
    ap.add_argument("--out-dir", default="../work/results/xai/cumulative")
    ap.add_argument("--max-k", type=int, default=15)
    ap.add_argument("--n-rand", type=int, default=10)
    ap.add_argument("--n-probes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", "shard023.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"cumabl_pct{args.pct}_seed{args.seed}"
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

        df = pd.read_csv(os.path.join(args.probe_dir, f"copy_probes_seed{ps}.csv"))
        if args.n_probes and len(df) > args.n_probes:       # same sample as copy_score.py
            df = df.sample(n=args.n_probes, random_state=SPLIT_SEED).reset_index(drop=True)
        uniq = np.array(sorted(df["idx"].unique()))
        perm = np.random.default_rng(SPLIT_SEED).permutation(len(uniq))
        sel_idx = set(uniq[perm[: len(uniq) // 2]].tolist())
        d = df[~df["idx"].isin(sel_idx).to_numpy()]         # EVAL half
        enc = {v: [[tok.encod_map[t] for t in p.split(" ")] for p in d[f"prefix_{v}"]]
               for v in ("OOD", "ID")}

        base_o = acc_eq(model, enc["OOD"], device, args.batch_size, block_size, [], eq_id)
        base_i = acc_eq(model, enc["ID"], device, args.batch_size, block_size, [], eq_id)
        rng = np.random.default_rng(stable_seed(args.pct, args.seed, ps))
        rand_acc = np.zeros((args.max_k, args.n_rand))
        print(f"  probes {ps}: baseline OOD {base_o:.3f} ID {base_i:.3f}", flush=True)

        for k in range(1, args.max_k + 1):
            heads = order[:k]
            a_o = acc_eq(model, enc["OOD"], device, args.batch_size, block_size, heads, eq_id)
            a_i = acc_eq(model, enc["ID"], device, args.batch_size, block_size, heads, eq_id)
            rsets = draw_random(args.n_rand, k, order[:args.max_k], L, H, rng)
            ra = np.array([acc_eq(model, enc["OOD"], device, args.batch_size, block_size, rs, eq_id)
                           for rs in rsets])
            rand_acc[k - 1] = ra
            rows.append({
                "model_pct": args.pct, "model_seed": args.seed, "probe_seed": ps, "k": k,
                "n_eval": len(d), "head_added": f"L{heads[-1][0]}H{heads[-1][1]}",
                "head_added_score": scores[k - 1],
                "base_OOD": base_o, "topk_OOD": a_o, "drop_OOD": base_o - a_o,
                "base_ID": base_i, "topk_ID": a_i, "drop_ID": base_i - a_i,
                "rand_mean_OOD": float(ra.mean()), "rand_sd_OOD": float(ra.std()),
                "rand_worst_OOD": float(ra.min()),
                "rand_mean_drop_OOD": float(base_o - ra.mean()),
                "rand_worst_drop_OOD": float(base_o - ra.min()),
                "n_rand": args.n_rand,
                "specific": bool((base_o - a_o) > (base_o - ra.min())),
            })
            print(f"    k={k:2d} +L{heads[-1][0]}H{heads[-1][1]} ({scores[k-1]:.3f}) | "
                  f"OOD {a_o:.3f} (drop {base_o-a_o:.3f}) | rand {ra.mean():.3f} "
                  f"worst {ra.min():.3f} | ID {a_i:.3f}", flush=True)

        out_npz[f"p{ps}_rand_acc"] = rand_acc
        out_npz[f"p{ps}_order"] = np.array(order[:args.max_k])
        out_npz[f"p{ps}_scores"] = np.array(scores[:args.max_k])
        print(f"  probes {ps} done in {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **out_npz)
    pd.DataFrame(rows).to_csv(summ_path, index=False)
    print(f"DONE {tag} -> {summ_path}", flush=True)


if __name__ == "__main__":
    main()