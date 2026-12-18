#!/usr/bin/env python3
"""
Score ONE checkpoint on a paired ID/OOD test pool with greedy, exact-match generation.

Two uses in run_all.sh:

  final   (paper Sec. 4.2 + source of the Sec. 4.3/4.4 probes)
      CUDA_VISIBLE_DEVICES=0 python3 eval_checkpoint.py --pct 10 --seed 2345 \\
          --runs-dir RUNS --data-dir DATA --out-dir EVAL/final \\
          --num-test 10240 --start 0 --end 5120
      -> EVAL/final/eval_pct10_seed2345.csv   (full traces; read by 04_behavioral and 05_xai)
      Rows 5120.. of the 10240 pool are left untouched.

  curve   (paper Fig. 2: accuracy during training, one point per 1M snippets)
      CUDA_VISIBLE_DEVICES=0 python3 eval_checkpoint.py --pct 10 --seed 2345 --shard 7 \\
          --runs-dir RUNS --data-dir DATA --out-dir EVAL/curves \\
          --num-test 1024 --start 0 --end 1024 --no-traces
      -> EVAL/curves/eval_pct10_seed2345_shard007.csv   (idx, id_correct, ood_correct only)

Reads   {data}/{num_test}_{pct}_snippets_test_ID.txt   this model's OWN diversity
        {data}/{num_test}_snippets_test_OOD.txt        shared; row i = same skeleton as ID row i

The CSV holds one row per snippet:
    idx | id_correct | ood_correct [| ID_snippet | OOD_snippet | ID_model_trace | OOD_model_trace]
Text columns are token lists joined by single spaces (the tokenizer drops spaces, and this
form re-tokenizes losslessly, `if` inside names included). A model trace is the prompt plus
the generated trace, so it lines up token for token with its snippet.

The paper's renamed-set accuracy ("keep the snippets traced correctly, rename them, divide
by the original count") is mean(id_correct AND ood_correct); 06_figures computes it.
Generation runs under bf16 autocast unless --no-amp.
"""

import argparse
import csv
import os
import sys
import time
from contextlib import nullcontext

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer
from eval_harness import EvalGPT, generate, PROMPT_RE, MAX_GEN_TOKENS

FINAL_SHARD = 23        # shard023.pt = after all 24M snippets


def load_model(path, vocab_size, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    state = ck["model"] if "model" in ck else ck
    state = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}
    block_size = cfg.get("block_size", 512)
    model = EvalGPT(cfg.get("vocab_size", vocab_size), cfg.get("n_embd", 384),
                    cfg.get("n_head", 16), cfg.get("n_layer", 12), block_size, dropout=0.0)
    model.load_state_dict(state, strict=True)       # any mismatch is a hard error
    return model.to(device).eval(), block_size, ck.get("snippets_seen")


def load_rows(path, tok, start, end):
    with open(path, encoding="utf-8") as f:
        ex = [e for e in f.read().split("\n\n") if e.strip()]
    rows = []
    for i in range(start, min(end, len(ex))):
        m = PROMPT_RE.match(ex[i])
        if m is None:
            raise ValueError(f"{path}: row {i} has no #STEP")
        prompt, output = m.group(1), m.group(2)
        rows.append({"idx": i,
                     "full": " ".join(tok.tokenize(ex[i])),
                     "prompt_toks": tok.tokenize(prompt),
                     "prompt_ids": tok.encode(prompt),
                     "ref_toks": tok.tokenize(output)})
    return rows, len(ex)


@torch.no_grad()
def run(model, rows, tok, device, block_size, batch_size, ctx, tag):
    """-> {idx: (correct, model_trace_string)}"""
    eos = tok.encod_map["\n\n"]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ref_toks"]), reverse=True)
    out, t0 = {}, time.time()
    for b0 in range(0, len(order), batch_size):
        batch = [rows[i] for i in order[b0:b0 + batch_size]]
        tensors = [torch.tensor(r["prompt_ids"], dtype=torch.long, device=device) for r in batch]
        budget = min(max(len(r["ref_toks"]) for r in batch) + 16, MAX_GEN_TOKENS)
        gens = generate(model, tensors, budget, eos, device, ctx, block_size)
        for r, ids in zip(batch, gens):
            toks = tok.decode(ids)
            if "\n\n" in toks:
                toks = toks[:toks.index("\n\n")]
            out[r["idx"]] = (int(toks == r["ref_toks"]), " ".join(r["prompt_toks"] + toks))
        done = min(b0 + batch_size, len(order))
        acc = sum(v[0] for v in out.values()) / len(out)
        print(f"  [{tag}] {done}/{len(order)} | hard {acc*100:.2f}% | {time.time()-t0:.0f}s",
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True, help="0.5, 1, 10, ... (matches the filenames)")
    ap.add_argument("--seed", required=True)
    ap.add_argument("--shard", type=int, default=FINAL_SHARD,
                    help="checkpoint shard index (default 23 = final)")
    ap.add_argument("--ckpt", default=None,
                    help="default: {runs}/run_stage1_pct{pct}_seed{seed}/checkpoints/shard{NNN}.pt")
    ap.add_argument("--runs-dir", default="../work/runs")
    ap.add_argument("--data-dir", default="../work/data")
    ap.add_argument("--out-dir", default="../work/eval/final")
    ap.add_argument("--num-test", type=int, default=10240,
                    help="test-file prefix: 10240 (final pool) or 1024 (training-curve sets)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=5120)
    ap.add_argument("--no-traces", action="store_true",
                    help="write only idx/id_correct/ood_correct (training curves)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", f"shard{args.shard:03d}.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"eval_pct{args.pct}_seed{args.seed}"
    if args.shard != FINAL_SHARD or args.no_traces:
        tag += f"_shard{args.shard:03d}"
    out_csv = os.path.join(args.out_dir, f"{tag}.csv")
    if os.path.exists(out_csv):
        print(f"exists, skipping: {out_csv}")
        return

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    amp = not args.no_amp and device.type == "cuda"
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp else nullcontext()

    tok = TinypyTokenizer()
    id_path = os.path.join(args.data_dir, f"{args.num_test}_{args.pct}_snippets_test_ID.txt")
    ood_path = os.path.join(args.data_dir, f"{args.num_test}_snippets_test_OOD.txt")
    id_rows, n_id = load_rows(id_path, tok, args.start, args.end)
    ood_rows, n_ood = load_rows(ood_path, tok, args.start, args.end)
    if n_id != n_ood or len(id_rows) != len(ood_rows):
        raise SystemExit(f"ID has {n_id} rows, OOD has {n_ood}: files are not index-aligned")

    model, block_size, seen = load_model(ckpt, tok.vocab_size, device)
    print(f"pct {args.pct} seed {args.seed} shard {args.shard} | {ckpt} | snippets_seen={seen} | "
          f"rows {args.start}..{args.start+len(id_rows)} | amp={amp}", flush=True)

    t0 = time.time()
    res_id = run(model, id_rows, tok, device, block_size, args.batch_size, ctx, "ID")
    res_ood = run(model, ood_rows, tok, device, block_size, args.batch_size, ctx, "OOD")

    table = []
    for a, b in zip(id_rows, ood_rows):
        i = a["idx"]
        row = {"idx": i, "id_correct": res_id[i][0], "ood_correct": res_ood[i][0]}
        if not args.no_traces:
            row.update({"ID_snippet": a["full"], "OOD_snippet": b["full"],
                        "ID_model_trace": res_id[i][1], "OOD_model_trace": res_ood[i][1]})
        table.append(row)
    df = pd.DataFrame(table)
    df.to_csv(out_csv + ".tmp", index=False)
    os.replace(out_csv + ".tmp", out_csv)          # never leave a half-written csv behind

    n = len(df)
    id_acc, ood_acc = df.id_correct.mean(), df.ood_correct.mean()
    paired = (df.id_correct.astype(bool) & df.ood_correct.astype(bool)).mean()
    summ = os.path.join(args.out_dir, "summary.csv")
    new = not os.path.exists(summ)
    with open(summ, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pct", "seed", "shard", "n", "id_acc", "ood_acc", "ood_paired_acc",
                        "snippets_seen", "seconds", "ckpt"])
        w.writerow([args.pct, args.seed, args.shard, n, f"{id_acc:.6f}", f"{ood_acc:.6f}",
                    f"{paired:.6f}", seen, f"{time.time()-t0:.0f}", ckpt])
    print(f"DONE pct {args.pct} seed {args.seed} shard {args.shard} | ID {id_acc*100:.2f}% | "
          f"OOD {ood_acc*100:.2f}% | OOD paired {paired*100:.2f}% | n={n} | {out_csv}",
          flush=True)


if __name__ == "__main__":
    main()
