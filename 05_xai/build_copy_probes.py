#!/usr/bin/env python3
"""
Build the boundary-probe set from the 0.5 model's own failure points, once per seed.
These probes are used by every Sec. 4.3/4.4 experiment, for EVERY diversity's model.

    python3 build_copy_probes.py --seeds 2345 97346 4089576 \
        --eval-dir EVAL/final --fail-dir RESULTS/failures --out-dir RESULTS/copy_probes

Reads   {eval}/eval_pct0.5_seed{S}.csv                 (from 03_evaluation/eval_checkpoint.py)
        {fail}/eval_pct0.5_seed{S}_OOD_failures.csv    (from 04_behavioral/failure_analysis.py --dump)
Keeps   OOD failures where the model should have written '=' and wrote a LETTER
        instead (it kept typing the name). By default also requires the SAME
        snippet to be correct on ID, so the ID prefix is a clean contrast.
Writes  {out}/copy_probes_seed{S}.csv   one row per probe:

  idx, seed, k                snippet index, 0.5 model seed, occurrence of the name in the trace
  name_OOD, name_ID           the identifier being closed (same slot, same length)
  got                         the letter the 0.5 model wrote instead of '='
  prefix_OOD, prefix_ID       prompt + reference trace up to and INCLUDING the last letter
                              of the name (space-joined tokens). The next token is '='.
  n_tok                       length of both prefixes (identical by construction; checked)
  q                           position of the last name letter = n_tok - 1 (the query)
  name_start                  position of the first name letter
  targets                     positions of the delimiter right after every EARLIER occurrence
                              of the same name in the prefix -- where the copy heads should look
                              (space-separated ints; identical for ID and OOD, checked)

Prefixes are teacher-forced reference text, and they stop at the model's FIRST divergence,
so the context is exactly what the model saw when it failed.
"""

import argparse
import os

import pandas as pd

STEP = "\n#STEP\n"


def is_letter(t):
    return len(t) == 1 and t.isalpha()


def earlier_delims(toks, name_start, name):
    """Positions of the token right after each whole-word occurrence of `name`
    that ends before name_start."""
    L, out, i = len(name), [], 0
    while i < name_start:
        if is_letter(toks[i]):
            j = i
            while j < len(toks) and is_letter(toks[j]):
                j += 1
            if j - i == L and toks[i:j] == name and j < name_start:
                out.append(j)
            i = j
        else:
            i += 1
    return out


def build(seed, args):
    ev = pd.read_csv(os.path.join(args.eval_dir, f"eval_pct{args.pct}_seed{seed}.csv"))
    fl = pd.read_csv(os.path.join(args.fail_dir or args.eval_dir,
                                  f"eval_pct{args.pct}_seed{seed}_OOD_failures.csv"))
    ev = ev.set_index("idx")

    funnel = {"ood_failures": len(fl)}
    fl = fl[fl["expected"] == "="]
    funnel["expected_eq"] = len(fl)
    fl = fl[fl["got"].map(lambda g: isinstance(g, str) and is_letter(g))]
    funnel["got_letter"] = len(fl)
    if not args.allow_id_wrong:
        fl = fl[fl["idx"].map(lambda i: ev.at[i, "id_correct"] == 1)]
    funnel["id_correct"] = len(fl)
    if args.k1_only:
        fl = fl[fl["name_occurrence_k"] == 1]
    funnel["k_filter"] = len(fl)

    rows, bad = [], {"prompt_mismatch": 0, "not_eq_in_ID": 0, "name_mismatch": 0,
                     "targets_mismatch": 0}
    for _, f in fl.iterrows():
        i, d = int(f["idx"]), int(f["div_index"])
        ood = str(ev.at[i, "OOD_snippet"]).split(" ")
        idt = str(ev.at[i, "ID_snippet"]).split(" ")
        p_o, p_i = ood.index(STEP), idt.index(STEP)
        if p_o != p_i:
            bad["prompt_mismatch"] += 1
            continue
        cut = p_o + 1 + d                    # index of the '=' in the full token list
        if ood[cut] != "=" or idt[cut] != "=":
            bad["not_eq_in_ID"] += 1
            continue
        b = cut
        while b > 0 and is_letter(ood[b - 1]):
            b -= 1
        name_o, name_i = ood[b:cut], idt[b:cut]
        if len(name_o) != len(name_i) or not all(is_letter(t) for t in name_i):
            bad["name_mismatch"] += 1
            continue
        tg_o = earlier_delims(ood, b, name_o)
        tg_i = earlier_delims(idt, b, name_i)
        if tg_o != tg_i:
            bad["targets_mismatch"] += 1
            continue
        rows.append({
            "idx": i, "seed": seed, "k": int(f["name_occurrence_k"]),
            "name_OOD": "".join(name_o), "name_ID": "".join(name_i), "got": f["got"],
            "prefix_OOD": " ".join(ood[:cut]), "prefix_ID": " ".join(idt[:cut]),
            "n_tok": cut, "q": cut - 1, "name_start": b,
            "targets": " ".join(map(str, tg_o)),
        })

    out = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"copy_probes_seed{seed}.csv")
    out.to_csv(path, index=False)

    print(f"=== seed {seed}")
    for k, v in funnel.items():
        print(f"  {k:<14} {v:6}")
    print(f"  dropped        {bad}")
    print(f"  KEPT           {len(out):6}  -> {path}")
    if len(out):
        print(f"  k distribution {out['k'].value_counts().sort_index().to_dict()}")
        print(f"  name length    {out['name_OOD'].str.len().value_counts().sort_index().to_dict()}")
        print(f"  with >=1 target (copy score defined): {(out['targets'] != '').sum()}")
        print(f"  top wrong letters {out['got'].value_counts().head(6).to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["2345", "97346", "4089576"])
    ap.add_argument("--pct", default="0.5", help="the model whose failures define the probes")
    ap.add_argument("--eval-dir", default="../work/eval/final")
    ap.add_argument("--fail-dir", default=None,
                    help="where the _OOD_failures.csv files are (default: --eval-dir)")
    ap.add_argument("--out-dir", default="../work/results/copy_probes")
    ap.add_argument("--k1-only", action="store_true",
                    help="keep only the name's first re-print in the trace")
    ap.add_argument("--allow-id-wrong", action="store_true",
                    help="keep probes whose ID twin was traced wrong (default: drop)")
    args = ap.parse_args()
    for s in args.seeds:
        build(s, args)


if __name__ == "__main__":
    main()