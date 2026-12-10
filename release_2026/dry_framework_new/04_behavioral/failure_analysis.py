#!/usr/bin/env python3
"""
Where does the model first go wrong?  Paper Sec. 4.2 (reads the eval_checkpoint.py CSVs)

    python3 failure_analysis.py --csv "EVAL/final/eval_pct*_seed*.csv" --dump \
        --out-dir RESULTS/failures

The Sec. 4.2 percentages (91.2% at 0.5%, 93.7% at 1%) are the failures where a name
should have ended (`pct_name_end` in failures_summary.csv), pooled over the three seeds
(weighted by `analysed`). `pct_expected_eq` is the strict "expected '='" share.
The *_OOD_failures.csv files written with --dump are the input of
05_xai/build_copy_probes.py.

Reads ONLY the eval CSVs (eval_pct{P}_seed{S}.csv); anything else the glob matches is
ignored. Nothing is written next to the inputs. Everything goes to --out-dir
(default ../work/results/failures):
    eval_pct0.5_seed2345_ID_failures.txt / _OOD_failures.txt   reports
    eval_pct0.5_seed2345_ID_failures.csv / _OOD_failures.csv   per failure (--dump)
    failures_summary.csv                                       one row per (model, set)

For every incorrect row: find the first token where the model trace diverges from
the snippet, record what SHOULD have been there, and count how many complete #STEP
blocks the model got through before breaking. Divergence is measured on the TRACE
only (after the first #STEP); the prompt is identical by construction and is checked.

Every listed token is its own category. Only letters (a-z) and numbers (0-9) are
pooled. Anything unlisted falls into REST.

One addition to the original stats: for failures where a NAME SHOULD END (previous
reference token is a letter, expected token is not), the occurrence number k of
that name inside the trace. k = 1 is the name's first re-print after #STEP, where
the only earlier copy is in the prompt.
"""

import argparse
import glob
import os
import re
from collections import Counter

import pandas as pd

STEP = "\n#STEP\n"

# each one its own category, in print order
SINGLE_TOKENS = [
    ';', '?', '@', '^', '$',
    ':', 'if', '<', '>',
    STEP, '\n', '\t', '\n\n',
    '=', '+', '-',
]
CATEGORIES = SINGLE_TOKENS + ["letters", "numbers", "REST"]
LABELS = {STEP: "\\n#STEP\\n", '\n': "\\n", '\t': "\\t", '\n\n': "\\n\\n"}
SETS = {"ID": ("id_correct", "ID_snippet", "ID_model_trace"),
        "OOD": ("ood_correct", "OOD_snippet", "OOD_model_trace")}


def label(cat):
    return LABELS.get(cat, cat)


def is_letter(tok):
    return len(tok) == 1 and tok.isalpha()


def categorize(tok):
    if tok in SINGLE_TOKENS:
        return tok
    if is_letter(tok):
        return "letters"
    if len(tok) == 1 and tok.isdigit():
        return "numbers"
    return "REST"


def divergence(ref_tokens, gen_tokens):
    """Index of the first mismatch, or None if identical."""
    n = min(len(ref_tokens), len(gen_tokens))
    for i in range(n):
        if ref_tokens[i] != gen_tokens[i]:
            return i
    if len(ref_tokens) != len(gen_tokens):
        return n          # one ran out: stopped early or ran long
    return None


def split_trace(tokens):
    """-> (prompt tokens through the first #STEP, trace tokens after it)"""
    p = tokens.index(STEP)
    return tokens[:p + 1], tokens[p + 1:]


def name_before(trace, d):
    """Letter run ending right before position d -> (start, name tokens), or None."""
    b = d
    while b > 0 and is_letter(trace[b - 1]):
        b -= 1
    return (b, trace[b:d]) if b < d else None


def occurrence(trace, start, name):
    """1 + number of whole-word occurrences of `name` in trace[:start]."""
    L, k, i = len(name), 1, 0
    while i < start:
        if is_letter(trace[i]):
            j = i
            while j < start and is_letter(trace[j]):
                j += 1
            if j - i == L and trace[i:j] == name:
                k += 1
            i = j
        else:
            i += 1
    return k


def analyze(df, set_name, src, txt_path, dump=None):
    col_ok, col_ref, col_gen = SETS[set_name]
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    total = len(df)
    fails = df[df[col_ok] == 0]

    cat_counts, steps_counts, pair_counts, occ_counts = Counter(), Counter(), Counter(), Counter()
    early_stop = ran_long = prompt_mismatch = 0
    rows = []

    for _, r in fails.iterrows():
        ref_all = str(r[col_ref]).split(" ")
        gen_all = str(r[col_gen]).split(" ")
        p_ref, ref = split_trace(ref_all)
        p_gen, gen = split_trace(gen_all)
        if p_ref != p_gen:
            prompt_mismatch += 1
            continue
        d = divergence(ref, gen)
        if d is None:
            continue

        expected = ref[d] if d < len(ref) else "<END>"
        got = gen[d] if d < len(gen) else "<END>"
        if got == "<END>":
            early_stop += 1
        if expected == "<END>":
            ran_long += 1

        cat = categorize(expected)
        cat_counts[cat] += 1
        pair_counts[(expected, got)] += 1

        done_steps = ref[:d].count(STEP)
        steps_counts[done_steps] += 1

        # name-end failure: a name was being written and should stop here
        k = name = None
        nb = name_before(ref, d)
        if nb and not is_letter(expected):
            start, toks = nb
            name = "".join(toks)
            k = occurrence(ref, start, toks)
            occ_counts[k if k < 3 else "3+"] += 1

        rows.append({
            "idx": r["idx"],
            "div_index": d,
            "ref_len": len(ref),
            "frac_through": round(d / max(1, len(ref)), 4),
            "steps_completed": done_steps,
            "steps_total": ref.count(STEP) + 1,
            "expected": expected,
            "got": got,
            "category": cat,
            "name_end_name": name,
            "name_occurrence_k": k,
        })

    # ------------------------------------------------------------------
    emit("=" * 62)
    emit(f"file      : {os.path.basename(src)}  [{set_name}]")
    emit(f"examples  : {total}")
    emit(f"correct   : {total - len(fails)} ({(total-len(fails))/max(1,total)*100:.2f}%)")
    emit(f"failures  : {len(fails)} ({len(fails)/max(1,total)*100:.2f}%)")
    emit(f"analysed  : {len(rows)}")
    if prompt_mismatch:
        emit(f"!! prompt mismatch (skipped): {prompt_mismatch}")

    emit("\nEXPECTED TOKEN AT THE DIVERGENCE POINT")
    n = max(1, sum(cat_counts.values()))
    for cat in CATEGORIES:
        c = cat_counts.get(cat, 0)
        emit(f"  {label(cat):<10} {c:5}  {c/n*100:5.1f}%  {'#' * int(40 * c / n)}")

    emit("\nCOMPLETE #STEP BLOCKS BEFORE THE FAILURE")
    n2 = max(1, sum(steps_counts.values()))
    for k in sorted(steps_counts):
        c = steps_counts[k]
        lbl = "0 (broke in the first step)" if k == 0 else str(k)
        emit(f"  {lbl:<28} {c:5}  {c/n2*100:5.1f}%  {'#' * int(40 * c / n2)}")
    if rows:
        avg = sum(r["steps_completed"] for r in rows) / len(rows)
        avgt = sum(r["steps_total"] for r in rows) / len(rows)
        emit(f"  mean {avg:.2f} of {avgt:.2f} steps")

    emit("\nNAME-END FAILURES: OCCURRENCE OF THAT NAME IN THE TRACE")
    n3 = sum(occ_counts.values())
    emit(f"  name-end failures: {n3} of {len(rows)} ({n3/max(1,len(rows))*100:.1f}%)")
    for k in (1, 2, "3+"):
        c = occ_counts.get(k, 0)
        lbl = "k=1 (first re-print)" if k == 1 else f"k={k}"
        emit(f"  {lbl:<28} {c:5}  {c/max(1,n3)*100:5.1f}%  {'#' * int(40 * c / max(1, n3))}")

    emit("\nLENGTH BEHAVIOUR")
    emit(f"  stopped early (generated ran out) : {early_stop}")
    emit(f"  ran long (reference ran out)      : {ran_long}")

    emit("\nTOP 15 EXPECTED -> GOT")
    for (exp, got), c in pair_counts.most_common(15):
        emit(f"  {c:5}  {exp!r:<12} -> {got!r}")
    emit("=" * 62)

    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"report written to {txt_path}\n")
    if dump and rows:
        pd.DataFrame(rows).to_csv(dump, index=False)

    return {
        "n": total, "failures": len(fails), "analysed": len(rows),
        "pct_expected_eq": cat_counts.get("=", 0) / n * 100,
        "pct_expected_letter": cat_counts.get("letters", 0) / n * 100,
        "pct_name_end": n3 / max(1, len(rows)) * 100,
        "pct_name_end_k1": occ_counts.get(1, 0) / max(1, n3) * 100,
        "pct_step0": steps_counts.get(0, 0) / n2 * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="eval_sweep.py CSVs (globs ok)")
    ap.add_argument("--sets", nargs="+", default=["ID", "OOD"], choices=list(SETS))
    ap.add_argument("--dump", action="store_true",
                    help="also write <csv>_<SET>_failures.csv with per-failure detail")
    ap.add_argument("--out-dir", default="../work/results/failures")
    args = ap.parse_args()

    paths = sorted({p for pat in args.csv for p in glob.glob(pat)
                    if re.search(r"eval_pct[0-9.]+_seed\d+\.csv$", p)})
    if not paths:
        raise SystemExit("no eval csv matched")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"reading {len(paths)} eval files -> writing to {args.out_dir}\n")

    summary = []
    for path in paths:
        df = pd.read_csv(path)
        m = re.search(r"pct([0-9.]+)_seed(\d+)", os.path.basename(path))
        pct, seed = (m.group(1), m.group(2)) if m else ("?", "?")
        base = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0])
        for s in args.sets:
            res = analyze(df, s, path, f"{base}_{s}_failures.txt",
                          f"{base}_{s}_failures.csv" if args.dump else None)
            summary.append({"pct": pct, "seed": seed, "set": s, **res})

    out = os.path.join(args.out_dir, "failures_summary.csv")
    sm = pd.DataFrame(summary)
    sm["pct_num"] = pd.to_numeric(sm["pct"], errors="coerce")
    sm = sm.sort_values(["set", "seed", "pct_num"]).drop(columns="pct_num")
    sm.to_csv(out, index=False, float_format="%.2f")
    print(sm.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nsummary written to {out}")


if __name__ == "__main__":
    main()