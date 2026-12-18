#!/usr/bin/env python3
"""
Build the 10240-snippet paired evaluation pool (OOD + matched ID at every diversity).

Rows 0..5119 are scored by 03_evaluation/eval_checkpoint.py (paper Sec. 4.2 failure
analysis, and the source of the copy-head probes of Sec. 4.3/4.4).

Reuses generate_training_snippets.py verbatim (same grammar, tracer, LCG, OOD window),
changing only the skeleton seed so these structures are drawn far away from the
ones used for the 24M training corpus.

    python3 generate_eval_set.py --min-pct 0.5 \
        --percentages 0.5 1 10 20 30 40 50 60 70 80 --num-processes 64 --data-dir DATA

Outputs (in --data-dir):
    10240_skeleton_snippets.txt        JSONL skeletons + traces
    10240_snippets_test_OOD.txt        OOD names (last 15% of the orbit)
    10240_{pct}_snippets_test_ID.txt   matched ID names, one file per diversity

Snippet N is the same skeleton in every output file, so ID/OOD rows pair by index.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_training_snippets import (
    OOD_FRACTION,
    NameSampler,
    build_skeletons,
    name_corpus,
    pct_token,
)

# deliberately nowhere near SEED_TRAIN_SKELETONS (454647) or the old
# SEED_TEST_SKELETONS (909091)
SEED_EVAL_SKELETONS = 8_675_309_471_923


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-test", type=int, default=10240)
    ap.add_argument("--percentages", type=float, nargs="+", default=[0.5, 1, 10, 20, 30, 40, 50, 60, 70, 80],
                    help="ID diversities to emit alongside the OOD set")
    ap.add_argument("--num-processes", type=int, default=64)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--seed", type=int, default=SEED_EVAL_SKELETONS)
    ap.add_argument("--min-pct", type=float, default=None,
                    help="pool feasibility floor (default: min of --percentages); "
                         "keep this equal to the training sweep's floor")
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--skip-skeletons", action="store_true",
                    help="reuse an existing skeleton file, only redo naming")
    args = ap.parse_args()

    d = args.data_dir
    skel_path = os.path.join(d, f"{args.num_test}_skeleton_snippets.txt")

    for p in args.percentages:
        if p / 100.0 + OOD_FRACTION > 1.0:
            sys.exit(f"percentage {p}% overlaps the OOD tail "
                     f"(max {100*(1-OOD_FRACTION):g}%)")

    min_pct = args.min_pct if args.min_pct is not None else min(args.percentages)
    len_caps = NameSampler(min_pct / 100.0, "id").capacity

    if not args.skip_skeletons:
        print("\n=== STAGE 1: eval skeletons (generate + trace once) ===")
        print(f"  seed = {args.seed}")
        print(f"  pools at {min_pct:g}% are {len_caps}; snippets exceeding those "
              f"per-length counts are discarded, exactly as in training")
        build_skeletons(skel_path, args.num_test, args.seed,
                        args.num_processes, len_caps, dedupe=not args.no_dedupe)
    else:
        print(f"\n=== STAGE 1 skipped, reusing {skel_path} ===")

    print("\n=== STAGE 2: ID naming ===")
    for p in args.percentages:
        tok = pct_token(p)
        frac = p / 100.0
        print(f"\n-- {tok}%  pool sizes per length: "
              f"{NameSampler(frac, 'id').capacity}")
        name_corpus(skel_path,
                    os.path.join(d, f"{args.num_test}_{tok}_snippets_test_ID.txt"),
                    frac, "id", args.num_processes, label=f"ID {tok}% test")

    print("\n=== STAGE 3: OOD naming ===")
    name_corpus(skel_path,
                os.path.join(d, f"{args.num_test}_snippets_test_OOD.txt"),
                OOD_FRACTION, "ood", args.num_processes, label="OOD test")

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()