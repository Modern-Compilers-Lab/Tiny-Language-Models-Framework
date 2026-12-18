# StarCoder2-3B continued pre-training: identifier reproduction under seven renaming conditions

Status: done (12 Dec 2026; R0 per item: 10 models x 29 cells, 0 items differ). Block L5. Compute:
10 models x about 10 A100-minutes (bf16), one node (GPUs 2-7).

## Question

After continued pre-training of StarCoder2-3B with a fraction of local variables renamed, how
well does the model reproduce an identifier it has already seen in the function when N = 1, 2,
4, 8 variables are renamed, under seven renaming conditions (random names, random names with
token count matched, natural names, natural token-matched, placeholders, type-like names,
permuted names), compared with plain continued pre-training and the base model?

## Hypothesis

halfvar and quartervar reproduce renamed identifiers better than plain at N = 8 in every
condition; the base model is between them.

## How the experiment works

- Models: as `largescale/sc2_3b_benchmarks` (base bigcode/starcoder2-3b; sc2lr2_{plain,halfvar},
  sc2lr2q_quartervar x seeds 1337-1339).
- Items: the original R4 pipeline, unchanged: `r4_lib.load_corpus(2000)` (the student's real6
  corpus, WHYSCALE_CACHE) and the renaming maps of `results/R4/views_ext/idrep_sc2.json`,
  realized by `r4_lib.realize` (items shaped as decmech.curve_views items); N = 0 over every
  function with aligned occurrences ("orig").
- Scoring: native `tinylm.evaluate.code_tasks.idrep` on `records_from_curve_views(items, N)`,
  max_len 320, batch 16, model loaded in **bf16** (decmech.load_lm loads bf16 on CUDA; fp32
  changes about 10% of the items, see gate G-E2).
- Environment: torch 2.5.1 (py310_env), A100-SXM4-80GB, PYTHONHASHSEED=0.

## How the results answer the question

- Reproduction rule R0: `views.csv` items_differ = 0 for every (arm, seed, cond, N) against the
  stored arrays `results/R3/cpt_v2/idrep6/<tag>.npz` (ok_<cond>_N<N>) and, for the base model,
  `results/R4/idrep6/sc2_3b.npz`.
- `summary.csv`: accuracy per arm, condition and N (seed mean, SD).
- Paper numbers: derived in code/r3q_analyze3.py from these arrays.

## How to run it

On the original machine: `source l5_env.sh; export WHYSCALE_CACHE=<data>/s25_run/eval_corpus`

    $PY experiment.py --arm plain --seed 1337     # one model, all 29 cells
    $PY experiment.py --all
    $PY experiment.py --summarize                 # check_against_stored.csv, summary.csv

Smoke test (one GPU, 40 functions): `$PY experiment.py --smoke --arm plain --seed 1337`; with a
subset the bf16 batches differ, so a few items (0-4 of about 500) may differ: wiring only.

## Results

12 Dec 2026: 10 models x 29 cells (orig N = 0; 7 conditions x N = 1, 2, 4, 8): 0 items differ
from the stored arrays.
