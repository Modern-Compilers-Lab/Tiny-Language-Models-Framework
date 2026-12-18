# Choice errors with unrelated functions in the context (0.5B)

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only, no model run).

## Question

Is halfvar's reduction of choice errors (Qwen2.5-Coder-0.5B, LR 2e-5) only a property of short contexts with few
candidate names, or does it persist when one or two unrelated functions are placed before the test function?

## Hypothesis

halfvar - plain choice errors stay negative (all seeds, interval excluding 0) with two unrelated functions in context,
and the difference in differences (two functions minus none) is near 0.

## How the experiment works

- Models: Qwen2.5-Coder-0.5B LR 2e-5 plain / halfvar x seeds 1337-1339 and the base model (scored earlier).
- Context conditions: (a) none (round-3 files `v_*`), (b) one and (c) two unrelated corpus functions prepended (round-4
  files `c1_*`, `c2_*` from code/r1r4_ctx_views.py; functions at least 100 positions away in stream order, no shared
  identifier, at most 320 tokens each; draw results/R1/tables/r4_context_draw.json).
- Classes, shared set (all 7 models x 3 contexts x orig/rand/nat_tm: 20,124 occurrences, 1,971 functions), rates per
  1,000, seed means and the 2,000-resample function bootstrap as in code/r1r4_analyze.py (ported; r1r2_lib imported in
  place). Outputs `rates.csv` (per model, seed mean, change vs (a)), `contrasts.csv` (halfvar - plain per context with
  per-seed values, relative %, `did_vs_a` with interval, base change vs (a), verdict), `check_against_stored.csv`.

## Data

Asset `work`: `r1r3/raw` (a), `r1r4/raw` (b, c); asset `pretrained_results`: `R1/raw2/v_qwen05` (base, a) and
`R1/tables/r4_context.json` (check only); asset `pretrained_code`: r1r2_lib.py.

## How the results answer the question

Rule set before any round-4 scoring: runs/work/protocols/R1r4_context.md, "Reading rule (fixed now, mirroring the
earlier P-M6 rule)". With D_c = choice rate(halfvar) - choice rate(plain) per 1,000, seeds paired, in context
condition c:

- "The choice-error reduction persists with context" iff in condition (c) (two unrelated functions) D is negative in
  all 3 seed pairs AND its pooled 95 % interval excludes 0 (upper bound < 0).
- "Does not clearly persist" if D < 0 in all seeds but the interval includes 0, or signs are mixed; "reverses" if D > 0
  in all seeds and the lower bound > 0.
- Primary view rand (random strings); nat_tm with the same rule as secondary; condition (b) reported with the same rule
  descriptively.
- The hypothesis' second part ("difference in differences (c) - (a) near 0") has no pre-set threshold: the protocol
  lists D_(c) - D_(a) with its interval as descriptive. It is read here as "interval includes 0" (descriptive).

Confirmed if the rule says "persists" under rand and the DiD interval includes 0; refuted if "reverses" or "does not
clearly persist" under rand; otherwise partly.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --source stored      # 1 cell (grid: source = stored); --all runs the same cell

This experiment has no summarize() step (on --summarize the cli exits with "This experiment has no summarize() function."); the check
against the stored table is written by the cell itself (`check_against_stored.csv`).

## Rebuilt from stored outputs vs re-scored

Rebuilt from stored outputs only. R0 against r4_context.json: max |diff| 0.0 over all estimates and bounds of rates,
pooled rates, per-seed and pooled differences, relative differences, changes vs (a), DiD and base change
(run 2026-12-17_171103_source-stored). Re-scoring (b) and (c) on GPU is not done; the stored logs
(work/r1r4/logs) give 75-102 min per model for both contexts (7 models, about 10.5 process-hours; 1.6 h wall time
on 2 GPUs per FINDINGS_round4_context.md).

## Results

halfvar - plain choice errors, random strings: -24.2 / -23.9 / -24.0 per 1,000 with 0 / 1 / 2 extra functions;
natural tm -12.6 / -10.5 / -12.2; DiD (c) - (a), random, +0.3 [-2.7, 3.2]. All printed values pass R0.

[rebuilt from stored outputs] Printed values and audit outcome (rows of
question pretrained/context_functions); per-seed values from run 2026-12-17_171103_source-stored `contrasts.csv`.
halfvar - plain choice errors per 1,000, [95% function bootstrap].

| quantity | printed | per seed 1337 / 1338 / 1339 | rule outcome | audit |
|---|---|---|---|---|
| random, 0 / 1 / 2 extra functions | -24.2, -23.9 and -24.0 | (c): -23.3 / -23.2 / -25.4 | (c) -24.0 [-27.2, -20.9]: persists | MATCHING EXACTLY |
| natural tm, 0 / 1 / 2 extra functions | -12.6, -10.5, -12.2 | (c): -13.3 / -11.7 / -11.4 | (c) -12.2 [-14.6, -9.8]: persists | MATCHING EXACTLY |
| DiD (c) - (a), random | +0.3 [-2.7, 3.2] | | interval includes 0 | MATCHING EXACTLY |

Answer: confirmed. Under random strings (primary) and natural tm, halfvar - plain is negative in all 3 seed pairs with
two unrelated functions in the context and the interval excludes 0 ("persists", as also stated in
results/R1/FINDINGS_round4_context.md, "Verdict (rule fixed in advance)"); the difference in differences includes 0.

Limits: 3 seeds per arm; intervals cover function sampling only; one or two short prepended functions chosen to share
no renamed names (protocol caveat: longer or more confusable contexts not tested); nothing re-scored (stored
per-occurrence outputs only).
