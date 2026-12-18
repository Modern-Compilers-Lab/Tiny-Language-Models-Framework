# Renamed-use accuracy, halfvar - plain, per seed (0.5B, 3B, 3B quartervar) [rebuilt from stored outputs]

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only). Nothing was re-scored: no model is
loaded.

## Question

After continued pretraining (900M tokens of Python, LR 2e-5, 3 seeds per arm) with half of each function's local
variables renamed to random strings (halfvar) or without renaming (plain), how much more often does the model
reproduce a later use of a renamed variable, per seed, at Qwen2.5-Coder-0.5B and StarCoder2-3B; and with a quarter
renamed (quartervar) at 3B?

## Hypothesis

halfvar - plain > 0 in every seed under random strings and natural (token-matched) names, about the same size at
both scales under random strings; no change on original names.

## How the experiment works

`../r3_stored.py` runs the original analysis scripts from `pretrained_code` (runs/work/code) unchanged, in the
cell's process, with every write redirected into the run folder (the stored analysis files are never touched; the
scripts that append to results.csv are never imported). One cell per script:

| cell | script | stored analysis it must reproduce |
|---|---|---|
| q05lr2 | r3v2_analyze.py (primary = paper eval, R4 views, LR rule) | results/R3/cpt_v2/analysis/q05lr2.json |
| sc2lr2 | r3s_analyze.py (3B a=1 and a=.75, benchmarks, tolerance, cross-scale) | results/R3/cpt_v2/analysis/sc2lr2.json |
| d7_quarter | r3q_analyze3.py (3B quartervar, 3 seeds) | results/R3/forgetting/D7/D7_sc2_quarter_3seed.json |

Raw inputs (stored, read only): per-occurrence identifier results results/R3/eval/<tag>.npz (paper eval),
results/R3/cpt_v2/idrep6/<tag>.npz and results/R4/idrep6/*.npz (R4 views), <ablation runs>/qwen/{qwen05,sc2_3b,
cpt_main_*}_t4.npz (base and LR-1e-4 models); per-task scored benchmarks results/R3/bench/scored/*.jsonl; canonical
losses results/R3/forgetting/D5/canon_*.json. Intervals: 2,000 bootstrap resamples over functions (rng 0), as in
the scripts.

## Outputs

- `check_against_stored.csv`, `check_by_section.csv` (per cell): every leaf of the rebuilt json against the stored
  json. Result: q05lr2 primary 136/136 and views 538/538 equal bit for bit; its bench and lr_rule sections differ
  because the stored q05lr2.json is a snapshot taken on 21 Nov when only seed 1337 was scored (the 3-seed benchmark
  analysis is ../benchmarks_05b). sc2lr2 and d7_quarter: all leaves equal up to 1.1e-16 (summation order of means,
  numpy 2.2.6).
- `values_<cell>.csv`: every numeric leaf (analysis, path, value).
- summary run: `paper_values.csv` (the printed quantities, with per-seed values), `check_summary.csv`.

## How the results answer the question

Rules from runs/work/protocols, set before the LR-2e-5 runs were compared, not from these results:

1. 0.5B, random strings (paper eval, idrep N8): protocols/R3_cpt_scale.md Amendment 1, "Reading rule for the decisive
   test (qwen05 @2e-5; fixed now)": d = halfvar - plain, paired per seed; "benefit survives at LR 2e-5" iff d > 0 in all
   3 seeds AND the pooled 95% interval excludes 0.
2. 3B, random strings: R3_cpt_scale.md Amendment 1 says StarCoder2 at 2e-5 uses the original reading rules
   ("Comparisons and reading rules (fixed now)"): "gain holds" iff d(idrep N8) > 0 in all 3 seeds AND mean d >= +.010
   AND mean d(idrep N0) >= -.010; "gain with a cost on original code" if N0 < -.010; otherwise "no reliable gain".
3. Natural (token-matched) names: R3_cpt_scale.md Amendment 1 lists R4 view nat_tm N8 as "reported in the same format
   ... not part of the verdict". No pre-set rule; read as sign in each seed and interval (descriptive).
4. "About the same size at both scales": the original scale rule (R3_cpt_scale.md) calls a larger model's gain "similar"
   if its mean d is within +-.020 of the 0.5B reference +.059, a reference measured at LR 1e-4; Amendment 1 changed the
   LR to 2e-5 without restating the reference. The 0.5B - 3B difference at LR 2e-5 (code/r3s_analyze.py cross_scale) is
   a between-experiment comparison with no pre-set rule (descriptive; interval including 0 = same size).
5. "No change on original names": the N0 cost threshold of rule 2 (mean d(idrep N0) >= -.010), applied at both scales.
6. 3B quartervar rows: protocols/R3_forgetting.md Amendment 7 (3-seed pooled verdict): (a) quartervar - plain on R4 rand
   N8 interval > 0 AND >= 0.5 x (halfvar - plain); (b) MBPP full upper 95% bound >= 0.
7. 3B MBPP cost and a=.75 tolerance (Section 7 rows): R3_forgetting.md Amendment 4: a=.75 applied unchanged; tolerance
   met iff every run is within .05 of base on HumanEval and MBPP full and .02 on idrep N0. The 3B a=1 MBPP difference
   itself has no rule (R3_cpt_scale.md Amendment 1 reports benchmarks "not part of the verdict").

Confirmed if rules 1, 2 and 5 are met and the natural-name difference is positive in every seed at both scales;
refuted if rule 1 or 2 fails; otherwise partly. Rules 6 and 7 are reported with their own outcome.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --all              # 3 cells (analysis q05lr2, sc2lr2, d7_quarter; source stored), CPU, a few minutes
    $PY experiment.py --summarize        # paper_values.csv (the printed numbers), check_summary.csv

## Rebuilt vs re-scored

Rebuilt here: every statistic from the stored per-item outputs. Not done: re-scoring the stored checkpoints
(identifier evaluation table4_items / r4_idrep, about 0.4 GPU-h per 0.5B model and 0.8 per 3B model from
logs/r3/*.eval.log and *.r4views.log); that is a separate question and must not be mixed with these rows.

## Results

[rebuilt from stored outputs] Printed values and audit outcome (rows of
question pretrained/renamed_accuracy_seeds; all 25 are PASS R0 = MATCHING EXACTLY); per-seed values not printed in the
paper from the summary run 2026-12-17_171746_summary `paper_values.csv`. halfvar - plain accuracy, [95% bootstrap over
functions].

| rule | quantity | printed | per seed 1337 / 1338 / 1339 | rule outcome | audit |
|---|---|---|---|---|---|
| 1 | 0.5B random strings (paper eval) | +.029 [.024, .033] | +.030 / +.028 / +.028 | benefit survives | MATCHING EXACTLY |
| 5 | 0.5B original names N0 | -.002 [-.004, +.000] | -.00504 / +.00040 / -.00114 | >= -.010: met | MATCHING EXACTLY |
| 3 | 0.5B natural names (nat_tm N8) | +.018 | +.01748 / +.01658 / +.02041 | > 0 in every seed | MATCHING EXACTLY |
| 2 | 3B random strings (paper eval) | +.031 [.028, .034] | +.029 / +.032 / +.032 | gain holds | MATCHING EXACTLY |
| 5 | 3B original names N0 | -.002 [-.004, -.001] | -.00074 / -.00259 / -.00351 | >= -.010: met (interval excludes 0) | MATCHING EXACTLY |
| 3 | 3B natural names (nat_tm N8) | +.009 [.007, .012] | +.01156 / +.00715 / +.00941 | > 0 in every seed | MATCHING EXACTLY |
| 4 | 0.5B - 3B, random strings | -.002 [-.008, +.003] | | interval includes 0 (descriptive) | MATCHING EXACTLY |
| 6 | 3B quartervar, random (R4 view) | +.025 [.022, .028] | +.025 / +.027 / +.023 | (a) met (3B halfvar R4 view +.031) | MATCHING EXACTLY |
| 6 | 3B quartervar, MBPP full | -.006 [-.021, +.009] | -.004 / -.016 / +.002 | (b) met | MATCHING EXACTLY |
| 7 | 3B halfvar - plain MBPP full, a=1 | -.047 [-.062, -.032] | negative in all three seeds (printed "3") | no rule (descriptive) | MATCHING EXACTLY |
| 7 | 3B a=.75 runs passing the tolerance | 2 of 6 | every halfvar run fails it on MBPP (3) | not met | MATCHING EXACTLY |
| - | identifier test size, 0.5B / 3B: uses / functions | 20,223 / 1,979; 28,220 / 1,994 | | | MATCHING EXACTLY |

Answer: confirmed. halfvar - plain is positive in every seed under random strings and natural names at 0.5B and 3B
(rule 1: benefit survives; rule 2: gain holds), with a cost on original names above the -.010 threshold at both
scales (at 3B the small cost has an interval excluding 0). The random-string gain is about the same at both scales
(difference interval includes 0; descriptive, between experiments; by the original scale rule against the LR-1e-4
reference +.059 the 3B gain would be outside +-.020). Quartervar meets Amendment 7; the 3B a=.75 recipe does not meet
the Amendment-4 tolerance (2 of 6).

Limits: 3 seeds per arm; intervals cover function sampling only; the cross-scale comparison uses independent
bootstraps of separate experiments (different tokenizers, models and test sets); the q05lr2 bench and lr_rule sections
are a 21 Nov one-seed snapshot (see Outputs; the 3-seed benchmarks are in ../benchmarks_05b); nothing re-scored (stored
per-occurrence outputs only).
