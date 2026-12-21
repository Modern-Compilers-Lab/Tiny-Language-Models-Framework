# Base model on five out-of-distribution test sets

Status: complete (21 Dec 2026). logs and stored done (alpha, beta). Retrain, one seed per
language, scored on their test files: alpha (18 Dec), beta (21 Dec). Papers: TinyLM paper,
Sec. q2a "OOD variants" (fig:id_vs_ood) and "Evaluation of the Base Model" (ID 99.71, DCF
93.16, LS 63.48, MO 0, UV 4.59, DN 0), App. ap:q2a_extended (beta: the ALiBi row of
tab:combined-ablation-extended, ID 99.22, LS 69.53, DN 0, MO 0, DCF 81.35, UV 1.27); the ICLR
paper, App. C.2 (ID 99.71% vs unseen names 4.59%). Inventory ids TL-O0, TL-O1, ICLR-9
(base numbers). Compute: stored, 2 models x 6 test sets x 1,024 greedy traces, under an
A100-hour; retrain, 1h30 (alpha) and 4h30 (beta) on 4 A100 plus scoring, on the cluster.

## Question

A TinyTracer trained on Tiny-alpha programs traces in-distribution programs almost perfectly. Does
it also trace programs that differ in length, nesting, control-flow density, operators or
variable names from what it saw?

## Hypothesis

It generalizes partly to denser control flow and longer snippets, and fails on deeper nesting,
mixed operators and unseen variable names.

## How the experiment works

- Data: Ibrahim's RQ1 generators (`tinylm/originals/research_question_1/data_generation/{alpha,beta}_0.X/`)
  for training (20M programs) and ID test (positional split, first 1,024 of 2,048 scored), and the
  five OOD variants in `.../OOD/`: `longer_snippets` (LS: up to 20 lines, keep > 10),
  `deeper_nesting` (DN: depth up to 4, keep >= 3), `denser_snippets` (DCF: the at-most-2-ifs-per-level
  filter inverted), `mixed_ops` (MO: + and - in the same program), `hidden_variables` (UV: rarity
  1/10, names from past the training window).
- Models: TinyTracer 21M (ALiBi, character tokenizer: 52 tokens alpha, 57 beta), seed 1.
  Ibrahim evaluated `best-model.pth` (lowest validation loss among 10 checkpoints).
- Measurement: hard (exact) and soft (final state) match of the greedy trace, `definition="rq2"`.
- Sources: `logs` reads their `model-eval.log` files under `ibrahim_logs/experiment_reboot`;
  `stored` re-scores `experiment_reboot/exp1_{language}/best-model.pth` on their test files
  (`ibrahim_datasets/experiment_reboot/...`; both path patterns are set at the top of
  experiment.py and must be confirmed on the original machine); `retrain` regenerates the data and trains with
  `tinylm.train` (10 snapshots), and scores the last snapshot on regenerated OOD sets.

## How the results answer the question

- Confirmed if ID > 99%, DCF and LS between 40% and 99%, and DN, MO, UV below 10% (alpha).
- Refuted if the OOD sets are traced as well as ID, or LS/DCF fail like DN/MO/UV.
- Reproduction: `logs` and `stored` (R0): ID 99.71, DCF 93.16, LS 63.48, MO 0, UV 4.59, DN 0
  (alpha); 99.22 / 69.53 / 0 / 0 / 81.35 / 1.27 (beta) at 2 decimals. `retrain` (R2, one run):
  within ±0.03 absolute; the OOD sets are regenerated with the scripts' own seeds, and the last
  snapshot is used instead of the best-validation one, so small shifts are expected.
- Printed numbers: `papers/tinylm/numbers_tinypy.csv` and `papers/iclr2027/numbers_tinypy.csv`,
  rows tagged `tracing/ood_variants`.

## How to run it

    python experiment.py --all --source logs                # original machine, CPU
    python experiment.py --all --source stored --on lanes   # original machine
    python experiment.py --all --source retrain --on cluster # 4 GPUs
    python experiment.py --summarize                        # base_model_ood.csv (hard, %)

Smoke test (CPU, < 1 min): `python experiment.py --smoke --language beta --source retrain`.

## Results

Hard match, %, 1,024 programs per set, one model per row (seed 1). Sources: `logs` = their
`exp1_{alpha,beta}` model-eval.log files; `stored` = their `best-model.pth` re-scored on their test
files; `retrain` = TinyLM retrain, last snapshot. Files:
`results/tracing/ood_variants/2026-12-17_161407_summary/base_model_ood.csv` (from the run folders
`2026-12-17_161103/161110_*_logs`, `2026-12-14_173520_alpha_stored`, `2026-12-15_182050_beta_stored`,
`2026-12-15_202824_alpha_retrain`, `2026-12-15_220820_beta_retrain`); the two "their test files"
retrain rows come from the run folders named in the row.

| language | source | ID | DCF | LS | DN | MO | UV |
|---|---|---|---|---|---|---|---|
| alpha | printed (TinyLM Sec. q2a) | 99.71 | 93.16 | 63.48 | 0 | 0 | 4.59 |
| alpha | logs | 99.90 | 92.58 | 54.79 | 0.00 | 0.78 | 3.52 |
| alpha | stored | 99.90 | 92.48 | 54.79 | 0.00 | 0.78 | 3.42 |
| alpha | retrain, regenerated sets (64 processes, easier) | 99.71 | 98.93 | 77.54 | 0.00 | 0.00 | 2.83 |
| alpha | retrain, their test files (`2026-12-18_193704`) | 99.71 | 93.16 | 58.59 | 0.00 | 0.00 | 1.46 |
| beta | printed (tab:combined-ablation-extended) | 99.22 | 81.35 | 69.53 | 0 | 0 | 1.27 |
| beta | logs | 99.22 | 81.35 | no value | no value | no value | 1.27 |
| beta | stored | 99.32 | 81.54 | 69.53 | 0.00 | 0.00 | 1.27 |
| beta | retrain, regenerated sets (64 processes, easier) | 98.83 | 92.68 | 67.68 | 0.00 | 0.00 | 5.27 |
| beta | retrain, their test files (`2026-12-21_064927`) | 98.83 | 80.66 | 60.94 | 0.00 | 0.00 | 3.22 |

In `2026-12-21_064927` the sets regenerated with 4 processes that differ from their files give
LS 42.38 and DCF 80.66 (`regenLS`, `regenDCF`); the other four are equal to their files and
are not scored twice. Same model and snapshot as the 16 Dec beta row (last snapshot of
`trained-768e0cca32c9e5d6`). Three sets did not fit on the GPU at batch 64 and were scored at
batch 32 (greedy decoding: same programs, same rule).

Retrain against their model on their test files (DCF and LS only; per-checkpoint scoring of
17 Dec: `runs/work/.../ood_alpha_dcf_ls_trajectory_20261217.csv`; beta rows in
`.../work/ood_beta_{his,ours}_late.csv`):

| model, their test files | DCF last | LS last | DCF mean of last 3 | LS mean of last 3 |
|---|---|---|---|---|
| alpha, their checkpoints 0.80-1.00 | 92.48 | 54.79 | 92.35 | 58.76 |
| alpha, our retrain snap080-100 | 93.16 | 58.59 | 91.80 | 54.26 |
| beta, their checkpoint 0.70 only | 79.10 | 71.68 | not run | not run |
| beta, our snap070 only | 71.97 | 65.04 | not run | not run |

**Answer: confirmed** by this README's rule ("Confirmed if ID > 99%, DCF and LS between 40% and
99%, and DN, MO, UV below 10% (alpha)"): alpha logs and stored give ID 99.90, DCF 92.48-92.58,
LS 54.79, DN 0.00, MO 0.78, UV 3.42-3.52; the retrain meets it too (also on their files for DCF/LS).
The alpha retrain scored on their test files meets it too (ID 99.71, DCF 93.16, LS 58.59, DN 0.00,
MO 0.00, UV 1.46). Beta (not covered by the rule) shows the same pattern, also for the retrain
scored on their test files (ID 98.83, DCF 80.66, LS 60.94, DN 0.00, MO 0.00, UV 3.22). The
printed alpha row is reproduced on ID, DCF, DN and MO by the retrain (equal values), not on LS
(58.59 vs 63.48) and UV (1.46 vs 4.59); no source log holds the printed row either.

Paper comparison (audit in `papers/tinylm/numbers_tinypy.csv` rows tagged `tracing/ood_variants`,
and `papers/iclr2027/numbers_tinypy.csv` App. C.2):
- alpha ID 99.71, DCF 93.16, LS 63.48, UV 4.59: MISMATCH (their logs: 99.90 / 92.58 / 54.79 /
  3.52; differences 0.19 / 0.58 / 8.69 / 1.07). Same in the ICLR file (ID, UV).
- alpha MO 0: MATCHING WITH ROUNDING against 0.78 (audit "PASS LAST DIGIT"), only because the
  printed value is an integer; the CL row of tab:combined-ablation prints 0.78 for the same
  model, so read it as the same unexplained row. alpha DN 0: MATCHING EXACTLY.
- beta (rows tagged `tracing/positional_encoding_tokenizer`, ALiBi/CL row): ID, DCF, UV MATCHING
  EXACTLY from the logs; LS, DN, MO MISMATCH in the audit only because their exp1_beta evals stop
  before printing an accuracy. The stored cell gives LS 69.53, DN 0.00, MO 0.00, equal to the
  printed values.
- stored vs logs: 5 of the 9 values both have are identical; 4 differ by 1-2 programs out of 1,024
  (at most 0.19 points: alpha DCF, UV; beta ID, DCF). Cause not checked.
- retrain vs printed (R2), alpha on their files: ID 99.71, DCF 93.16, DN 0 and MO 0 equal the
  printed values; LS 58.59 vs 63.48 (-4.89) and UV 1.46 vs 4.59 (-3.13) do not reproduce. The same
  configuration retrained in `tracing/positional_encoding_tokenizer` (alpha ALiBi/CL) gives
  LS 56.35, UV 1.56. Beta on their files: ID 98.83 vs 99.22 (-0.39), DCF 80.66 vs 81.35 (-0.69)
  and UV 3.22 vs 1.27 (+1.95) are within ±0.03 absolute, DN 0 and MO 0 equal; LS 60.94 vs 69.53
  (-8.59) does not reproduce.
- On DCF/LS over checkpoints, the mean of the last 3 retrain checkpoints differs from their model by
  0.55 (DCF) and 4.50 (LS), inside the checkpoint-to-checkpoint range of both runs (their LS
  50.49-66.21 from checkpoint 0.2 on).

Limits:
- One seed per source, no intervals. Checkpoint variance is large: over their checkpoints
  0.2-1.0, DCF spans 86.43-93.65 and LS 50.49-66.21, so one checkpoint is one draw.
- The retrain scores.csv (16 Dec) used OOD sets regenerated with 64 processes. Ibrahim's scripts
  draw variable names from a series that depends on `--num-processes`; their test sets used 4, so
  ours reuse variables more and are easier (alpha DCF +5.8 to +8.7, LS +13.3 to +19.1 points on
  the same snapshots from snap040 on). Fixed: retrain cells now score their files plus `regen*`
  sets made with 4 processes. Alpha was scored again this way on 18 Dec (`2026-12-18_193704`),
  beta on 21 Dec (`2026-12-21_064927`).
- Regenerated sets now equal their files byte for byte for alpha DN, DCF, MO, UV and beta DN, MO, UV;
  alpha LS (script edited after their file) and beta DCF/LS (other seed or script version) cannot
  be regenerated exactly.
- Beta DCF/LS over checkpoints on their files: only one checkpoint each (their 0.70, our snap070);
  the rest was stopped to free GPUs on 17 Dec. The last-snapshot beta row above is a single draw:
  its LS (60.94) is below their stored model (69.53) by more than the alpha LS gap.
- Their OOD test sets (4 processes) differ from their training data (64 processes) in name reuse as
  well, so part of each OOD drop may be a naming shift. Measuring it (stored model on 64-process
  sets) is planned at low priority, not run.
- Retrain uses the last snapshot; their `best-model.pth` equals their checkpoint_1.00 on DCF and LS.

## Notes

- The alpha base model is the ALiBi-CL row of tab:combined-ablation; that table prints MO 0.00
  in the ALiBi row and 0.78 in the CL row of the same model (paper inconsistency;
  `tracing/positional_encoding_tokenizer`).
- The beta numbers come from tab:combined-ablation-extended; TL-O5's caption gives other beta ID
  values (92.68, 94.82) for the nesting models.
- `hidden_numbers` exists in the OOD folder but is not in the paper.
- Smoke runs use TinyLM's native generator for every set (the original scripts need many
  processes).
