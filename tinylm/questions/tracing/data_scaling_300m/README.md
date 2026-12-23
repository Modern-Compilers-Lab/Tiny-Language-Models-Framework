# Scaling out low-diversity data (300M programs)

Status: logs and stored done for alpha and beta (23 Dec 2026); retrain not run (alpha and
beta). Papers: TinyLM paper,
Sec. q2a "Scaling Out Data", fig:alpha_300 (`figures/alpha_300.png`), App. ap:q2a_extended
fig:beta_300 (`beta300_10_check.png`); the ICLR paper, App. C.2 / Fig. 14 ("a
300M-snippet run with 30 checkpoints peaks at 40% then collapses"). Inventory ids TL-O2, TL-O3,
ICLR-9 (300M part), and the data-scaling half of TL-D5. Compute: retrain, 300M programs
is about 15x the 20M run (about 22 hours alpha, 3 days beta on 4 A100) plus 30 x 6 x 1,024
greedy traces (about 6 A100-hours) per language; stored, the scoring only.

## Question

If low name diversity were only a data-size problem, more data would fix it. Does a TinyTracer
trained on 300M Tiny-alpha programs (15x the base run) trace the OOD sets, unseen names in
particular, better?

## Hypothesis

No. Unseen-name accuracy rises early (around 40% at 40M programs) and then falls to about 0%;
deeper nesting and mixed operators stay at 0% throughout; ID stays near 100%.

## How the experiment works

- Data: Ibrahim's RQ1 alpha (beta) generator with `--num-snippets 300000000` (TRAIN_CAP set to
  300M in `data_preparation_CB_parallel.py`); test sets as in `tracing/ood_variants` (ID plus LS,
  DN, DCF, MO, UV).
- Models: TinyTracer 21M, seed 1, 30 checkpoints (`eval_interval = max_iters / 30`: one per 10M
  programs).
- Measurement: hard and soft match (`definition="rq2"`) of every checkpoint on every test set.
- Sources: `logs` (`ibrahim_logs/experiment_reboot`, folders of exp2), `stored` (their exp2
  checkpoints; path patterns at the top of experiment.py, to confirm on the original machine), `retrain`
  (TinyLM, 30 snapshots).

## How the results answer the question

- Confirmed if UV peaks at or below 50% within the first 100M programs and is below 5% at the
  last checkpoint, DN and MO are below 1% at every checkpoint, and ID is above 99% at the end.
- Refuted if UV at 300M is higher than its peak, or above 20%.
- Reproduction: the figures print no numbers, the text gives: UV peak about 40% at 40M, then near
  0%; DN and MO at 0%. `logs`/`stored` (R0 against the logs; R2 ±0.03 against these read-offs);
  `retrain` (R2: peak position within ±20M, peak height ±0.1 given one seed, end value ±0.03).
- Printed numbers: `papers/tinylm/numbers_tinypy.csv` and `papers/iclr2027/numbers_tinypy.csv`,
  rows tagged `tracing/data_scaling_300m`.

## How to run it

    python experiment.py --all --source logs                  # original machine, CPU
    python experiment.py --all --source stored --on lanes     # original machine
    python experiment.py --all --source retrain --on cluster  # 4 GPUs, long
    python experiment.py --summarize    # fig_300m_curves.csv, uv_peak.csv, last_checkpoint.csv, figures

Smoke test (CPU, < 1 min): `python experiment.py --smoke --language alpha --source retrain`.

## Results

One 300M run per language (seed 1), 30 checkpoints (one per 10M programs), 1,024 programs per set,
hard match in %. Sources: `logs` = their `exp2_{alpha,beta}` model-eval.log files; `stored` = their
exp2 checkpoints re-scored on their test files. Files:
`results/tracing/data_scaling_300m/2026-12-17_161444_summary/{uv_peak,last_checkpoint,fig_300m_curves}.csv`
(alpha stored: run `2026-12-14_180605`); beta stored: two runs, combined:
`2026-12-15_170857_language-beta_source-stored/scores.csv` (checkpoints 1-26; it stopped when the
machine rebooted) and `2026-12-23_002654_language-beta_source-stored/scores.csv` (checkpoints
27-30, `TINYLM_FROM_CHECKPOINT=27`). Same test files and scoring rule; the first run halved the
batch for a whole set when it ran out of GPU memory, the second splits only the batch that does
not fit (greedy decoding, same items).

| language | source | UV peak (at) | UV at 300M | max DN | max MO (at) | ID at 300M |
|---|---|---|---|---|---|---|
| alpha | logs | 40.43 (40M) | 0.49 | 0.00 | 0.10 (60M) | 99.90 |
| alpha | stored | 40.43 (40M) | 0.49 | 0.00 | 0.10 (60M) | 99.90 |
| beta | logs (gaps: 21 of 30 ID values) | 46.00 (20M) | 0.78 | 0.00 | 1.56 (40M) | 99.02 |
| beta | stored | 45.90 (20M) | 0.88 | 0.00 | 1.56 (40M) | 99.02 |

Alpha UV over training (logs, %): 17.68, 34.18, 34.67, 40.43 at 10-40M, then 11.72 at 50M,
at most 7.13 from 70M on, below 1.1 from 240M on, 0.49 at 300M.

Beta UV over training (stored, %): 34.57, 45.90 at 10-20M, then 14.65 at 30M, at most 19.14
from 30M on, below 5 from 210M on, 0.88 at 300M. Beta MO (stored): 1.56 at 40M, 0.49 at 20M,
at most 0.20 elsewhere, 0.00 from 80M on. Beta ID (stored): 64.16 at 30M (lowest), at least 97.36
from 240M on, 99.02 at 300M.

**Answer: confirmed for alpha; partly for beta.** This README's rule: "Confirmed if UV peaks at or
below 50% within the first 100M programs and is below 5% at the last checkpoint, DN and MO are
below 1% at every checkpoint, and ID is above 99% at the end." Alpha meets every part in both
sources (peak 40.43 at 40M, end 0.49, DN max 0.00, MO max 0.10, ID 99.90). Beta meets every part
except MO, which reaches 1.56% at 40M (logs, and the same 1.56 in the stored re-scoring of all
30 checkpoints: peak 45.90 at 20M, end 0.88, DN max 0.00, ID 99.02). Not refuted for either: UV
at 300M is far below its peak and below 20%.

Paper comparison (audit: `papers/tinylm/numbers_tinypy.csv` rows tagged `tracing/data_scaling_300m`,
`papers/iclr2027/numbers_tinypy.csv` App. C.2 / Fig. 14):
- UV peak "40%" (TinyLM, ICLR) vs 40.43: MATCHING EXACTLY at the printed precision (audit PASS R0).
- UV peak position 40M (ICLR): MATCHING EXACTLY.
- UV "near 0%" at the end vs 0.49: MATCHING EXACTLY (audit PASS R0).
- DN "stays at 0%" vs max 0.00: MATCHING EXACTLY. MO "stays at 0%" vs max 0.10: audit PASS R0
  (0.10 is one program in 1,024 at one checkpoint).
- The beta figure (fig:beta_300) prints no number: NOT CHECKED. retrain: NOT RUN.
- stored vs logs (alpha, 180 test-checkpoint pairs): 112 identical at the logs' 4 decimals, the
  rest differ by at most 0.68 points (7 programs; UV at 20M). Beta, 150 pairs (the 30
  checkpoints x 6 sets, less the 30 values missing from the logs): 76 identical, at most 0.68
  points apart (ID at 130M: 93.16 stored, 92.48 logs).

Limits:
- One run per language, no seeds; the claims are about one training trajectory.
- Beta logs have gaps (ID missing at 9 of 30 checkpoints, UV at 3); the stored re-scoring has
  every checkpoint, and its UV peak is at the same checkpoint (20M) as in the logs.
- Retrain (300M programs, about 15x the 20M run) not run, for alpha and beta, and not in the queue.
- The logs and stored cells use their test files, so the 64-vs-4-process difference of
  `tracing/ood_variants` does not affect these numbers (the retrain path also scores their files,
  `regenerated=False`).

## Notes

- fig:beta_300's caption says a checkpoint every 30M; the code saves 30 checkpoints over 300M
  (every 10M) and viz.ipynb plots x = 10M per checkpoint. Follow the code.
- The exp2 training script starts with `time.sleep(6*3600)`; irrelevant for TinyLM.
- The RV (renamed-variable) evaluation of the 300M run at 1% diversity
  (`Q1/evaluation/exp2_alpha/semantic_preserving_edits_scripts/`) is narrative only (TL-D5).
