# Diversity sweep (ICLR): accuracy on renamed programs during training

Status: done (14-15 Dec 2026): legacy and native, 18 models x 24 checkpoints each;
answer confirmed. Papers: the ICLR paper, Sec. 4.1,
Fig. 2 (fig:diversity-sweep, `figures/plot_grid_percentage.png`); inventory id ICLR-1.
Compute: 6 diversities x 3 seeds x 24 checkpoints x 2,048 greedy traces; about 5 min per
checkpoint on one A100, 432 checkpoints = 36 A100-hours (legacy and native each).

## Question

Does a TinyTracer's accuracy on programs whose variables are renamed to unseen names depend on
the diversity of the names it saw in training, and does that gap close with more training?

## Hypothesis

At 0.5% and 1% diversity, renamed accuracy stays far below in-distribution accuracy (about 20%
and 35-40% at the end of training) and does not close with more data; from 10% upward it
approaches in-distribution accuracy (within a few points at 20% and above).

## How the experiment works

- Data: Aziz's 1,024-program curve test pool (skeleton seed 909091, regenerated with
  `tinylm.data.tinypy.legacy.generate_skeleton`): ID = names from the first pct% of the name
  space (the model's own diversity); OOD = the same programs with names from the reserved last
  15% (never seen in training at pct <= 85%). Row i of ID and OOD share a skeleton.
- Models: Aziz's TinyTracers (21M, 12L/16H/384d, ALiBi), diversity 0.5, 1, 10, 20, 40, 70%,
  seeds 2345, 97346, 4089576, checkpoints shard000-shard023 (one per 1M training snippets;
  asset `aziz_checkpoints`).
- Measurement: greedy exact match of the complete trace (their evaluator, `definition="dry"`).
  ID accuracy = mean(id_correct). Renamed accuracy as plotted = mean(id_correct AND
  ood_correct): the programs traced correctly before renaming that stay correct after, divided by
  ALL 1,024 programs (shared denominator; `ood_acc`). `ood_acc_all` (plain OOD accuracy) is
  kept for reference. Mean and SD over the 3 seeds per point.
- Implementations: `legacy` runs `tinylm/originals/dry_framework_new/03_evaluation/eval_checkpoint.py`
  in curve mode (needs `aziz_data`, their `1024_{pct}_snippets_test_ID.txt` and
  `1024_snippets_test_OOD.txt`); `native` regenerates the pool and uses
  `tinylm.evaluate.trace_exact_match`.

## How the results answer the question

- Confirmed if at the last checkpoint the renamed accuracy (mean over seeds) is below 50% at
  0.5% and 1% and within 5 points of ID accuracy at 20%, 40%, 70%; and if at 0.5% and 1% the
  gap at 24M is not smaller than at 4M by more than 10 points.
- Refuted if the low-diversity gap closes with training, or high diversity still leaves a gap
  above 10 points.
- Reproduction: Fig. 2 prints no numbers.
  - `legacy` (R0): equal to Aziz's own curve CSVs (`EVAL/curves/eval_pct*_seed*_shard*.csv` on
    the original machine, if they are found) per program; otherwise the figure is reproduced by eye.
  - `native` vs `legacy` (gate G-E1): identical per-program correctness up to bf16 effects
    (|difference| < 0.005 per point).
  - Read-offs from the figure, used as R2 (±0.03) checks: final renamed accuracy about 0.21
    (0.5%), 0.37 (1%), 0.93 (10%), 0.97 (20%), 0.99 (40%, 70%).
- `papers/iclr2027/numbers_tinypy.csv` rows tagged `renaming/diversity_sweep_iclr` hold these
  read-offs (marked "read from figure").

## How to run it

    python experiment.py --all --implementation native --on lanes   # original machine (needs checkpoints)
    python experiment.py --all --implementation legacy --on lanes   # original machine
    python experiment.py --summarize     # fig2_training_curves.csv, fig2_{implementation}.pdf

Smoke test (CPU, < 30 s): `python experiment.py --smoke --pct 0.5 --seed 2345 --implementation native`
(final checkpoint only, 8 programs, tiny random model).

## Results

Runs (14-15 Dec 2026): 6 diversities x 3 seeds (2345, 97346, 4089576), stored
checkpoints shard000-shard023 (no retraining), 1,024 programs, `legacy` and `native`. Summary:
`results/renaming/diversity_sweep_iclr/2026-12-15_170830_summary/fig2_training_curves.csv`
(mean and SD over the 3 seeds). Last checkpoint (24M), legacy; renamed = `ood_acc` (shared
denominator):

| pct | ID acc | renamed acc (SD) | gap ID - renamed at 24M | gap at 4M | native renamed acc |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.9932 | 0.2064 (0.0313) | 0.7868 | 0.7240 | 0.2061 |
| 1 | 0.9876 | 0.3558 (0.1114) | 0.6318 | 0.4417 | 0.3548 |
| 10 | 0.9980 | 0.9463 (0.0458) | 0.0518 | 0.0596 | 0.9450 |
| 20 | 0.9987 | 0.9808 (0.0149) | 0.0179 | 0.0397 | 0.9792 |
| 40 | 0.9993 | 0.9906 (0.0031) | 0.0088 | 0.0374 | 0.9886 |
| 70 | 0.9990 | 0.9941 (0.0052) | 0.0049 | 0.0365 | 0.9925 |

Answer: **confirmed**, by the rule in "How the results answer the question": renamed accuracy
at 24M is below 50% at 0.5% and 1% (0.2064, 0.3558); within 5 points of ID at 20%, 40%, 70%
(gaps 1.8, 0.9, 0.5 points); the low-diversity gap does not close: it is wider at 24M than at
4M (0.5%: 72.4 -> 78.7 points; 1%: 44.2 -> 63.2). At 10% the gap is 5.2 points (the hypothesis
says "approaches"; the rule does not test 10%).

Reproduction:
- `native` vs `legacy` (gate G-E1, |difference| < 0.005 per point): 863 of 864 per-seed points
  (18 models x 24 checkpoints x ID/renamed) pass; one ID point differs by 0.0068 (7 of 1,024
  programs). Seed means differ by at most 0.0033. Gate passes but for that one point (legacy runs
  bf16 autocast, native fp32).
- `legacy` vs Aziz's own curve CSVs (R0): NOT CHECKED (not compared here).
- Paper, Fig. 2 read-offs (R2, audited against `native`): 0.5% 0.21 vs 0.2061 MATCHING EXACTLY;
  1% 0.37 vs 0.3548 WITHIN TOLERANCE R2; 10% 0.93 vs 0.9450 WITHIN TOLERANCE R2; 20% 0.97 vs
  0.9792 MATCHING WITH ROUNDING; 40% 0.99 vs 0.9886 and 70% 0.99 vs 0.9925 MATCHING EXACTLY.
  These are values read off a figure, so only the tolerance class is meaningful.

Limits: 3 seeds, stored checkpoints only; 1,024 programs per point; at 1% the seed SD is large
(0.1114 at 24M), so the 1% curve is not a precise number.

## Notes

- The ICLR figure is the TinyLM/CGO figure's layout with new models: the image is not the
  TinyLM one (different md5, different levels 0.5..70 vs 0.1..80, and here the 0.5%/1% curves
  stay at 20-40% rather than collapsing to 0%). The TinyLM sweep is `renaming/diversity_sweep_tinylm`.
- "70%" is the label Aziz uses for the top level (their generator measures what it uses); the
  TinyLM top level is labelled 80%; renaming/name_diversity measures D_5 = 75.6% (80.0% at
  L <= 4), not the 70% of the generator comment.
- The final-checkpoint accuracies on the 5,120-program evaluation pool are in
  `dry_framework_new/reference_results/eval_final_summary.csv` (not plotted; Sec. 4.2 uses them).
- Aziz's evaluator uses bf16 autocast on CUDA; TinyLM runs fp32.
