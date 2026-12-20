# Diversity sweep (TinyLM): does name diversity remove brittleness to renaming?

Status: done (21 Dec 2026), one seed: logs, stored and retrain for all 6 levels. Answer
confirmed on logs and stored; the retrain meets the rule at five levels and misses it at 40%
(see Results).
Papers: TinyLM paper, Sec. "Testing the hypothesis", fig:percentages_small_scale
(`figures/plot_grid_percentage_6.png`); inventory id TL-D3 (TL-D4 is the unused 4-panel variant).
Compute: stored, 6 levels x 24 checkpoints x about 2,000 greedy traces, about 2
A100-hours per level on the original machine; retrain, 1h30 on 4 A100 per level (24M programs, OPT recipe)
plus the same scoring, about 25 A100-hours in all on the cluster (40% and 80% were trained on 1
A100 each with gradient accumulation instead: about 9 h of training and 1 h of scoring per level);
logs, seconds.

## Question

Is a TinyTracer's failure on renamed variables caused by low name diversity in its training
data, so that raising the diversity removes it?

## Hypothesis

At 0.1% and 1% the accuracy on unseen names rises early in training and then collapses to about
0% while ID accuracy reaches 99%; at 10% and 20% it stays near 80-90%; at 40% and 80% it tracks
ID accuracy.

## How the experiment works

- Data: Ibrahim's RQ2 generator (`tinylm/originals/research_question_2/data_generation/
  tinypy_code_tracing_generator_parallel.py`, run unchanged via
  `tinylm.data.tinypy.legacy.generate_rq`, seed 454647) with `rarity` = q = 0.001 ... 0.8;
  24M programs; positional split test 2,048 / val 10,000 / train rest (`rq_split`; the
  determinism filter is bypassed as in their `data_preparation_CB_parallel.py`). Test = the first
  1,024 programs of the test file (`simple_arch.py` reads `examples[:1024]`).
- Renamed (RV) set, per checkpoint: the test programs that checkpoint traced correctly, every
  variable renamed with the RQ2 renamer (`names.coverage(q).reserved(seed=564)`, the LCG that
  starts at 85% of the name space, so names are unseen for q <= 85%), trace unchanged
  (renaming preserves semantics; their `test_prep.py` re-traces and gets the same trace).
- Models: TinyTracer 21M (12L/16H/384d, ALiBi, tokenizer v1, 52 tokens), seed 1, 24 checkpoints
  (one per 1M programs).
- Measurements: hard (exact) match of the full trace, `definition="rq2"` (simple_arch.py).
  `id_acc` = correct / 1,024. `rv_retention` = RV correct / ID correct (what the figure plots:
  the RV file holds only the correctly traced programs and simple_arch divides by its length).
  `rv_shared` = RV correct / 1,024 (what the paper text says is plotted).
- Sources: `logs` reads the `hard-accuracy` lines of their `model-eval.log` files
  (`eval_jobs1_{checkpoint}_{task}_p_{q}/`, asset `ibrahim_logs`, what `viz.ipynb` scraped);
  `stored` re-scores their checkpoints (asset `ibrahim_checkpoints`, folders `checkpoints1_{q}`;
  test files from `ibrahim_datasets` `data_{q}_p/test.txt`); `retrain` regenerates and retrains
  with `tinylm.train` (recipe `TINYTRACER`).

## How the results answer the question

- Confirmed if at the last checkpoint `rv_retention` is below 10% at q = 0.1% and 1%, above 70%
  at 10% and 20%, and within 5 points of ID accuracy at 40% and 80%, with ID accuracy above 95%
  everywhere.
- Refuted if the low-diversity runs keep RV accuracy close to ID accuracy, or the high-diversity
  runs do not.
- Reproduction (the figure prints no numbers; read-offs are R2 checks):
  - `logs` (R0): the points equal the log values, which are what viz.ipynb plotted.
  - `stored` (R0 per checkpoint): `rv_retention` and `id_acc` equal to the log values at 0.01%
    (the logs print 2 decimals). Differences point to a renamer-state or subset mismatch.
  - `retrain` (R2, one seed): last-checkpoint curves within ±0.03 of the figure read-offs: ID
    about 99.5% everywhere; RV about 0% (0.1%), 2% (1%), 80% (10%), 85% (20%), 98% (40%, 80%);
    peaks about 27% at 3M (0.1%) and 69% at 3M (1%).
- `papers/tinylm/numbers_tinypy.csv` rows tagged `renaming/diversity_sweep_tinylm` hold these
  read-offs (marked "read from figure").

## How to run it

    python experiment.py --all --source logs                     # original machine, CPU
    python experiment.py --all --source stored --on lanes        # original machine, 1 GPU per level
    python experiment.py --all --source retrain --on cluster     # 4 GPUs per level
    python experiment.py --summarize      # fig_percentages_small_scale.csv, fig_sweep_{source}.pdf

Smoke test (CPU, < 1 min each): `python experiment.py --smoke --level 1 --source retrain`
(24 native programs, 4 training steps, 2 snapshots) and `--source stored` (tiny random model).

## Results

Runs: `logs` (17 Dec) and `stored` (15 Dec) for 0.1, 1, 10, 20, 40, 80%, Ibrahim's
one seed (base_seed 1), 24 checkpoints; `retrain` (one seed) for 0.1, 1, 10, 20% (16-18 Dec) and
40, 80% (20-21 Dec, run folders `2026-12-20_132324_level-40_source-retrain` and
`2026-12-20_132324_level-80_source-retrain`, on 1 A100 each: same recipe, batch and data order,
4 accumulated micro-batches of 128 instead of 4 processes). The 2026-12-15 40%/80% retrain
folders stop after "computing models/trained-..." with no output; `--status` lists them as
failed; they are stale. Summary:
`results/renaming/diversity_sweep_tinylm/2026-12-19_014959_summary/fig_percentages_small_scale.csv`
(0.1-20%) and `2026-12-21_003243_summary` (40, 80% retrain). Last checkpoint (24M), 1,024 test
programs:

| level | logs ID | logs RV retention | stored ID | stored RV retention | retrain ID | retrain RV retention |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.9951 | 0.0000 | 0.9961 | 0.0000 | 0.9961 | 0.0000 |
| 1 | 0.9961 | 0.0196 | 0.9961 | 0.0294 | 0.9961 | 0.0539 |
| 10 | 0.9971 | 0.8022 | 0.9961 | 0.7520 | 0.9971 | 0.7620 |
| 20 | 0.9971 | 0.8501 | 0.9971 | 0.9119 | 0.9922 | 0.8848 |
| 40 | 0.9951 | 0.9843 | 0.9951 | 0.9794 | 0.9961 | 0.9010 |
| 80 | 0.9961 | 0.9833 | 0.9961 | 0.9843 | 0.9941 | 0.9637 |

Early peak of RV retention (logs / stored / retrain): 0.1%: 0.6575 at 2M / 0.6438 at 2M /
0.3593 at 1M; 1%: 0.8627 at 3M / 0.8761 at 3M / 0.6328 at 3M.

Answer: **confirmed** on logs and stored, by the rule in "How the results answer the
question": at 24M RV retention is below 10% at 0.1% and 1% (at most 0.0294), above 70% at 10%
and 20% (at least 0.7520), within 5 points of ID at 40% and 80% (gaps 1.1-1.6 points), and ID
accuracy is at least 0.9951 everywhere. The retrain meets the rule at 0.1, 1, 10, 20 and 80% (80%:
gap 3.0 points) and **misses it at 40%**: retention 0.9010 against ID 0.9961, a gap of 9.5
points. The miss is not one bad checkpoint: over checkpoints 13-24 the 40% retention stays between
0.8641 and 0.9358, always more than 5 points under ID (0.9805-0.9961). Retention still rises with
diversity in the retrain (0.0000, 0.0539, 0.7620, 0.8848, 0.9010, 0.9637), so the direction of the
claim holds; the "tracks ID at 40%" part is not reproduced by this one seed. The draw of unseen
names alone moves retention by up to 0.08 (stored vs logs below), so this one seed and one draw
cannot say whether the 40% gap is a property of the model. The rise-then-collapse
at 0.1% and 1% is there in logs and stored; in the 0.1% retrain the early rise is much weaker
(peak retention 0.3593 at 1M, when ID accuracy is still low).

Reproduction:
- `stored` vs `logs` (R0 per checkpoint): **fails** for RV. ID accuracy agrees within 0.004 at
  every checkpoint, but RV retention differs by up to 0.0643 / 0.0565 / 0.0669 / 0.0805 /
  0.0636 / 0.0301 (0.1 ... 80%), e.g. 0.7520 vs 0.8022 at 10% and 0.9119 vs 0.8501 at 20% at
  24M. Cause (checked 19 Dec, CPU): the renamed sets are different draws of unseen names. Their
  RV files (`semantic_preserving_edits_files_new/.../test.txt`) were written by one renamer whose
  state ran on across the 24 checkpoints from a starting point that is not recorded: even their own
  `test_prep.py` from a fresh `seed 564` gives 0 identical programs, and TinyLM's renamer gives
  0 of 1,020 identical. Both draws use only unseen names (0 names that the training coverage
  produces) of lengths 2-5. TinyLM scoring their checkpoint on their RV file (level 10, checkpoint
  24) gives 820 / 1,021 = 0.8031 against their logged 819 / 1,021 = 0.8022, so the scoring agrees;
  on TinyLM's own draw the same model gives 0.7520. RV retention therefore depends on which unseen
  names are drawn by up to about 0.05-0.08, more than the binomial error of about 0.013. The
  verdict does not change.
- `retrain` vs the figure read-offs (R2, ±0.03): RV at 0.1% (0.0000 vs 0) and every ID value
  (0.9922-0.9971 vs 0.995) pass; RV at 80% (0.9637 vs 0.98) passes; RV at 1% (0.0539 vs 0.02),
  10% (0.7620 vs 0.80), 20% (0.8848 vs 0.85) and 40% (0.9010 vs 0.98) are outside ±0.03.
- Paper (`papers/tinylm/numbers_tinypy.csv`, audited against `logs`): at 24M the six RV
  read-offs are MATCHING EXACTLY (0, 0.02, 0.8, 0.85, 0.98, 0.98) and the ID read-offs 0.995
  MATCHING EXACTLY (0.1%, 40%) or WITHIN TOLERANCE R2 (1, 10, 20, 80%: 0.9961-0.9971). The two
  peak read-offs are **MISMATCH** against `rv_retention`: 0.27 vs 0.3493 (0.1%, 3M) and 0.69 vs
  0.8627 (1%, 3M).
- The peak mismatch is a denominator question: the log values give ID x retention = RV / 1,024
  (`rv_shared`) of 0.7744 x 0.3493 = 0.2705 and 0.8037 x 0.8627 = 0.6934 at 3M, which are the
  read-offs 0.27 and 0.69. So the figure appears to plot RV out of all 1,024 programs (as the
  paper text says), not the retention this README assumed under "Measurements"; at 24M the two
  differ by less than 0.008. Only these two points were checked this way.

Limits: one seed everywhere (Ibrahim's models and our retrains); read-offs come from a figure; RV retention also varies with the draw of unseen names
(stored vs logs above), and only one draw is used per checkpoint.

## Notes

- 80% label vs 70% measured: the top run used rarity 0.8, but the generator's own count says it
  covered 70% of the 5-letter names; the students' plot labels the panel 70%, the paper 80%.
  `renaming/name_diversity` measures it: D_5 = 75.6% (80.0% at L <= 4), not 70%. The renamer reserve starts at 85%, so q = 0.8 is still
  safe; q > 0.85 would silently reuse training names.
- Denominator: the paper text says both curves are out of the original 1,024; the plotted RV
  value is a retention whose denominator varies per checkpoint. Both are reported here; the
  difference is under 0.008 absolute at ID accuracy of about 99%, but large early in training.
- TEST_COUNT is 2,048 in `data_preparation_CB_parallel.py` while the paper says 1,024 test
  examples: the evaluator uses only the first 1,024.
- Which checkpoint folder produced the figure (`simple_alpha_train` with levels 0.1..80, or
  `simple_alpha_fixed_train` with 0.01..70) must be confirmed on the original machine from the log dates;
  set `RUN` accordingly. Only one seed was trained (base_seed 1).
- The ICLR Fig. 2 sweep uses Aziz's different pipeline and models (`renaming/diversity_sweep_iclr`).
