# Short names: why the tracing model fails at the name ending

Status: reproduced (18 Dec 2026) by training the printed models again with the original trainer and data. Training
with the TinyLM trainer was done only on a sixth of the data (4M programs), which is not a replication. Papers: the ICLR
paper, App. "Why the tracing model fails at the name ending" (app:shortnames),
Table 10 (tab:shortnames) and the counts in its text (3 / 87 / 2,276 / 59,047 names at 0.5%);
inventory id ICLR-12. Compute: 4 arms x 2 seeds code-only training at the printed
length (one pass over 24M programs, 1.77B tokens, ~6,750 steps of 512 x 512 tokens: 47-80 min on
2-4 A100, ~3 h on one shared A100), plus generating each arm's 24M programs on the CPU (the
bottleneck: 4M took ~3-9.5 h in the 16-17 Dec attempts) and teacher-forced scoring (minutes).

## Question

The tracing model fails at the end of an unfamiliar name, real-code models at its first token.
Is the name-ending error caused by the tracing task, or by the very few distinct 2- and
3-letter names that low-diversity data contain?

## Hypothesis

Models trained on the programs alone (no traces) still make the ending error, mostly at 2- and
3-letter names; giving them many distinct short names removes it; keeping only the 0.5% data's
3 / 87 short names in otherwise 70%-diverse data brings it back at those lengths only.

## How the experiment works

- Programs: Aziz's skeleton generator (`tinylm.data.tinypy.legacy.generate_skeleton`, train seed
  454647), code only, blank-line separated, tokenizer v2 (52 tokens).
- Arms (only 2- and 3-letter names change; one-letter and 4-5-letter names keep the arm's
  diversity):
  - `p0.5`: the 0.5% programs (3 two-letter, 87 three-letter names).
  - `p0.5_short166`, `p0.5_short607`: the 0.5% programs, each 2-3-letter name redrawn per
    program, uniformly from 166 / 1,750 or 607 / 15,766 names (the data's own short names first,
    then random strings).
  - `p70_short05` (the earlier K70): the 70% programs, each 2-3-letter name redrawn per program
    from the 0.5% data's short names, weighted by usage (share of programs containing the name).
  - Held out: 20 two-letter and 200 three-letter strings that no arm sees as names.
- Models: TinyTracer 21M architecture, one pass, the same number of programs per arm, seeds 1, 2.
- Test: 2,048 in-distribution test programs (seed 909091; the printed scorer used 2,048); each scored after two unrelated test
  programs (scoring at the start of the context inflates ending errors). Renaming: every name of
  2+ letters -> a fresh name of the same length, consistently within the program (held-out
  strings for 2-3 letters, never-seen strings for 4-5).
- Measurement (`ending_rate.py`): teacher forced, at every later use of a name: loc 0 correct,
  1 first token wrong, 2 a later token wrong, 3 all name tokens right but the next token wrong
  (= ending). Ending rate (the printed one, shortcov_analyze.py) = among occurrences with loc 0 on
  the original, the share with loc 3 after renaming, by name length; mean over seeds. Before 17
  Dec summarize() divided by renaming-induced errors instead, which is a different quantity
  (e.g. .76 vs the printed .54 on the stored 0.5% s1).
- Context: filler + "\n\n" + filler + "\n\n" + program + "\n\n" (the training separator); before
  17 Dec single "\n" separators changed most outcomes (see Validation).
- Counts: distinct names by length in Aziz's 24M-program 0.5% training set (`arm=counts`).
- Implementations: `native` only (this folder). The producing scripts (`tinycode_eval.py`,
  `tinycode_cross.py`, `tracing_locate.py`, `tinycode_shortcov.py`, `train_tinycode.py`) live in the
  stored code folder of the original runs (profile key `ablation45_dir`, subfolder `code/`); data and
  models in the stored TinyCode folder. A `legacy` re-scoring (R0) through them is not wired into this
  folder yet.

## How the results answer the question

- Confirmed if `p0.5` has ending rates above .25 at 2 and 3 letters and below .10 at 4 and 5;
  both `short` arms below .06 at every length; `p70_short05` above .2 at 2-3 letters and below
  .1 at 4-5.
- Refuted if `p0.5` shows no ending errors without traces (then the task causes it), or the
  short arms keep them.
- Reproduction: the native path is a reimplementation from the written definitions, so R1:
  within 2 SE over seeds or ±0.02 of 0.5%: .52 / .33 / .07 / .05; 166/1,750: .01 / .02 / .03 / .01
  (single run: R2, ±0.03); 607/15,766: .03 / .05 / .06 / .05; 70% + 0.5% short: .28 / .30 / .06 /
  .06. Names: 3 / 87 (R0, the arms' construction) and 3 / 87 / 2,276 / 59,047 from `counts` (R0
  given the same generator and seed). Known spread: a third seed of 166/1,750 gave .181 at 2
  letters (seeds 1-2: .014, .051), so single cells can move by .1-.2; a miss beyond the rule on
  one cell is not a refutation.

## How to run it

    python experiment.py --all --on cluster         # 4 GPUs per training cell
    python experiment.py --arm counts --seed 1      # CPU (c2)
    python experiment.py --summarize                # table10_short_names.csv, ending_rate_per_seed.csv

Smoke test (CPU, < 20 s per cell): `python experiment.py --smoke --arm p70_short05 --seed 1`
(64 programs, 2 training steps, 8 test programs).

## Validation (17 Dec 2026, CPU fp32)

`ending_rates` was fed the exact items the printed scorer built (2,048 programs, 8,326
occurrences, same held-out names and context) for the stored printed models (final-model.pth:
scL s1/s2 = 0.5%, D166x1750 s1, scH s1/s2 = 607/15,766, K70 s1 = 70% + 3/87). Per occurrence it
agrees with a CPU re-run of the printed scorer except 17-29 occurrences per model (tokenizer v2
vs v1 and fp32 noise). With the printed rate definition it gives, L2 / L3 / L4 / L5 (one run per
line): 0.5% s1 .534/.329/.074/.059 (printed run .536/.319/.056/.023); D166 .013/.024/.042/.005
(.014/.023/.029/.013); K70 .288/.305/.022/.050 (.276/.299/.058/.060). The remaining .03-.06 per
cell is bf16 (stored, GPU) vs fp32 (CPU): many ending outcomes are decided by top-2 margins below
.05, so single L4-L5 cells are stable to about +-.03. Files:
.../work/short_names_scorer/ (README.md lists commands and outputs).

## Results

Models trained again with the original trainer and data, at the printed length, and scored with the printed scorer
(17-18 Dec 2026). Ending rate by name length:

| arm | runs | 2 letters | 3 letters | 4 letters | 5 letters |
|---|---|---|---|---|---|
| 0.5% (3 / 87 short names): printed | 2 | .52 | .33 | .07 | .05 |
| trained again | 2 | .54 | .33 | .06 | .04 |
| 0.5% with 166 / 1,750 short names: printed | 1 | .01 | .02 | .03 | .01 |
| original runs, all three | 3 | .08 | .04 | .08 | .02 |
| trained again | 5 | .07 | .06 | .10 | .05 |
| 0.5% with 607 / 15,766 short names: printed | 2 | .03 | .05 | .06 | .05 |
| trained again | 2 | .02 | .04 | .05 | .05 |
| 70% with the 0.5% short names: printed | 1 | .28 | .30 | .06 | .06 |
| original runs, all three | 3 | .42 | .30 | .03 | .04 |
| trained again | 3 | .35 | .31 | .04 | .04 |

**Answer: confirmed for the pattern.** Without any trace in the data, models that saw only 3 and 87 short names still fail
at the ending of 2- and 3-letter names (.23 to .65 in single runs). With 166 or 607 two-letter names the rate is at most .18 and
mostly below .10. Keeping only the few short names in otherwise diverse data brings the error back at 2 and 3 letters and not at 4 and 5.

**What differs from the printed table.** Two rows are printed from a single run. For 166 / 1,750 that run is the lowest of
the eight at every length, so its printed values (.01 to .03) are too optimistic; the rule "below .06 at every length" does not
hold for the mean of the runs. Single runs vary by up to .2 at 2 letters.

**TinyLM trainer, 4M programs** (a sixth of the data, 2 runs per arm, summary of 19 Dec): .80 / .64 / .16 / .04 for 0.5%,
.60 / .12 / .10 / .03 for 166 / 1,750, .10 / .04 / .03 / .03 for 607 / 15,766 and .53 / .47 / .01 / .01 for 70% with few
short names. The order of the arms is the same; the rates are higher because the training is shorter. The cells at 24M programs have not been run with this trainer,
because generating the data takes about a day or more of CPU per arm.

## Notes

- N_TRAIN = 24M programs, as the printed runs (23,988,016 programs, 1.77B tokens; one pass, global
  batch 512 x 512 tokens, 21.3M parameters; the original train_tinycode.py). The 8 retrains at 4M
  (16-17 Dec) are a short-training side result, not a replication; their
  occurrences.csv.gz were scored with the old context and must be re-scored before use.
- Held-out test strings: 68 two-letter and 1,758 three-letter, as shortcov_*/hold.json (arm_data
  version 2); 676 - 68 = 608 two-letter strings leave room for the 607-name arm.
- The printed rows had seed labels removed at the author's request; two runs per row, except
  166/1,750 (one run).
- The original runs measured with "held-out short test names (HOLD_k)"; "the usual renaming agrees within
  .03". The dose arms D10-D300 and the W70 arm are not in the paper.
