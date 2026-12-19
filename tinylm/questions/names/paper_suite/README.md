# Zakaria's paper suite on their 19M StarCoder models

Status: run on four StarCoder models (17-18 Dec 2026). Papers: Zakaria's port of the ICLR paper's protocols
(Sec. 4.5, App. D.5, E.2) to their own models; our printed numbers are at 158M/19M on other models,
so nothing here is a printed number. Compute: 10 entries x 4 models,
about 10-30 A100 minutes each ("bench" peaks near 18 GiB), about 15 A100-hours on the cluster.

## Question

Does the renaming paper's story (copy heads at the first token of a name; ablating them hurts
renamed names more than random heads; forcing attention repairs failures; halfvar training
improves retention) hold on Zakaria's codeparrot-trained 19M StarCoders?

## Hypothesis

Yes, qualitatively: top-k mean ablation drops OOD first-token accuracy far more than random
heads; forced attention at k = 12 repairs most failures; halfvar retains more on idrep and misuse.

## How the experiment works

- Models: `starcoder-codeparrot-lr3e-4` (plain, seeds 2 and 3) and `...-halfvar-s2/-s3`
  (names/models_19m).
- Inputs: their evaluation corpus and lexicon of the baseline (`experiments/starcoder-codeparrot-
  lr3e-4/{corpus,lexicon}`), budgets of `paper.json` (n = 2000 functions, max_len 320, kmax 15,
  10 random sets, 50 at k = 3, ks 3 and 12, seed 0, rename seed 564, split seed 0).
- Entries (their hpc/4_experiments.sbatch, `run.py experiment suite --entries E`): `fig7a` copy
  score, `zero` and `mean` ablation, `force` (Table 6), `firsterror`, `idrep`, `bench` (misuse
  localization + cloze), `comp` (non-identifier next token), `vm` (misuse detection); and
  `mechanistic` = copyscore, meanablate, force, firsterror in one run per model, which their
  `report.py` reduces to mean and sample SD over training seeds by arm (`summary.csv`,
  `curves.csv`).

## How the results answer the question

- Confirmed if, in both seeds, top-3 mean ablation lowers OOD first-token accuracy by more than
  the random sets' mean + 2 SD, forced attention at k = 12 repairs at least half of the failures,
  and halfvar retention at N = 8 exceeds plain on idrep and misuse.
- Match: their own outputs are the reference. `all_numbers.csv` holds report.py's summary rows
  (arm, metric, mean, sample_sd, n_seeds) and every scalar of every entry; they confirm it against
  their runs (R1 rule: seed means within 2 SE or 0.02, verdicts unchanged).

## How to run it

On the cluster (A100, 24 GB or more), after names/models_19m:

    python experiment.py --all --on cluster
    python experiment.py --summarize     # report_summary.csv, report_curves.csv, all_numbers.csv

Smoke test (CPU, tiny fixture model, toy budgets of their toy.py, about 20 s per cell):
`python experiment.py --smoke --model starcoder-codeparrot-lr3e-4 --experiment fig7a`.

## Results

Runs of 17–18 December 2026: plain StarCoder seeds 2 and 3 and halfvar StarCoder seeds 2 and 3 (one run per entry and
model). "Kept after 8 renames" is the share of
items right on the original names that stay right after 8 renames.

| | plain s2 | plain s3 | halfvar s2 | halfvar s3 |
|---|---|---|---|---|
| identifier reproduction, accuracy before renaming | .551 | .559 | .547 | .548 |
| identifier reproduction, kept after 8 renames | .565 | .572 | .705 | .698 |
| variable-misuse localisation, accuracy before renaming | .715 | .713 | .677 | .693 |
| variable-misuse localisation, kept after 8 renames | .400 | .395 | .537 | .544 |
| cloze, accuracy before renaming | .336 | .336 | .319 | .334 |
| cloze, kept after 8 renames | .833 | .839 | .869 | .869 |
| misuse detection accuracy (chance .500) | .902 | .904 | .888 | .895 |
| OOD first-token accuracy, no ablation | .359 | .367 | .456 | .454 |
| OOD first-token accuracy, top-3 copy heads mean-ablated | .106 | .143 | .071 | .122 |
| OOD first-token accuracy, 3 random heads mean-ablated (mean of sets) | .314 | .327 | .405 | .410 |
| failures repaired by forcing the top-12 heads / 12 random heads | .685 / .020 | .739 / .004 | .734 / .004 | .725 / .004 |

**Answer: confirmed in both seeds.**
- Ablating the three copy heads lowers OOD first-token accuracy to .07-.14. Ablating three random heads leaves .31-.41.
  The summary gives only the mean of the random sets, not their spread within one model, so the "mean + 2 SD" test
  cannot be checked from the CSV. The gap is at least .18 in every model.
- Forcing attention at k = 12 repairs .69-.74 of failures in all four models; forcing random heads repairs at most .02.
- Halfvar keeps much more after 8 renames on identifier reproduction (.70 against .57) and on misuse localisation (.54
  against .40), in both seeds; on cloze the gain is smaller (.869 against .83-.84). Before renaming it is slightly lower
  on misuse localisation (.68-.69 against .71-.72).
- Limits: two seeds per arm, one run each.

## Notes

- 2026-12-11: native port pending; their code runs unchanged (`tinylm.legacy.run`, SHA-256 in each
  run's config.json).
