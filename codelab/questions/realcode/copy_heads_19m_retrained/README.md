# 19M models retrained from scratch: the copy-head analyses

Status: done for the accuracies and copy scores; the head removals were not run on the retrained models. Papers: the same numbers as `copy_heads_19m`.

## Question

Do the results of `realcode/copy_heads_19m` hold when the models are trained again with CodeLab, and not only when
the original checkpoints are scored again?

## Hypothesis

Yes: same signs and verdicts, and seed means within the seed-to-seed variation.

## How the experiment works

The cells, the evaluation and the summary are those of `realcode/copy_heads_19m` (its README explains them). Only the
checkpoints differ: they come from `realcode/train_19m`. The results have their own folder, so they never mix with
those of the original checkpoints.

## How the results answer the question

- Confirmed if every seed mean is within 0.02, or 2 standard errors, of the one of `copy_heads_19m`, with the same sign.
- Refuted if a sign or a verdict changes.

## How to run it

    python questions/realcode/train_19m/experiment.py --all --on cluster     # first
    python questions/realcode/copy_heads_19m_retrained/experiment.py --all --on cluster
    python questions/realcode/copy_heads_19m_retrained/experiment.py --summarize

## Results

Three seeds per arm, trained again by CodeLab:

| measure | arm | original | trained again |
|---|---|---|---|
| first-token accuracy, all variables renamed | plain | .405 | .402 |
| | halfvar | .478 | .483 |
| first-token accuracy, unmodified code | plain | .591 | .587 |
| | halfvar | .581 | .587 |
| copy score, all variables renamed | plain | .285 | .295 |
| | halfvar | .312 | .337 |
| renaming errors that start at the first token | plain | .974 | .971 |
| | halfvar | .983 | .984 |

**Answer: confirmed for what was run.** Accuracies agree within .006. The copy score of halfvar differs by .024, inside
two standard errors of the two sets of seeds. The difference-in-differences of `copy_heads_19m` needs the random-head
removals, which were not repeated here.
