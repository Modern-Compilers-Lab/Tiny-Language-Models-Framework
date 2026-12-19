# 19M models retrained from scratch: the copy-head analyses

Status: done (19 Dec 2026), head removals included. Papers: the same numbers as `copy_heads_19m`.

## Question

Do the results of `realcode/copy_heads_19m` hold when the models are trained again with TinyLM, and not only when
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

**What a fresh clone cannot run.** The stored evaluation set and the original scoring scripts are not published, so without them the cells are
skipped and the numbers below cannot be recomputed. To run the same measurements on your own models, use
`names/paper_suite`: its code is in this repository and `names/models_19m` builds its evaluation set and its models.

    python questions/realcode/train_19m/experiment.py --all --on cluster     # first
    python questions/realcode/copy_heads_19m_retrained/experiment.py --all --on cluster
    python questions/realcode/copy_heads_19m_retrained/experiment.py --summarize

## Results

Three seeds per arm, trained again by TinyLM:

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

First-token accuracy with heads removed, all variables renamed, mean of three seeds:

| 12 heads removed | plain, original | plain, trained again | halfvar, original | halfvar, trained again |
|---|---|---|---|---|
| none | .405 | .402 | .478 | .483 |
| the copy heads | .093 | .039 | .066 | .042 |
| random heads of the same layers | .344 | .303 | .393 | .394 |

How much more the advantage of halfvar shrinks when the copy heads are removed than when random heads are removed (negative: the copy heads
carry part of the advantage), mean of three seeds with its 95% interval:

| heads removed | original | trained again |
|---|---|---|
| 3 | -.075 [-.155, .005], negative in 3 of 3 seeds | -.003 [-.329, .323], negative in 1 of 3 |
| 12 | -.075 [-.174, .023], negative in 3 of 3 seeds | -.089 [-.246, .069], negative in 3 of 3 |

**Answer: partly confirmed.**
- **The copy heads are necessary to write a renamed name: confirmed.** In every seed and both arms, removing them leaves .015 to .058, against .273
  to .424 for random heads of the same layers.
- The accuracies without removal agree within .006, and the share of errors that start at the first token within .003. The copy score of halfvar differs by .024, inside
  two standard errors of the two sets of seeds.
- One seed mean is outside the rule above: without its copy heads, plain falls lower than before (.039 against .093).
- **That the copy heads carry the advantage of halfvar stays a suggestion.** With 12 heads the effect repeats in size and sign, with 3 heads
  it does not, and every interval includes zero.
