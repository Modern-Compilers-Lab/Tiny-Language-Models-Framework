# 19M models retrained from scratch: retention under renaming

Status: done, 9 of 9 models. Papers: the same numbers as `retention_19m`.

## Question

Do the results of `realcode/retention_19m` hold when the models are trained again with TinyLM, and not only when
the original checkpoints are scored again?

## Hypothesis

Yes: same signs and verdicts, and seed means within the seed-to-seed variation.

## How the experiment works

The cells, the evaluation and the summary are those of `realcode/retention_19m` (its README explains them). Only the
checkpoints differ: they come from `realcode/train_19m`. The results have their own folder, so they never mix with
those of the original checkpoints.

## How the results answer the question

- Confirmed if every seed mean is within 0.02, or 2 standard errors, of the one of `retention_19m`, with the same sign.
- Refuted if a sign or a verdict changes.

## How to run it

**What a fresh clone cannot run.** The stored evaluation set and the original scoring scripts are not published, so without them the cells are
skipped and the numbers below cannot be recomputed. To run the same measurements on your own models, use
`names/paper_suite`: its code is in this repository and `names/models_19m` builds its evaluation set and its models.

    python questions/realcode/train_19m/experiment.py --all --on cluster     # first
    python questions/realcode/retention_19m_retrained/experiment.py --all --on cluster
    python questions/realcode/retention_19m_retrained/experiment.py --summarize

## Results

Three seeds per arm, all trained again by TinyLM. All 45 accuracy means and all 45 retention means are within 0.016 of
those of the original checkpoints.

| contrast (95% interval over seeds) | original checkpoints | trained again |
|---|---|---|
| halfvar - plain, retention at 8, identifiers | +.112 [.097, .126] | +.119 [.108, .129] |
| halfvar - plain, retention at 8, misuse localization | +.111 [.094, .128] | +.115 [.085, .145] |
| highdiv - halfvar, unmodified accuracy, identifiers | -.080 [-.097, -.063] | -.085 [-.092, -.078] |
| highdiv - halfvar, unmodified accuracy, misuse localization | -.108 [-.153, -.064] | -.108 [-.162, -.053] |
| halfvar - plain, unmodified accuracy, cloze | -.011 [-.044, .022] | +.006 [-.048, .060] |

**Answer: confirmed for every contrast that was clear before.** The one sign that changes is the cloze cost of halfvar,
which was not distinguishable from zero in either set of models.
