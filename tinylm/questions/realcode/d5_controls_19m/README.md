# 19.1M StarCoder: the App. D.5 controls (non-identifier next token, misuse detection)

Status: done, original checkpoints. Papers: the ICLR paper, App. D.5 first paragraph
(13-appendix.tex:388, the 18.9M pilot); inventory id ICLR-16a. Compute: legacy only,
18 cells (3 arms x 3 seeds x 2 measures), about 10 A100 minutes each, so about 3 A100-hours on
the cluster.

## Question

Does renaming every variable in training (instead of half) cost the model accuracy on the code
around the names, and on deciding whether a function contains a misused variable? The paper's
pilot says yes: next-token accuracy 0.557 (no renaming) → 0.554 (half) → 0.518 (all), misuse
accuracy 0.822 → 0.791 → 0.708. That pilot's model and outputs are lost (inventory C, item 8);
this question measures the same two quantities on our stored 19.1M models.

## Hypothesis

Same ordering as the pilot: plain >= halfvar > highdiv on both measures, with the drop from
halfvar to highdiv larger than the drop from plain to halfvar. The model trained with every name
random cannot use the cue a name gives about its variable's role.

## How the experiment works

- Models: the stored 19.1M runs `{plain,halfvar,highdiv}-s{1337,1338,1339}/snap100` (see
  `retention_19m`).
- Data: the same 1,998 evaluation functions (`real6_corpus.json`).
- Measurement: the D.5 entry points of the scoring library (Zakaria's
  `tinylm/originals/other_models/experiments/robustness_to_variable_renaming/pilot.py`, actions
  `nonidentifier` = `exp_d5_nonidentifier.py` and `misuse-detection` = `exp_d5_misuse_detection.py`),
  called unchanged through `run.py experiment ... --allow-seen-names` (the paper's renaming; no
  lexicon check):
  - `nonidentifier`: teacher-forced next-token accuracy at every token that is not a local
    variable name, on the original functions and after renaming (`accuracy_nonident_original`,
    `accuracy_nonident_renamed`, `retention_nonident_renamed`, and per token kind);
  - `misuse-detection`: two-way decision, original function vs the same function with one use
    of a variable replaced by another local (`vm_detection_accuracy`, at N = 0, 1, 4, 8).
- Settings: n = 2000 functions, 320-token window, batch 16 (their defaults).

## How the results answer the question

- Confirmed if the seed means order as plain >= halfvar > highdiv on `accuracy_nonident_original`
  and `vm_detection_accuracy`, with highdiv below halfvar in all three seeds.
- Refuted if highdiv is not below halfvar in at least two seeds on either measure.
- Reproduction: the pilot numbers are not reproducible (different 18.9M model, outputs lost), so
  the match is a verdict check (R2 sense: same direction; the values themselves are reported, not
  matched). The printed numbers stay unmapped in `papers/iclr2027/numbers_realcode19m.csv`.

## How to run it

**What a fresh clone cannot run.** The stored evaluation set and the stored models are not published, so without them the cells are
skipped and the numbers below cannot be recomputed. To run the same measurements on your own models, use
`names/paper_suite`: its code is in this repository and `names/models_19m` builds its evaluation set and its models.

On the cluster (A100), profile with `starcoder19m_runs`, `starcoder19m_eval_corpus` and `other_models_code`:

    python experiment.py --all --on cluster
    python experiment.py --summarize         # <measure>_seed_means.csv

Smoke test (CPU, stored checkpoint, 8 functions, about 20 s each):
`python experiment.py --smoke --arm plain --seed 1337 --measure nonidentifier`.

## Results

Three seeds per arm; 1,954 misuse items.

| measure | plain | halfvar | highdiv |
|---|---|---|---|
| next-token accuracy outside names, unmodified code | .632 | .629 | .613 |
| misuse detection accuracy, unmodified code | .914 | .909 | .864 |
| next-token retention after renaming | .902 | .919 | .920 |
| misuse detection retention at 8 renames | .790 | .814 | .824 |

**Answer: confirmed.** highdiv is below halfvar in all three seeds on both accuracies. Renaming every variable costs
1.6 points outside names and 4.5 points in misuse detection; renaming half costs 0.3 and 0.5.

The paper's 18.9M pilot (.557 / .554 / .518 and .822 / .791 / .708) has the same order and larger costs. It is another
model whose outputs are lost, so its values cannot be reproduced, only the direction.

## Notes

- 2026-12-11: the scorer is Zakaria's port of our D.5 pilot scorer (`OMR/pilot.py:18,58`), the
  only runnable copy; the pilot's own `SR/pilot/eval_pilot.py` evaluated a different model. The
  helper import of `questions/names/runner.py` is the same wrapper the names/ questions use.
