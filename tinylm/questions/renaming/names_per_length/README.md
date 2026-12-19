# How many names must a tracing model see to handle unseen names?

Status: done (19 Dec 2026): all 78 cells, from the stored outputs and by scoring the stored checkpoints again. The models were not trained again.

## Question

A tracing model trained on few variable names fails on new names. Which property of the training
names matters: how many there are, how often each occurs, how they are arranged, or their length?

## Hypothesis

The number of distinct names matters. Occurrences per name and arrangement do not.

## How the experiment works

- Data: TinyPy programs with their execution trace. Every name of length L is redrawn per program
  from a fixed set of N names.
- `ns10` ... `ns10k`: N = 10 to 10,000 names per length. Three runs (seeds) per cell.
- `*_half`: half of the training steps, so each name occurs half as often.
- `nsblk100`: 100 names per length, constant within blocks of programs instead of redrawn.
- `mixA`, `mixB`: N differs between lengths. `short3`, `short10`: few short names.
- Scoring: 2,048 test programs whose variables are renamed to unseen names. Read: the share of name
  endings predicted correctly, for names of 2 to 5 letters.
- The 10-name and 100-name models are also read on programs that use known names in new roles.

## How the results answer the question

Accuracy that rises with N, and changes by less than 0.05 in the two controls, means that the
number of names is what matters. Near-perfect accuracy on known names means that the failure is
about unseen names only.

## How to run it

    python questions/renaming/names_per_length/experiment.py --all --source stored    # minutes, CPU
    python questions/renaming/names_per_length/experiment.py --all --source rescore   # CPU or GPU
    python questions/renaming/names_per_length/experiment.py --summarize

`stored` rebuilds the tables from the original raw outputs. `rescore` restores each checkpoint and
runs the original scoring script again. Both need the profile paths `tinypy_work` and `tinypy_repro`.

## Results

Share of name endings predicted correctly on programs renamed to unseen names, mean of 3 runs (lowest to highest):

| names per length | 10 | 30 | 100 | 300 | 1,000 | 10,000 |
|---|---|---|---|---|---|---|
| stored outputs | .719 (.636 to .784) | .883 | .948 (.922 to .975) | .987 | .9998 | .9998 |
| checkpoints scored again | .719 (.636 to .785) | .883 | .948 (.922 to .975) | .987 | .9998 | .9998 |

Controls, change in this share for runs 1 / 2 / 3 (stored outputs):

| control | change |
|---|---|
| half of the training steps, 10 names | +.097 / -.024 / +.077 |
| half of the training steps, 100 names | -.003 / +.028 / -.034 |
| names constant within blocks of programs, 100 names | +.016 / +.027 / -.030 |

Whole programs traced correctly: the 10-name models get .995 with their own names in new roles and .002 with unseen
names; the 100-name models get .996 and .263.

**Answer: confirmed at 100 names.** Accuracy rises with the number of names, and the two controls change it by less than
.05. At 10 names, half of the steps changes it by up to .10 and in both directions, which is about the spread
between runs (.15), so this control does not settle anything there. The models fail on unseen names, not on known names in
new roles.

**Reproduction.** Scoring the checkpoints again gives the stored values within .001 in every group of three runs.
All values are in the summary run: `endings_per_cell.csv`, `endings_by_length.csv`, `controls.csv`, `known_names.csv`.

## Notes

Training is not part of this folder; the models were trained with `tinypy_repro/train.py`.
