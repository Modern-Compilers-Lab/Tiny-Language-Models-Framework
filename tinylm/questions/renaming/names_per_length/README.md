# How many names must a tracing model see to handle unseen names?

Status: reproduced from the stored runs; re-scoring of the stored checkpoints in progress.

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

See the newest summary run: `endings_per_cell.csv`, `endings_by_length.csv`, `controls.csv`,
`known_names.csv`.

## Notes

Training is not part of this folder; the models were trained with `tinypy_repro/train.py`.
