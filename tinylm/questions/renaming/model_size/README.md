# Does a larger model need fewer names?

Status: reproduced from the stored runs; re-scoring of the stored checkpoints in progress.

## Question

With few training names, does a larger tracing model cope better with unseen names?

## Hypothesis

Size helps, but less than more names do.

## How the experiment works

- TinyPy tracing models of 5.6M, 21M and 84M parameters, 8,192 steps each, on shuffled data whose
  names cover 0.1% or 10% of the name space. Three runs per cell.
- Read: share of name endings predicted correctly on programs renamed to unseen names of the same
  length.

## How the results answer the question

Compare the gain from 5.6M to 84M parameters at 0.1% with the gain from 0.1% to 10% coverage at
fixed size.

## How to run it

    python questions/renaming/model_size/experiment.py --all --source stored    # minutes, CPU
    python questions/renaming/model_size/experiment.py --all --source rescore   # CPU or GPU
    python questions/renaming/model_size/experiment.py --summarize

## Results

Runs 1 / 2 / 3 (stored runs, 17 Dec 2026):

| coverage | 5.6M | 21M | 84M |
|---|---|---|---|
| 0.1% | .804 / .800 / .832 | .846 / .797 / .912 | .915 / .876 / .926 |
| 10% | .990 / .996 / .992 | .999 / .999 / .999 | .999 / .999 / .999 |

## Notes

At 21M the three runs differ by .115, more than the step from one size to the next (about .05).
