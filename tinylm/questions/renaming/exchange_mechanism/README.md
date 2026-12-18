# Where does the benefit of diverse names live inside the model?

Status: reproduced from the stored runs; re-scoring of the stored checkpoints in progress.

## Question

Two models start from the same weights. One continues on diverse names (D), the other on
low-diversity data (C). Which internal quantity, moved from D into C, makes C handle unseen names?

## Hypothesis

A few attention heads carry the benefit, through where they look and not through what they copy.

## How the experiment works

- Pair 1: late branch (10% against 0.1% coverage). Pair 2: late branch, 10-name data. Pair 3: branch
  early in training. Three seeds per pair.
- One quantity at a time is taken from D and put into C on the same renamed programs: outputs of the
  top 16 or 32 heads, attention pattern only, value vectors only, weights, residual stream at
  layer 9. Random heads are the control.
- `crossnec.py` exchanges all heads except the top 32 (or except 32 random heads): the necessity test.
- Read: share recovered = (C with the exchange - C) / (D - C). Pair 1 is read on whole traces, pairs
  2 and 3 on single names.

## How the results answer the question

A large share for the top heads and a small one for random heads locates the benefit. A large share
for the pattern and a small one for the values says that the heads changed where they look.

## How to run it

    python questions/renaming/exchange_mechanism/experiment.py --all --source stored    # seconds
    python questions/renaming/exchange_mechanism/experiment.py --all --source rescore   # hours on CPU
    python questions/renaming/exchange_mechanism/experiment.py --summarize

## Results

Share recovered, pair 1, seeds 1 / 2 / 3 (stored runs, 17 Dec 2026):

| exchanged | share |
|---|---|
| head outputs, top 16 | .83 / .58 / .83 |
| head outputs, 16 random | .04 / .03 / .04 |
| attention pattern only, top 16 | .48 / .34 / .60 |
| value vectors only, top 16 | .03 / .03 / .02 |
| weights, top 16 heads | .14 / .07 / .14 |
| weights, all MLPs | .82 / .77 / .83 |
| residual, layer 9, trace names | .69 / .71 / .62 |
| residual, layer 9, program names | -.01 / .00 / -.03 |

## Notes

In pair 3 (early branch) exchanging all heads recovers less (.15) than exchanging the top 32 alone
(.54): the other heads of D hurt C. Shares of different exchanges do not add up.
