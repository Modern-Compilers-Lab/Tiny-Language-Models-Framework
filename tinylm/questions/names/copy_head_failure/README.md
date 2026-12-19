# Why the copy heads fail on renamed names (Zakaria's A3, A4, ID-to-ID, QK and follow-ups)

Status: done (18 Dec 2026): all 40 cells, on three baseline models and two models trained on renamed code (halfvar). Papers: none yet (Zakaria's further experiments, beyond the
paper). Compute: 8
analyses x 5 models (follow-ups on the 4 GPT-BigCode models only), about 10-40 A100 minutes each,
about 15 A100-hours on the cluster.

## Question

When a 19M model fails to write a renamed variable, is it because the copy heads do not find the
earlier occurrence (query/key side) or because what they copy is not written out (value/output
side)? Which earlier components tell a copy head where to look? Is a familiar but wrong name as
damaging as an unseen one?

## Hypothesis

The failure is on the query/key side: with unseen names the copy heads attend to the wrong
position (QK), the OV path still writes the attended token (A3), and the information that steers
the query comes from a few upstream heads (A4). Familiar names swapped in (ID-to-ID) retain much
more than unseen names, so unfamiliarity is the main cause.

## How the experiment works

- Models: baseline lr 3e-4 StarCoder seeds 2 and 3, its halfvar twins, and the Llama variant
  (names/models_19m).
- Inputs: their corpus and lexicon of the baseline (with `token_counts.npy`), `paper.json` budgets.
- Analyses (their `run.py experiment mechanistic --experiments <module>`, groups FURTHER and
  FOLLOWUP of their run.py; hpc/4_experiments.sbatch tasks "further" and "qk"):
  - `idswap` (id-to-id): each function as written, with every local renamed to a frequent
    training name of the same length (3,000-name pool), and in the OOD view; `retention_gap` = OOD
    minus ID-to-ID retention with a function-bootstrap interval; matched-token and matched-length
    variants.
  - `qkov` (A3): splits each copy head's failure into where it looks (QK) and what it writes (OV).
  - `upstream` (A4): path patching from earlier components into the copy heads' keys and queries.
  - `qkfail` (QK1, QK2, QK3, QK5): why a copy head looks in the wrong place.
  - follow-ups, GPT-BigCode only: `predcopy` (predicted or copied), `rolematch` (renaming to
    names of the same binding role; roles from their `roles.py` on the first 200,000 training
    documents), `stabletok` (stable tokens), `features`.

## How the results answer the question

- Confirmed if: QK accounts for most of the failure in `qkov` (attention moves off the correct
  position for most failed items while OV still promotes the attended token); `idswap`
  retention_gap is positive with an interval above zero.
- Refuted if the OV term dominates, or ID-to-ID retention is as low as OOD retention.
- Match: Zakaria's own runs are the reference; `all_numbers.csv` holds every scalar of every
  result JSON (`metric` = their JSON path) by model; they confirm (R1 rule for the seed means).

## How to run it

On the cluster (A100), after names/models_19m:

    python experiment.py --all --on cluster
    python experiment.py --summarize        # all_numbers.csv, headline.csv

Smoke test (CPU, tiny fixture model, toy budgets, about 15-20 s per cell):
`python experiment.py --smoke --model starcoder-codeparrot-lr3e-4 --experiment qkov`.

## Results

Runs of 17 December 2026: baseline StarCoder seeds 2 and 3, and Llama seed 2. The follow-ups ran on the two
StarCoder models only.

**1. Do the copy heads look in the wrong place?** In most failures, no. A head "finds" the name when one of the top
heads gives its highest attention to an earlier occurrence, and "writes" it when copying from there would rank the
right token near the top.

| | StarCoder s2 | StarCoder s3 | Llama s2 |
|---|---|---|---|
| found by the top 3 heads, failures / retained | .583 / .933 | .541 / .909 | .633 / .923 |
| found by the top 12 heads, failures / retained | .756 / .977 | .673 / .968 | .817 / .991 |
| written by the top 3 heads, failures / retained | .717 / .878 | .794 / .954 | .782 / .951 |
| attention on the name, best of top 3, failures / retained | .275 / .537 | .243 / .457 | .295 / .495 |
| repaired by forcing the top 3, when found and writable | .924 | .911 | .777 |
| repaired by forcing the top 3, when not writable | .240 | .079 | .070 |

The usual failure is attention that is **too weak**, not attention on the wrong place: the name already ranks first in
54 to 63% of failures, but receives about half the attention it gets in the cases that stay correct. Raising that
attention repairs most failures whose token the heads can write.

**2. Is the damage caused by names being unfamiliar?** Only a small part. Retention of the first token:

| new name | StarCoder s2 | StarCoder s3 | Llama s2 |
|---|---|---|---|
| unseen | .530 | .543 | .582 |
| frequent in training, but for another variable | .562 | .583 | .613 |
| difference (95% interval) | .032 (.019 to .044) | .041 (.029 to .053) | .031 (.020 to .043) |

A frequent name used by the same kind of variable (same binding role) keeps .661 and .678, against .561 and .581 for
any frequent name on the same items. Fit to the context therefore matters more than familiarity.

**3. Are names copied or guessed?** Copied. Hiding the earlier occurrences lowers accuracy on the original names from
.568 to .069 (.573 to .071 for seed 3); hiding the same number of other tokens leaves .528 and .533.

**4. Which earlier components steer the copy heads?** Not resolved. Restoring everything upstream, on both the key
and the query side, repairs 16 to 21% of failures, against 73 to 83% when attention is forced. No single component
explains the failure.

**Answer: the hypothesis is partly refuted.**
- The failure is on the attention side more than on the writing side, as expected, but as weak attention and not as
  attention to the wrong position.
- Familiar names do not retain "much more" than unseen ones: the difference is real but only 3 to 4 points.
- The information that steers the query was not found in a few upstream heads.

Limits: at most two seeds of one architecture and one of the other. `retention_gap` in the result files is unseen minus frequent, so a positive effect of
familiarity appears there as a negative number.

**Models trained on 50% renamed code (runs of 18 December 2026).** Halfvar StarCoder seeds 2 and 3, one run per
analysis (summary `2026-12-18_111738_summary`). These rows come from the same summary as the plain rows.

| | plain s2 | plain s3 | halfvar s2 | halfvar s3 |
|---|---|---|---|---|
| first-token accuracy, original names | .568 | .573 | .565 | .564 |
| retention, unseen name | .530 | .543 | .675 | .667 |
| retention, frequent name for another variable | .562 | .583 | .608 | .610 |
| difference unseen - frequent (95% interval) | -.032 (-.044 to -.019) | -.041 (-.053 to -.029) | .067 (.054 to .079) | .057 (.045 to .070) |
| retention, frequent name of the same binding role | .661 | .678 | .708 | .689 |
| repaired by forcing the top 3, when found and writable | .924 | .911 | .879 | .885 |
| repaired by forcing the top 3, when not writable | .240 | .079 | .139 | .125 |
| accuracy with earlier occurrences hidden / control | .069 / .528 | .071 / .533 | .065 / .520 | .064 / .523 |

Halfvar training raises retention on unseen names from .53-.54 to .67-.68 without changing accuracy on the original
names. Unseen names now retain *more* than frequent names used for another variable, so the sign of the familiarity
effect reverses. Halfvar models still copy: hiding the earlier occurrences drops accuracy to .06. The forcing repair
rates stay in the same range. Limits: two seeds of one architecture; the Llama halfvar model was not run for this question.

## Notes

- 2026-12-11: native port pending; their code runs unchanged. Cells of a follow-up on the Llama
  model print a skip (their run.py refuses them).
