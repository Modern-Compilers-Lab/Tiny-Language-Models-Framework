# Wrong copy or wrong choice? Errors of models that write code

Status: done (19 Dec 2026): all 60 cells, from the stored outputs and by scoring the stored checkpoints again. The models were not trained again.

## Question

When a model trained on few names meets an unseen variable, does it choose the wrong thing to write,
or does it choose correctly and then copy the name wrongly?

## Hypothesis

Few training names cause copy errors. Choice errors depend much less on the number of names.

## How the experiment works

- Models trained on TinyPy programs without traces, with 10 to 10,000 names per length (`ns*`), one
  cell with three passes over the data (`ns1k_3ep`), the 0.1% and 70% coverage models (`p0.1`,
  `p70`) and the first pair of tracing models (`trace_C`, `trace_D`). Three runs each.
- Read: later uses of a renamed variable that the model predicted correctly before renaming.
- `codepos.py` locates the first error: at the first letter, or after a correct first letter (copy).
- `choicesrc.py` names what is written instead of a wrong first letter: another visible variable, a
  variable of an earlier program, another letter, or something that is not a name.
- Both are read with no context and with two complete programs placed before the test program.

## How the results answer the question

Copy errors that fall with the number of names while first-letter errors stay level mean that few
names damage copying. Extra passes that leave copy errors level mean that more practice on the same
names does not help.

## How to run it

    python questions/renaming/code_only_errors/experiment.py --all --source stored    # minutes, CPU
    python questions/renaming/code_only_errors/experiment.py --all --source rescore   # CPU or GPU
    python questions/renaming/code_only_errors/experiment.py --summarize

## Results

Errors per 1,000 uses, mean of 3 runs (stored runs, 17 Dec 2026):

| names per length | 10 | 100 | 300 | 1,000 | 10,000 |
|---|---|---|---|---|---|
| first letter, no context | 422 | 215 | 166 | 165 | 155 |
| copy, no context | 378 | 467 | 366 | 230 | 20 |
| first letter, two programs before | 216 | 191 | 181 | 195 | 172 |
| copy, two programs before | 573 | 354 | 161 | 60 | 11 |

Three passes over the 1,000-name data: copy errors go from 230 to 214 per 1,000.

**Answer: mostly confirmed.** Copy errors fall from 378 to 20 per 1,000 as the number of names grows (573 to 11 with two
programs before), while first-letter errors stay between 155 and 215 from 100 names on. More passes over the same
names do not help. The exception is 10 names without context (see Notes).

**Reproduction.** Scoring the checkpoints again gives the same table within 11 errors
per 1,000:

| names per length, scored again | 10 | 100 | 300 | 1,000 | 10,000 |
|---|---|---|---|---|---|
| first letter, no context | 432 | 217 | 159 | 165 | 163 |
| copy, no context | 367 | 466 | 369 | 233 | 20 |
| first letter, two programs before | 214 | 187 | 178 | 192 | 175 |
| copy, two programs before | 575 | 358 | 155 | 63 | 11 |

The tracing models (`trace_C`, `trace_D`) give exactly the stored counts. What is written instead of a wrong first
letter (`written_instead_per_1000.csv`) differs by at most 12 per 1,000 between the two.

## Notes

Without context, first-letter errors at 10 names are more than twice those at 100 names or more, so
the two kinds of error are not fully separate at that end.
