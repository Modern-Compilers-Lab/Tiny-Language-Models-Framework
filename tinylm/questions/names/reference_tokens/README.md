# Reference tokens (VREF) and LoRA adaptation, read across Python, JavaScript, Java and Go

Status: done (19 Dec 2026): the baseline model, the model trained on renamed code (halfvar), and the two models trained from
scratch with reference tokens (slots, slotsall). Papers: none yet (Zakaria's remedy line, docs
variable-renaming.md §8). Compute: 7 adapters x 2 sources (2,000
LoRA steps each, about 1 A100-hour) and 16 crosslang + 2 gate runs (about 30 A100 minutes each),
about 25 A100-hours on the cluster. The multilang export needs the network once.

## Question

Can a model read variables through reference tokens (a placeholder token, optionally declared
with a spelling) instead of names, and does a small low-rank adapter teach a 19M model to use
them, in Python and in languages it was not adapted on? How much does a model expect names at
all (gate)?

## Hypothesis

After adaptation on `handles` or `matched3`, accuracy through reference tokens on renamed code
(h_unseen, slots) approaches accuracy with the original names and beats random-name adaptation
(`random`, the high-diversity comparison at the same cost) on unseen names; the gain carries to
JavaScript, Java and Go.

## How the experiment works

- Data (their 10_multilang_data): functions exported once with `multidata.py export` (train:
  python, javascript, java; test: 6,000 per language, Go included), then `multidata.py build
  --arm {plain,handles,random,mixed,matched3,...} --per-language 60000 --seed 2`; and the
  CodeParrot files of names/models_19m (`plain`, `halfvar`).
- Adaptation (their 9_adapt): `adapt.py --model <19M model> --data <arm file> --out <models>/<label>
  [--slots]`: LoRA rank 16, alpha 32 on every linear layer of the blocks, trainable new embedding
  and output rows (lr 1e-3), 2,000 steps, 12,000 documents, lr 1e-4; merged and saved.
- Sources: `starcoder-codeparrot-lr3e-4` and its halfvar twin; adapter `none` = the model as is.
- Reading (their 11_crosslang): `crosslang.py --data-dir multilang/test --renamings 7`: per
  language and naming (original, unseen, prefixed, swapped; h_* reference tokens declared with
  each; slots bare), `accuracy` (first token), `whole`, `among`, `line`; votes `ens_unseen8`,
  `ens_meaningless` over the extra renamings.
- Gate (their 12_gate): `gate.py` on the same functions and items, unadapted models.

## How the results answer the question

- Confirmed if, for the handles/matched3 adapters, `among` on h_unseen is within 0.05 of
  `among` on original names in every language and above the `random` adapter's unseen `among`.
- Refuted if the reference-token readings stay below random-name adaptation on unseen names.
- Match: Zakaria's runs; `all_numbers.csv` (every scalar by source, adapter, language, naming).

## How to run it

On the cluster (A100). Once, with network: their `multidata.py export` for train and test (see
10_multilang_data.sbatch header) into `other_models_work/datasets/multilang/{train,test}`. Then:

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU, 4-language fixture functions, tiny model, 2 adapter steps):
`python experiment.py --smoke --source starcoder-codeparrot-lr3e-4 --adapter handles --experiment crosslang`.

## Results

Runs of 17 December 2026: the baseline StarCoder model (seed 2), without an adapter and with six adapters. One training
run per adapter.

Share of items where the model prefers the right variable among those of the function (`among`):

| | Python | JavaScript | Java | Go |
|---|---|---|---|---|
| no adapter: original names / unseen names | .727 / .557 | .536 / .443 | .516 / .410 | .505 / .423 |
| adapted on random names (`random`): unseen names | .565 | .503 | .513 | .445 |
| adapted on reference tokens (`handles`): unseen names read through tokens | .612 | .535 | .574 | .429 |
| adapted on reference tokens (`matched3`): unseen names read through tokens | .617 | .533 | .564 | .435 |
| `handles` / `matched3`: original names, same model | .714 / .686 | .594 / .570 | .587 / .553 | .534 / .494 |

**Answer: partly confirmed.**
- Reading through reference tokens beats adapting on random names in Python (+.05), JavaScript (+.03) and Java (+.05 to
  +.06). It does not in Go (-.01 to -.02), the language the adapter never saw.
- The gap to the original names is at most .05 only in Java (both adapters) and in JavaScript (`matched3`). In Python
  .07 to .10 remains.
- The spelling declared with a token hardly matters: original and unseen spellings differ by at most .01.
- Adapting on Python alone (`plain`) changes nothing. Adapting on the three languages without renaming (`mplain`) raises
  JavaScript and Java by .07 to .10 on original names, so part of every gain there comes from seeing the language.

Limits: one model, one run per adapter, no interval. `accuracy` (the first token written) is not compared between names
and reference tokens, because a reference token is always a single token.

**Second source: StarCoder trained on 50% renamed code (halfvar seed 2), runs of 18 December 2026.** One run per
adapter.

| halfvar s2 | Python | JavaScript | Java | Go |
|---|---|---|---|---|
| no adapter: original names / unseen names | .720 / .636 | .522 / .466 | .511 / .424 | .506 / .440 |
| adapted on random names (`random`): unseen names | .627 | .523 | .530 | .463 |
| adapted on reference tokens (`handles`): unseen names read through tokens | .652 | .543 | .579 | .456 |
| adapted on reference tokens (`matched3`): unseen names read through tokens | .642 | .527 | .578 | .435 |
| adapted on both (`mixed`): unseen names read through tokens | .634 | .536 | .577 | .421 |
| adapted without renaming (`mplain`): unseen names | .622 | .508 | .514 | .458 |
| `handles` / `matched3`: original names, same model | .701 / .679 | .573 / .552 | .596 / .557 | .538 / .517 |

Halfvar training alone raises unseen names without an adapter in every language. Python gains the most (.636 against
.557 for the baseline). Reading through reference tokens still beats random-name adaptation in Python (+.03),
JavaScript (+.02) and Java (+.05), but not in Go (-.01). `matched3` and `mixed` agree with
this only in Java (+.05): they gain at most .02 in Python and JavaScript and lose .03 to .04 in Go. With `handles`, the gap to the original names is now within .05 in Python,
JavaScript and Java, but not in Go (.08). One model, one seed, one run per adapter, no interval.

**Trained from scratch on reference tokens (seed 2), runs of 19 December 2026.** These two models are not adapted. In their CodeParrot
training text (Python only), half of the variables of each function (`slots`) or all of them (`slotsall`) were reference tokens
without a declared spelling. Their natural reading is therefore the bare one (`slots` in `crosslang.csv`): every variable becomes a token, so the text
is the same whatever the names are. Share `among`:

| model and reading | Python | JavaScript | Java | Go |
|---|---|---|---|---|
| baseline: original names / unseen names | .727 / .557 | .536 / .443 | .516 / .410 | .505 / .423 |
| tokens for half of the variables: original / unseen names | .694 / .542 | .527 / .440 | .504 / .402 | .511 / .418 |
| tokens for half of the variables: bare tokens | .661 | .470 | .500 | .423 |
| tokens for all variables: original / unseen names | .678 / .521 | .524 / .438 | .495 / .390 | .502 / .415 |
| tokens for all variables: bare tokens | **.690** | .511 | .563 | .434 |
| tokens for all variables: unseen names declared with tokens (`h_unseen`) | .642 | .497 | .528 | .414 |
| baseline adapted with `handles`: bare tokens | .624 | .543 | .575 | .429 |

- **With tokens for all variables, most of the loss from unseen names disappears in three of the four languages.** The bare reading is within .04 of the baseline on the original names in
  Python (.690 against .727) and JavaScript (.511 against .536), and above it in Java (.563 against .516). In Go a gap of .07 remains.
- This is the highest reading through tokens in Python in this question (`handles` on the halfvar model: .652).
- The gain carries to JavaScript and Java, which these models never saw in training. The adapters, which were trained on these two languages, still read them better.
- More tokens in training help the token reading (Python .661 with half, .690 with all) and cost accuracy on names (original names .694 and
  .678, against .727).
- These models are not better on unseen names written as names (.542 and .521, against .557). The gain needs the wrapper that
  replaces names by tokens before the model reads the code.

One model per setting, one seed, no interval.

## Notes

- 2026-12-11: native port pending; their code runs unchanged. Their adaptations of published models
  (DeepSeek-Coder, CodeLlama, Qwen; `--bos`) are out of this question's scope (19M models only).
- The 4-language arms (`handles4`, `random4`) and the Python-only arms (`mixedpy`, `randompy`,
  `matchedpy`, `matched3py`) of 9_adapt need files that their 10_multilang_data does not build;
  add them to `ADAPT` once they say how they were made.
