# Zakaria's three ~19M small models on their seven standard benchmarks

Status: done on the three presets, seven benchmarks each (17-19 Dec 2026). Papers: none (framework validation).
Compute: 3 models x 7 benchmarks, direct evaluation, about 10-60 A100 minutes each
(CRUXEval with 5 samples the longest), about 10 A100-hours on the cluster; preparation downloads each
benchmark once (network, CPU).

## Question

How do the framework's three small presets (StarCoder 18.9M, Llama 18.3M, GPT-NeoX 18.3M,
20 layers, width 192, 3 heads, context 320), trained on CodeSearchNet or The Vault, score on the
seven benchmarks of their suite? This is the baseline table for every later comparison.

## Hypothesis

All three are weak but above chance on the cloze tests and line completion and near zero on
CRUXEval and BIFI; the three families are within a few points of each other.

## How the experiment works

- Models: `starcoder-small-s2`, `llama-small-s2` (CodeSearchNet), `gpt_neox-small-s2` (The
  Vault), from names/models_19m (their configs `<arch>-small.json`, 20,000 steps, batch 16).
- Benchmarks (`run.py benchmark prepare --benchmark B --run <benchmarks>/data/B`, official TEST
  splits, version clean): codexglue_py150, codexglue_cloze_all, codexglue_cloze_maxmin, bifi,
  manytypes4py, cruxeval_input, cruxeval_output.
- Evaluation: `run.py benchmark evaluate --data ... --model <model>/model --batch 2` on every
  TEST example (their docs/benchmarks.md loop: `--max-new-tokens 64`; CRUXEval with `--samples 5
  --temperature 0.2` for pass@5). Metrics as their `benchmark_suite/metrics.py`
  (`results/metrics.json`).
- Context: the evaluator reads up to 1,024 tokens by default, but the models were trained on 320.
  StarCoder learns one vector per position, so every later position is untrained: on PY150 its
  accuracy falls from .31 to .12 after about 256 tokens. PY150, the cloze tests and
  ManyTypes4Py are therefore read with 320 tokens. CRUXEval and BIFI keep 1,024, because a prompt that does
  not fit is an error there (the longest BIFI program has 347 tokens).
- BIFI is evaluated on the CPU, because their evaluator repairs one program at a time. Its archive is taken from
  `<other_models_work>/datasets/bench-src/bifi_data_minimal.zip` when that file exists, and is downloaded otherwise.
- ManyTypes4Py is reduced: the full protocol ranks 46,786 training types for each of 154,635 test
  items, which would take weeks per model. Here the candidates are the 1,000 most frequent training
  types of at most 200 characters (80% of the training labels) and the items are 10,000 evenly spaced test items. An item whose
  type is not a candidate counts as wrong. These numbers are not comparable with published ones.

## How the results answer the question

- No hypothesis test beyond the ordering; the table is a reference.
- Match: Zakaria's runs; `all_numbers.csv` (benchmark, model, metric, value), R2 rule.

## How to run it

On the cluster (A100). Preparation needs the network and `ijson` (not in mybase):

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU, a few fixture rows per benchmark prepared with `--source`, never a download,
4 examples, about 15 s; cloze about 90 s):
`python experiment.py --smoke --model starcoder-small-s2 --benchmark codexglue_py150`.

## Results

Runs of 17–19 December 2026: the three small presets (`starcoder-small-s2`, `llama-small-s2`, `gpt_neox-small-s2`),
one training seed each, one evaluation run per model and benchmark. Context 320 for all benchmarks except CRUXEval and BIFI (1,024).

| benchmark (metric) | StarCoder | Llama | GPT-NeoX |
|---|---|---|---|
| PY150 token completion (token accuracy, 37.1 M tokens) | .353 | .372 | .408 |
| CodeXGLUE cloze, all (accuracy, 40,137 items) | .259 | .237 | .265 |
| CodeXGLUE cloze, max/min (accuracy, 1,264 items) | .543 | .562 | .555 |
| BIFI (repair accuracy, 15,055 programs) | .0004 | .0001 | .0000 |
| ManyTypes4Py, reduced (exact match @1 / @10, 10,000 items) | .005 / .019 | .002 / .014 | .005 / .017 |
| CRUXEval-I (pass@1 / pass@5, 800 items) | .000 / .000 | .000 / .000 | .000 / .000 |
| CRUXEval-O (pass@1 / pass@5, 800 items) | .003 / .005 | .003 / .006 | .011 / .020 |

- As expected, all three models are near zero on CRUXEval: none solves a single CRUXEval-I item. ManyTypes4Py is also
  near zero (at most .019 at 10 guesses), and its reduced setting is not comparable with published numbers.
- The three families are within .03 of each other on both cloze tests. No family is best on both: GPT-NeoX leads on
  the full cloze test and Llama on max/min.
- BIFI is near zero, as expected: StarCoder repairs 6 of 15,055 programs, Llama 1 and GPT-NeoX none. All seven repairs
  are of unbalanced brackets (3,999 programs); no syntax or indentation error (11,056 programs) is repaired. Most programs cannot be repaired in this setting: with the
  option of their documentation (`--max-new-tokens 64`) the model writes at most 64 tokens, and only 10% of the test programs have
  64 tokens or fewer. The score therefore says little about the models themselves.
- One seed per model, so differences of a few points are not established.

## Notes

- 2026-12-11: native port pending; their code runs unchanged. Fine-tuned evaluation
  (`--finetune-config`, py150/bifi/manytypes4py only) is not part of this question.
