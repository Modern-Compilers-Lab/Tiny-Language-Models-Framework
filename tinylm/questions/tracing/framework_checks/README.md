# Framework checks: is the TinyPy framework what the TinyLM paper says?

Status: done (17 Dec, CPU): 6 cells, 19 of 20 rows ok; the one FAIL is the expected
TEST_COUNT 2,048 vs 1,024.
Papers: TinyLM paper, Sec. 2.4 (language definitions, fig:alpha_beta_side_by_side,
fig:MiniPy_codetracing, fig:fullpipline), Sec. 3.2 and App. "Training / Hyperparameters"
(tab:model_hyperparams), App. "Data Deduplication", Sec. 3.3 (evaluation); inventory ids TL-F1 to
TL-F5. Compute: CPU only; minutes (the dedup check regenerates 20,000 programs with
Ibrahim's generator on 64 cores).

## Question

Do TinyLM's TinyPy generator, tokenizers, model preset and training recipe have the properties
the TinyLM paper states, so that the other TinyLM questions run what the paper describes?

## Hypothesis

Every stated property holds, except the documented test-file size (2,048 written, 1,024 scored).

## How the experiment works

One cell per check; each writes rows (check, item, paper value, measured value, ok) to `checks.csv`:

- `vocabulary` (TL-F1): 52 tokens for Tiny-alpha (TinyLM `tinypy(1)`, `tinypy(2)`, and Ibrahim's
  alpha tokenizer), 57 for Tiny-beta (their beta tokenizer adds `for`, `in`, `range`, `(`, `)`).
- `languages` (TL-F1): TinyLM's native alpha and beta generators: nesting depth <= 2, 5-10
  lines, beta uses for loops.
- `dedup` (TL-F2): no duplicate programs (SHA-256 of the full text) in a run of Ibrahim's
  generator (`generate_rq`, rarity 1%), which deduplicates with a global hash set before the split.
- `model` (TL-F4): preset `tinytracer-21m`: 12 layers, 16 heads, width 384, context 512, about
  21M parameters (21.28M with 52 tokens).
- `recipe` (TL-F4): `train.TINYTRACER`: AdamW, learning rate 1e-3 to 1e-4 (cosine), 10%
  warm-up, batch 512 sequences, 1 epoch.
- `test_size` (TL-F5): the test file holds `TEST_COUNT` programs
  (`research_question_2/data_generation/data_preparation_CB_parallel.py`), the evaluator
  scores `examples[:1024]` (`research_question_2/evaluation/simple_arch.py:328`).

## How the results answer the question

- Each row is an R0 check: `ok` must be true. Expected failure: TEST_COUNT = 2,048 (the paper's
  "1,024 test examples" is the number scored, not the file size; not an error in the results).
- Any other failure means a question of the TinyLM paper does not run what the paper describes;
  fix the library before reading those results.
- Printed numbers: `papers/tinylm/numbers_tinypy.csv` rows tagged `tracing/framework_checks`.

## How to run it

    python experiment.py --all               # any CPU machine (the dedup cell wants 64 cores)
    python experiment.py --summarize         # framework_checks.csv

Smoke test (CPU, about 1 min for all six): `python experiment.py --smoke --all` (dedup on 200
native programs instead of 20,000 from the original generator).

## Results

One run of each of the 6 CPU cells (17 Dec), deterministic checks, no seeds involved except the
dedup run of Ibrahim's generator. File:
`results/tracing/framework_checks/2026-12-17_161649_summary/framework_checks.csv` (20 rows).

| check | item | paper | measured | ok |
|---|---|---|---|---|
| vocabulary | alpha: TinyLM tinypy(1), tinypy(2), their tokenizer | 52 | 52, 52, 52 | yes |
| vocabulary | beta: their tokenizer | 57 | 57 | yes |
| languages | alpha and beta: max nesting depth / lines per program | 2 / 5-10 | 2 / 5-10 | yes |
| languages | beta uses for loops | yes | yes | yes |
| dedup | duplicate programs among 20,032 from their generator | 0 | 0 | yes |
| model | layers / heads / width; context | 12/16/384; 512 | 12/16/384; 512 | yes |
| model | parameters (M) | 21 | 21.28 | yes |
| recipe | AdamW; lr max / min; warm-up; batch; epochs | adamw; 1e-3 / 1e-4; 0.1; 512; 1 | same | yes |
| test_size | programs scored by simple_arch.py | 1,024 | 1,024 | yes |
| test_size | test file written (TEST_COUNT) | 1,024 | **2,048** | **no** |

**Answer: confirmed.** The hypothesis is "Every stated property holds, except the documented
test-file size (2,048 written, 1,024 scored)", and that is what the run gives: 19 of 20 rows ok,
the only FAIL is TEST_COUNT.

Why TEST_COUNT fails and why it does not matter: Ibrahim's
`research_question_2/data_generation/data_preparation_CB_parallel.py` sets `TEST_COUNT = 2048`
(line 15), so each test file holds 2,048 programs, while `research_question_2/evaluation/simple_arch.py`
line 328 keeps `examples = examples[:1024]`. The paper's "1,024 test examples" is the number
scored, which the second test_size row confirms; the TinyLM TinyLM questions also score the
first 1,024 programs (e.g. `tracing/ood_variants`). The check compares the paper's 1,024 with the
file size, so it fails by design. The paper's wording could say "1,024 scored test examples";
it is not an error in any result.

Paper comparison (audit: `papers/tinylm/numbers_tinypy.csv` rows tagged `tracing/framework_checks`):
13 MATCHING EXACTLY (vocabulary 52 and 57, 12/16/384, context 512, about 21M parameters, batch 512,
learning rates, 10% warm-up, one epoch, 1,024 test examples scored, depth <= 2, 5-10 lines, no
duplicates), 1 NOT CHECKED (AdamW: the printed value has no number). TEST_COUNT has no printed row.

Limits:
- The dedup check covers one run of 20,032 programs from their generator, not their full 20M training
  files.
- `languages` checks TinyLM's native generators, not their files.
- The audit does not enforce the `ok must be True` part of these rows' aggregation; no row is
  affected today.
- Not checked (narrative only, see Notes): TL-F3 determinism filtering, TL-F6 single epoch is
  enough, TL-F7 training times. The final LayerNorm (vs RMSNorm in the table) is not a check row.
- The earlier smoke note ("24 of 25 rows") is superseded: the current code writes 20 rows.

## Notes

- Not checked, narrative only: TL-F3 determinism filtering (commented out of the paper; the
  filter script exists but `data_preparation_CB_parallel.py` reads the unfiltered `raw_ID.txt`),
  TL-F6 "a single epoch is enough" (no experiment or numbers), TL-F7 training times (1h30 alpha,
  4h30 beta on 4 A100; no logs).
- The blocks use RMSNorm as tab:model_hyperparams says, but the final norm is LayerNorm (inventory TL-F4);
  TinyLM follows the code.
- TinyLM has no beta tokenizer (57 tokens); the vocabulary check reads Ibrahim's file. Library
  candidate: `tokenizers.tinypy(1, language="beta")`.
