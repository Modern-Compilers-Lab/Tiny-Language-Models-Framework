# Where renamed traces first go wrong

Status: done (14-15 Dec 2026): reference, legacy and native, 6 models each; answer
confirmed; 91.2% / 93.7% reproduced. Papers: the ICLR
paper, Sec. 4.2 "Localising the failure" (91.2% at 0.5%, 93.7% at 1%); inventory id
ICLR-2. Compute: legacy or native, about 20 A100-minutes per model (10,240 greedy
traces), 6 models; reference, seconds on CPU.

## Question

When a TinyTracer trained on low-diversity names fails on a renamed program, where in the trace
is its first error? If most first errors fall at one kind of decision, the mechanism analysis can
focus on that decision.

## Hypothesis

At low diversity almost every renamed failure starts where a variable name should end: the model
keeps writing letters instead of the delimiter (for example '=') after an unseen name.

## How the experiment works

- Data: Aziz's paired evaluation programs, rows 0-5,119 of the 10,240 pool (seed
  8675309471923), with training names at the model's diversity (ID) and with unseen names (OOD).
- Models: Aziz's TinyTracers at 0.5% and 1% diversity, seeds 2345, 97346, 4089576, final
  checkpoint (asset `aziz_checkpoints`).
- Measurement: greedy generation of every trace (Aziz's evaluator: hard match, tokens up to the
  first blank line). For each failed trace, the first trace token where the generated tokens
  differ from the reference. A failure is a name-end failure if the previous reference token is
  a letter and the expected token is not (the name should have ended). Per model and set: n,
  failures, analysed, `pct_name_end`. Sec. 4.2 pools the three seeds weighted by `analysed`.
- Implementations: `reference` reads Aziz's `failures_summary.csv`
  (`tinylm/originals/dry_framework_new/reference_results`); `legacy` re-runs their
  `03_evaluation/eval_checkpoint.py` and `04_behavioral/failure_analysis.py` (needs
  `aziz_data`, their test files `10240_*_snippets_test_ID.txt` and `10240_snippets_test_OOD.txt`);
  `native` uses `tinylm.evaluate.trace_exact_match(definition="dry")` on the regenerated
  programs and applies the rule above (`first_divergence` in experiment.py).

## How the results answer the question

- Confirmed if the pooled name-end share is above 80% at both 0.5% and 1%.
- Refuted if it is below 50% at either level.
- Reproduction:
  - `reference` and `legacy` (R0): 91.2 and 93.7 at one decimal.
  - `native` (gate G-E1 for the dry definition): failures and name-end counts identical to
    `legacy` per model (same generator, same evaluator rule); if the bf16 autocast of the
    original changes a few traces, within ±0.5 points.

## How to run it

    python experiment.py --all --implementation reference          # anywhere, CPU
    python experiment.py --all --implementation native --on lanes  # original machine
    python experiment.py --all --implementation legacy --on lanes  # original machine
    python experiment.py --summarize        # sec42_failure_location.csv (pooled and per seed)

Smoke test (CPU, < 30 s): `python experiment.py --smoke --pct 0.5 --seed 2345 --implementation native`.

## Results

Runs (14 Dec 2026): 2 diversities x 3 seeds (2345, 97346, 4089576), stored final
checkpoints (no retraining), 5,120 renamed (OOD) programs per model, three implementations.
Summary: `results/renaming/failure_location/2026-12-15_170809_summary/sec42_failure_location.csv`;
per model: each run's `failures.csv`.

| pct | impl. | OOD failures analysed (3 seeds) | name-end share, pooled | per seed (2345 / 97346 / 4089576) |
|---:|---|---:|---:|---|
| 0.5 | reference = legacy | 12,174 | 91.18% | 85.86 / 92.34 / 95.56 |
| 0.5 | native | 12,182 | 91.10% | 85.76 / 92.31 / 95.45 |
| 1 | reference = legacy | 9,723 | 93.68% | 94.09 / 92.29 / 95.03 |
| 1 | native | 9,720 | 93.48% | 93.78 / 92.25 / 94.76 |

Answer: **confirmed**, by the rule in "How the results answer the question": the pooled
name-end share is above 80% at both levels (91.18%, 93.68%), and above 85% in every model.

Reproduction:
- `legacy` vs `reference` (R0): every per-model count and percentage identical (ID and OOD).
- `native` vs `legacy` (gate G-E1): not identical; OOD failures differ by 0-8 per model (e.g.
  3,930 vs 3,922 at 0.5% seed 4089576) and the name-end share by at most 0.31 points, so the
  ±0.5-point fallback passes. ID failures (not used in Sec. 4.2) are higher in native in every
  model (e.g. 25 vs 13 at 0.5% seed 2345; 27 vs 14 at 1% seed 4089576); legacy runs bf16
  autocast, native fp32.
- Paper (Sec. 4.2, audited against `reference`): 91.2 and 93.7: MATCHING EXACTLY (91.1796,
  93.6755); legacy gives the same values. The "thousands of failed traces" are 12,174 and 9,723.

Limits: 3 seeds per level; stored checkpoints only; the first-divergence rule is the one stated
above (a name-end failure needs a letter before and a non-letter expected), applied to greedy
traces; 1% and 0.5% only.

## Notes

- The paper adds "these correspond to thousands of failed traces": 12,174 and 9,723 analysed
  failures pooled over seeds (reference).
- Aziz's evaluator runs bf16 autocast on CUDA; TinyLM's runs fp32. A handful of traces may
  differ; the rule is unchanged.
- The ICLR-11 BPE tracers (renaming/bpe_tracers) answer the same question with a subword
  tokenizer, using a different (teacher-forced) definition.
