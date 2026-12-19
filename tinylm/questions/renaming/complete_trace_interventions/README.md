# Complete traces under copy-head interventions

Status: done (14-15 Dec 2026): reference, legacy and native, 6 models each; answer
confirmed; every audited Table 5c number reproduced.
Papers: the ICLR paper, Sec. 4.4 last paragraph and App. E.1 "Complete generated
traces", Table 5c (tab:traces-tracing); inventory id ICLR-8 (Aziz's follow-up task T2).
Compute: legacy or native, 7 conditions x 5,120 greedy traces per model, about 1 A100-hour
per model, 6 models; reference, seconds on CPU.

## Question

Forced attention and ablation (renaming/forced_attention, renaming/copy_heads) score a single
name-ending token. Do the three copy heads matter for generating a whole trace correctly, and is
repairing the failing name endings enough to make whole traces correct?

## Hypothesis

Zeroing the three selected heads breaks nearly every correct trace, while zeroing three random
heads breaks far fewer. Forcing the heads onto the matching name only where the model errs (an
oracle) repairs a share of the failed traces and breaks none; forcing them at every name ending
also repairs traces but disturbs correct predictions, so accuracy changes little.

## How the experiment works

- Data: the renamed (OOD) programs of Aziz's paired 10,240-program pool, rows 5,120-10,239: the
  half never used to select heads (seed 8675309471923, regenerated with
  `tinylm.data.tinypy.legacy.generate_skeleton`).
- Models: Aziz's TinyTracers at 0.5% and 1% diversity, seeds 2345, 97346, 4089576 (paper
  seeds 1-3), final checkpoint (asset `aziz_checkpoints`). Selected heads: each model's top-3
  copy heads on its own-seed probe set, read from Aziz's `copy_summary_all.csv`
  (`tinylm/originals/dry_framework_new/reference_results/`).
- Conditions: (a) none; (b) the 3 selected heads zeroed at every position; (c) 3 random heads
  from any layer except the selected ones, zeroed, 3 fixed-seed draws (CRC32 of
  "t2|pct|seed"); (d) ORACLE: while the generated trace still equals the reference, at every
  position where the reference says the current name ends, the 3 heads attend uniformly to the
  delimiters after the earlier occurrences of the same name; (e) ORACLE: as (d) but only where
  the unmodified model would write the wrong token.
- Measurement: exact match of the complete greedy trace (KV cache, sliding window 512); per
  program: correct, number of forced positions, first divergence. Per model and condition:
  accuracy, repaired = wrong in (a) and correct now, broken = correct in (a) and wrong now.
- Implementations: `reference` reads Aziz's per-program CSVs `followup_T2/t2_pct*_seed*_*.csv`
  (asset `aziz_t1t2`); `legacy` re-runs their
  `followup_t2_trace_interventions.py` (needs `aziz_data`, their folder with
  `10240_snippets_test_OOD.txt`); `native` calls
  `tinylm.interp.methods.trace_interventions.trace_interventions` (the TinyLM port of their
  script; fp32).
- Table 5c: accuracy = mean over the three seeds; repaired and broken = counts summed over the
  seeds; condition (c) = mean of the three draws.

## How the results answer the question

- Confirmed if (b) breaks more than 80% of the correct traces in every model while (c) breaks
  less than half as many on average, and (e) repairs a positive share of the failures with zero
  broken traces.
- Refuted if (c) breaks as many traces as (b), or (e) repairs none.
- Reproduction:
  - `reference` (R0): every printed cell (accuracy, repaired, broken at 0.1%; the caption's
    counts 12,053 / 3,307 and 9,575 / 5,785) equal.
  - `legacy` (R0): equal to `reference` per program, with Aziz's bf16 autocast (their default).
  - `native`: per-program equality with a `legacy --no-amp` run (fp32). Against the printed
    (bf16) numbers: within ±0.01 accuracy and ±0.02 repaired/broken rates, same verdicts.
- Printed numbers: `papers/iclr2027/numbers_tinypy.csv`, rows tagged
  `renaming/complete_trace_interventions`; also the text's ranges (8-18 forced positions per
  program in (d), 1.0-1.6 per failed trace in (e), random-draw breakage median 7%, range 2-100%)
  from `table5c_per_model.csv`.

## How to run it

    python experiment.py --all --implementation reference          # anywhere, CPU
    python experiment.py --all --implementation native --on lanes  # original machine, 1 GPU per cell
    python experiment.py --all --implementation legacy --on lanes  # original machine
    python experiment.py --summarize          # table5c.csv, table5c_per_model.csv

Smoke test (CPU, < 1 min): `python experiment.py --smoke --pct 0.5 --seed 2345 --implementation native`
(4 programs, tiny random model, heads (0,0), (1,1), (1,2)).

## Results

Runs (14 Dec 2026): 2 diversities x 3 seeds (2345, 97346, 4089576), stored final
checkpoints (no retraining), 5,120 renamed programs per model, three implementations. Summary:
`results/renaming/complete_trace_interventions/2026-12-15_170817_summary/` (`table5c.csv`,
`table5c_per_model.csv`). Table 5c, `legacy` (= `reference`); accuracy = mean over seeds,
repaired / broken as a share of the failed / correct traces summed over seeds:

| condition | 0.5%: exact | repaired | broken | 1%: exact | repaired | broken |
|---|---:|---:|---:|---:|---:|---:|
| (a) none | 21.53% | - | - | 37.66% | - | - |
| (b) 3 selected heads zeroed | 1.17% | 0.01% | 94.62% | 0.33% | 0.01% | 99.14% |
| (c) 3 random heads zeroed (3 draws) | 17.81% | 0.82% | 20.30% | 30.54% | 1.24% | 20.97% |
| (d) forced, every name end (oracle) | 23.85% | 9.69% | 24.55% | 37.94% | 19.57% | 31.67% |
| (e) forced, only on errors (oracle) | 31.67% | 12.92% | 0.00% | 54.90% | 27.66% | 0.00% |

Failed / correct traces in (a): 12,053 / 3,307 (0.5%) and 9,575 / 5,785 (1%).

Answer: **confirmed**, by the rule in "How the results answer the question": (b) breaks at
least 82.9% of the correct traces in every model (1.0 in four of six); (c) breaks 20.30% /
20.97% on average, under half of (b); (e) repairs 12.92% / 27.66% of the failures with zero
broken traces. As hypothesised, (d) changes accuracy little (+2.3 / +0.3 points): it repairs 1,168 / 1,874
failed traces but breaks 812 / 1,832 correct ones.

Reproduction:
- `legacy` vs `reference` (R0): every per-model count and rate identical (difference 0);
  per-program equality was not compared.
- `native` vs `legacy`: every Table 5c cell within 0.0013 (accuracy, repaired) and 0.0020
  (broken), inside the ±0.01 / ±0.02 tolerances; same verdicts. The per-program check against a
  `legacy --no-amp` (fp32) run: NOT RUN (no such run).
- Paper (`numbers_tinypy.csv`, audited against `reference`): all 26 Table 5c cells, the four
  caption counts and the text's ranges (>80% broken by (b) in each model; random-draw breakage
  median 7% and range 2%-100% over 18 draws, computed 6.79% and 2.18%-100%; forced positions
  8-18 per program in (d) and 1.0-1.6 per failed trace in (e)): MATCHING EXACTLY. Legacy has
  the same values.

Limits: 3 seeds per level; stored checkpoints; one set of 3 random draws per model, and their
spread is wide (one draw at 0.5% seed 2345 breaks all 1,032 correct traces; another at 1% seed
4089576 breaks 56%); no layer-matched random control (Notes); (d) and (e) are oracle
diagnostics, not a repair method.

## Notes

- The T2 -> Table 5c mapping is inferred from Aziz's report (no file says "5c"). Open
  confirmations (items a-h: ablation kind, which 5,120
  programs) were never closed in writing; the script's defaults (zero ablation, rows
  5,120-10,239) are taken as the protocol.
- (d) and (e) use the reference trace to decide where to intervene: they are diagnostics, not a
  repair method (the paper says so).
- No layer-matched random control was run for complete traces (earlier notes, §6f).
