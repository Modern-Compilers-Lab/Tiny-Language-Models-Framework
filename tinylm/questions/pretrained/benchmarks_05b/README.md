# HumanEval / MBPP under renaming at Qwen2.5-Coder-0.5B, 3 seeds [rebuilt from stored outputs]

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only; nothing re-scored).

## Question

Does halfvar continued pretraining raise pass@1 on HumanEval/MBPP prompts whose variables are all renamed (random
strings, natural names), without a cost on unrenamed prompts; and how much does every CPT run lose against the base
model on full prompts?

## Hypothesis

halfvar - plain > 0 under all-variable renaming, interval including 0 on full/original prompts; every arm below base.

## How the experiment works

One cell runs code/r3v2_bench3.py unchanged (through ../r3_stored.py; writes redirected into the run folder) on the
stored per-task files results/R3/bench/scored/<tag>_{humaneval,mbpp,py150}.jsonl of base qwen05, q05lr2_{plain,
halfvar}_s{1337,1338,1339}, cpt2e5_natvar_s* and the LR-1e-4 cpt_{plain,halfvar}_s*. Task view: pass@1 per task =
mean over renaming variants; a task counts only if its orig row and all variants have a passing reference; tasks
common to all 16 models; paired bootstrap over tasks (2,000, rng 0). LR rule: full-prompt pass@1 over all tasks,
run minus base. The LR rule's (a) part reads the stored q05lr2.json idrep N0 accuracies (rebuilt bit for bit in
../renamed_accuracy_seeds).

## Outputs

- `check_by_section.csv`: 1,443/1,443 numeric leaves equal to results/R3/cpt_v2/analysis/q05lr2_bench3.json (bit for bit).
- `values_q05lr2_bench3.csv`; summary `paper_values.csv` (every bench x condition x pair, pooled, interval, per seed;
  per-run forgetting with `loss` = base - run).
- Additional check: HumanEval all_nat halfvar - plain = +.0260 [.0028, .0508]; all_rand +.0264
  [.0028, .0508]. Both print as +.026 [.003, .051]; the coincidence is real.

## How the results answer the question

Rules set before scoring (runs/work/protocols), not from these results:

- Renamed prompts (all_rand, all_nat; HumanEval and MBPP separately): protocols/R3_benchmarks.md, "Comparisons and
  reading rules (fixed in advance)", rule 1. With D = halfvar - plain, paired per seed: "benefit holds" iff D > 0 in all
  3 seeds AND the pooled 95% interval excludes 0; "reversed" iff D < 0 in all 3 seeds AND the interval excludes 0;
  otherwise "not shown" (the protocol notes HumanEval alone, n = 164, has a power of roughly +-4 points).
- Unrenamed prompts (full, orig): R3_benchmarks.md rule 1 lists the cost on unmodified prompts as secondary ("reported,
  not part of the verdict"). No pre-set decision; the hypothesis' "interval including 0" is read directly from the
  pooled interval (descriptive).
- Distance to base: protocols/R3_cpt_scale.md Amendment 1, rule (b): full-prompt pass@1 on HumanEval and on MBPP each
  >= base - .05 (tolerance used again in protocols/R3_forgetting.md, "Decision rule"). The hypothesis "every arm below
  base" has no pre-set test; it is read as loss = base - run > 0 for every run (descriptive).
- Confirmed if all four renamed cells "hold", both unrenamed intervals include 0 and every run is below base; refuted
  if a renamed cell is "reversed"; otherwise partly.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --all              # 1 cell (analysis q05lr2_bench3, source stored), CPU, under a minute
    $PY experiment.py --summarize        # paper_values.csv, check_summary.csv

## Rebuilt vs re-scored

Re-scoring the 16 stored 0.5B checkpoints with TinyLM's r3b_benchmark would take about 1.45 GPU-hours per model
(HumanEval 580 s + MBPP 4,390 s + py150 about 190 s in logs/r3b/q05lr2_plain_s1337.log), about 10 h for the 7 models
behind the printed numbers (base, plain and halfvar x 3). Not done here.

## Results

[rebuilt from stored outputs] Printed values and audit outcome (rows of
question pretrained/benchmarks_05b); per-seed values from the summary run 2026-12-17_171649_summary `paper_values.csv`.

| quantity (0.5B, halfvar - plain pass@1) | printed [95%] | per seed 1337 / 1338 / 1339 | rule outcome | audit |
|---|---|---|---|---|
| MBPP all_rand | +.046 [.034, .058] | +.04890 / +.04347 / +.04514 | holds | MATCHING EXACTLY |
| HumanEval all_rand | +.026 [.003, .051] | +.01585 / +.01951 / +.04390 | holds | MATCHING EXACTLY |
| MBPP all_nat | +.015 [.007, .023] | +.01588 / +.01839 / +.01108 | holds | MATCHING EXACTLY |
| HumanEval all_nat | +.026 [.003, .051] | +.01951 / +.03171 / +.02683 | holds | MATCHING EXACTLY |
| MBPP full (unrenamed) | +.005 [-.009, +.018] | +.01356 / +.00313 / -.00313 | interval includes 0 | MATCHING EXACTLY |
| HumanEval full (unrenamed) | -.016 [-.049, +.014] | -.01220 / -.03659 / +.00000 | interval includes 0 | MATCHING EXACTLY |
| loss vs base, MBPP full, every plain and halfvar run | .059-.074 | | all > 0; all above the .05 tolerance | MATCHING EXACTLY |
| loss vs base, HumanEval full, every plain and halfvar run | .030-.067 | | all > 0 | MATCHING EXACTLY |

Answer: confirmed. The benefit holds in all four renamed cells (3/3 seeds positive, intervals exclude 0), both
unrenamed intervals include 0, and every LR-2e-5 run is below base (on MBPP every run also misses the .05 tolerance of
R3_cpt_scale.md Amendment 1 (b); see ../forgetting).

Limits: 3 seeds per arm; intervals cover task sampling only, not seeds; HumanEval has 164 tasks (lower bounds .003);
nothing re-scored (stored per-task outputs only).
