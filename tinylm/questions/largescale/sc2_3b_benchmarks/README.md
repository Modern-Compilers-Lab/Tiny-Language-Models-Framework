# StarCoder2-3B continued pre-training: HumanEval/MBPP under renaming (plain, halfvar, quartervar)

Status: done (11 Dec 2026): 20 of 20 model x benchmark cells (the base model scored once); R0
almost exact (0 completions differ; 2 of 29,993 MBPP pass results differ for one model). Block L5 of the TinyLM build.
Compute: 10 models x (HumanEval + MBPP), about 1.7 A100-hours per model (bf16,
batch 24), about 17 A100-hours; one node (8 x A100-SXM4-80GB).

## Question

When StarCoder2-3B continues pre-training on Python with a fraction of the local variables
renamed (halfvar: half of the renameable locals of each function; quartervar: a quarter),
does pass@1 on renamed HumanEval/MBPP prompts improve relative to plain continued
pre-training, at what cost on unmodified prompts, and how much of the base model's pass@1 is
lost (forgetting)?

## Hypothesis

halfvar and quartervar both raise pass@1 on all-variables-renamed prompts (all_nat, all_rand)
relative to plain; quartervar keeps most of halfvar's gain with no measurable cost on orig;
every CPT arm stays below the base model on orig (forgetting).

## How the experiment works

- Models (asset `pretrained_checkpoints`): `sc2lr2_{plain,halfvar}_s{1337,1338,1339}` and
  `sc2lr2q_quartervar_s{1337,1338,1339}` (LR 2e-5, 900M tokens, the original r3_cpt_train.py),
  and the base `bigcode/starcoder2-3b`.
- Data (asset `pretrained_results`/R3/bench/sets): the original prompt sets `humaneval.jsonl` (5,084
  rows) and `mbpp.jsonl` (29,993 rows): conditions full, orig, one_nat / one_ph / one_rand,
  all_nat / all_ph / all_rand, rc_cb / rc_naive / rc_rn (ReCode); k = renaming variant.
- Measurement: `tinylm.evaluate.benchmarks.r3b_benchmark(version=2)`, which reproduces
  `code/r3b_eval2.py` (trailing newlines stripped from the prompt, bf16, batch 24, greedy,
  384 new tokens, sandboxed execution with py310_env). The stored runs used r3b_eval2 for every
  model here (generation keys `codestrip`; the base model's analysis file is `sc2_3b_v2nl`).
- Environment: torch 2.5.1+cu121, transformers 5.5.4 (py310_env), A100-SXM4-80GB (the stored
  environment; rule R0). Recorded per run in by_condition.csv (torch, gpu).

## How the results answer the question

- Task view (as code/r3q_analyze3.py / r3v2_bench3.py): pass@1 per task = mean over its
  variants; a task counts only if its orig row and all its variants have a passing reference.
  Contrasts = mean over 3 seeds of the per-seed differences, 95% paired bootstrap over tasks
  (2,000 draws, rng 0).
- Confirmed if quartervar - plain and halfvar - plain are positive on all_rand and all_nat with
  intervals above zero on MBPP, and quartervar - plain on orig has an interval including zero.
- Reproduction rule R0 (stored models, stored environment): `check_against_stored.csv` must
  show 0 completions and 0 pass results differing from `results/R3/bench/scored/<tag>_<bench>.jsonl`
  for every model; then `contrasts.csv` (tinylm) equals `contrasts.csv` (stored) exactly.
- Printed numbers: from `results/R3/forgetting` / D7_sc2_quarter_3seed (code/r3q_analyze3.py).

## How to run it

On the original machine, with `source l5_env.sh` (torch 2.5.1, TinyLM on PYTHONPATH,
TINYLM_PROFILE naming pretrained_results, pretrained_checkpoints, py310_python):

    $PY experiment.py --arm plain --seed 1337 --bench mbpp     # one cell, one GPU
    $PY experiment.py --all                                     # every cell, one after another
    $PY experiment.py --summarize      # check_against_stored.csv, contrasts.csv

Smoke test (one GPU, about 4 min): `$PY experiment.py --smoke --arm plain --seed 1337 --bench humaneval`
(two conditions only; completions then differ from the stored ones because bf16 batches are
composed differently, so the smoke run checks wiring, not R0).

## Notes

- The base model is scored once (seed cell 1337); its other seed cells do nothing.
- py150 (line completion) is not ported to TinyLM yet; the R4 identifier views at 3B wait
  for gate G-E2 (tinylm.evaluate.code_tasks vs decmech).

## Results

Run 11 Dec 2026 on the original machine (stored models, stored environment). Summary:
`results/largescale/sc2_3b_benchmarks/2026-12-11_223819_summary/{check_against_stored,contrasts}.csv`.

Reproduction (R0): every model gives the same completions as the stored scored files (0 of 5,084
HumanEval and 0 of 29,993 MBPP rows differ, for each of the 10 models). The pass results are equal
too, except 2 MBPP rows of quartervar seed 1337, where the completion is the same and the
execution result differs (cause not checked). So R0 is not met exactly; `contrasts.csv` (tinylm)
equals the stored one exactly except four MBPP quartervar contrasts: one_rand quartervar - plain
and quartervar - halfvar (0.00007) and orig quartervar - plain and quartervar - halfvar (0.00035).
The table below gives the tinylm values.

Contrasts (task view, mean over 3 seeds, 95% paired bootstrap over tasks), MBPP:

| condition | halfvar - plain | quartervar - plain | quartervar - halfvar |
|---|---|---|---|
| orig | -.0052 [-.0170, .0063] | +.0017 [-.0090, .0129] | +.0070 [-.0042, .0188] |
| all_rand | +.0153 [.0059, .0252] | +.0178 [.0091, .0267] | +.0024 [-.0048, .0102] |
| all_nat | -.0001 [-.0077, .0070] | +.0029 [-.0035, .0095] | +.0031 [-.0036, .0091] |
| full | -.0469 [-.0622, -.0320] | -.0059 [-.0205, .0087] | +.0410 [.0275, .0560] |

HumanEval (164 tasks): all_rand halfvar - plain +.0098 [-.0183, .0362], quartervar - plain
+.0252 [.0012, .0508]; all_nat +.0085 [-.0094, .0260] and +.0248 [.0061, .0447]; orig
quartervar - plain +.0142 [-.0163, .0427].

**Answer: partly.** By the rule above: on MBPP all_rand both arms are above plain with intervals
above zero, and quartervar - plain on orig includes zero; but on MBPP all_nat neither arm is above
plain (halfvar -.0001, quartervar +.0029, both intervals include zero). On full MBPP prompts
halfvar costs 4.7 points against plain and quartervar does not (-.0059, interval includes zero).

Limits: 3 seeds per arm, one base model; py150 not ported; the forgetting against the base model
is computed in `pretrained/forgetting`, not here.
