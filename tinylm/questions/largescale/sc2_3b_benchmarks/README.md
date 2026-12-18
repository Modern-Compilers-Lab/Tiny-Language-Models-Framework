# StarCoder2-3B continued pre-training: HumanEval/MBPP under renaming (plain, halfvar, quartervar)

Status: not complete (see Results).
Block L5 of the TinyLM build.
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

Not complete yet.
