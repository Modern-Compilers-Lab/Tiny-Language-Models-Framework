# Retrain the 19.1M StarCoder models with TinyLM (plain, halfvar, highdiv)

Status: done, 9 of 9 models. Papers: the models behind TinyLM TL-S1/S2/S3 and ICLR-16b,
ICLR-25 (19M), ICLR-29. Compute: native training, 9 cells (3 arms x 3 seeds),
about 2.3 A100-hours each in October (8,396 s on one GPU per run), so about 21 A100-hours on
the cluster; the stream preparation is CPU only (12 workers, about 1 hour per seed and treatment).

## Question

Do the 19.1M results hold when the models are retrained by TinyLM's trainer from the same
token streams and recipe? This is the R1 check of everything the realcode/ questions measure on
the stored checkpoints.

## Hypothesis

Retrained models reach the October final losses within seed noise and give the same retention
results (seed means within 2 SE or 0.02, same signs).

## How the experiment works

- Data: codeparrot-clean (asset `codeparrot_clean`, the Hugging Face snapshot with
  `file-*.json.gz`, 54 shards). The October token streams were deleted after training (only
  `runs/data/<seed>/paired.json` remains), so they are rebuilt by the original worker
  `lib/prep.py` (`process_file`, unchanged; in `originals/other_models/experiments/robustness_to_variable_renaming/`) in the same order as
  `strict.py prepare_starcoder`: every document kept (SUBSET_MOD 1), 1 in 512 to validation,
  renaming key = seed, treatments `halfvar` (p = 0.5) and `rename` (every local); per-shard parts
  merged in file order. `strict.py prep-star` itself is not called: it writes into the October
  run folder. The streams are stored items (`tokens/starcoder_streams-<key>`), shared by arms.
- Arms: plain = `halfvar/train_plain.bin`, halfvar = `halfvar/train_rename.bin`, highdiv =
  `rename/train_rename.bin` (strict.py train_starcoder).
- Model and recipe: preset `gpt_bigcode-19m`, recipe `STARCODER_SMALL` (Muon lr 0.02 + AdamW lr
  6e-4, betas 0.9/0.95, wd 0.1, warmup 50, cosine to 0.1, 4,000 steps x 262,144 tokens, context
  1024, bf16), seeds 1337-1339 (init and data order).
- Output: the store item `models/trained_model-<key>`; `checkpoint.csv` gives the final snapshot
  as a model folder (with the tokenizer files linked) that `retention_19m` and `copy_heads_19m`
  read when `CHECKPOINTS = "retrained"`.

## How the results answer the question

- R1 (retrained with the paper's seeds): `check_against_october.csv` (final training loss vs the
  October `history.json`, 1.75 for plain-s1337) within 0.02; then `retention_19m` with retrained
  models: seed means within 2 SE or 0.02 of the stored-model values and all verdicts unchanged.
- This question prints no number itself.

## How to run it

On the cluster (A100), profile with `codeparrot_clean` (the models need nothing else; with `starcoder19m_runs`, the summary
also compares the final losses with the October runs):

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU, about 2 min: one shard of 200 fixture documents, 2 steps of 2 x 64 tokens on
the full-size 19M model): `python experiment.py --smoke --arm halfvar --seed 1337`.

## Results

All nine models are trained (16 December 2026). Final training loss, TinyLM against October:

| arm | seed 1337 | seed 1338 | seed 1339 |
|---|---|---|---|
| plain | 1.7518 / 1.7517 | 1.7528 / 1.7531 | 1.7579 / 1.7581 |
| halfvar | 1.7807 / 1.7914 | 1.8457 / 1.8439 | 1.8141 / 1.8136 |
| highdiv | 1.9031 / 1.8997 | 1.8770 / 1.8767 | 1.9341 / 1.9299 |

**Answer: confirmed.** The largest difference is 0.011, inside the 0.02 rule. The retention check on these models is in
`realcode/retention_19m_retrained`: all averages are within 0.016 of the original ones and no verdict changes.

## Notes

- 2026-12-11: the original runs used `strict.py train-star` → `lib/train.py`; TinyLM's
  STARCODER_SMALL transcribes its settings (recipe.py, SCL/SCT line references). Bitwise equality
  is not expected (different trainer); R1 is the rule.
