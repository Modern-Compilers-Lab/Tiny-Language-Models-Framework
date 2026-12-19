# Zakaria's ~19M models: training sets and training runs

Status: done, all 17 models trained (19 Dec 2026). Papers: none directly; every names/ question reads these
models. Compute: CPU data jobs (about 1 day of 16 CPUs
for CodeParrot download + packing + the treated sets); training about 20,000 steps x 256 x 1024
tokens per model (their 2_train: "peak 16 GiB at micro-batch 16"), roughly 10-12 A100-hours per
codeparrot model, 18 models, so about 200 A100-hours on the cluster; small presets (ctx 320) about 2
A100-hours each.

## Question

Can we rebuild, with their code unchanged, every model their experiments read: the lr 3e-4
StarCoder baseline and its halfvar twin (two training seeds), the Llama, MHA and width-320
variants, the four name conditions, the two reference-token models, and the three small
presets used for the benchmarks?

## Hypothesis

Their pipeline is deterministic given PYTHONHASHSEED=0 and the seeds; the rebuilt models match their
training logs (final loss within seed noise). We have no copy of their checkpoints, so their reported
numbers are the comparison: each names/ question sends them one table to confirm.

## How the experiment works

One cell per step of their `tinylm/originals/other_models/hpc/` pipeline, each calling their
`run.py` (or one of their scripts) unchanged through `tinylm.legacy.run`, outputs in the
working folder `other_models_work` laid out like their `om_runs` (`hpc/common.sh`, `paths.json`
overridden by `OTHER_MODELS_PATHS`):

- `data-codeparrot` (1_data): `run.py prepare --dataset codeparrot`, then `pack`.
- `inputs` (3_inputs): `experiment prepare --n 2000` (evaluation corpus), `experiment lexicon
  --packed --audit-corpus` (training names and token counts), `experiment prepare --cloze 3000
  --lexicon` (ClozeTest cache).
- `data-halfvar`: `experiment transform --mode halfvar --seed 2` + `pack` (the set
  5_train_variant ARM=halfvar reads; its build command is not in an sbatch file, the docs give it).
- `data-slots`, `data-slotsall` (8_slots_data): `slots.tokenizer_with_slots`, `transform --mode
  slots|slotsall --seed 2`, `pack --tokenizer tokenizer-slots`.
- `data-names-{plain,random,exchange,familiar}` (13_name_conditions): `augment.py --rows 400000
  --seed 2 --lexicon <baseline lexicon>` + `pack`.
- `data-codesearchnet`, `data-thevault`: `run.py prepare --dataset ... --arch ...` (the corpora
  of their small presets, docs/datasets.md).
- `train:<model>` (2_train / 5_train_variant): `run.py train --config configs/<recipe>.json
  --data <set>/data/codeparrot.jsonl --packed <set>/packed --run models/<model> --seed <s>`
  (+ `--tokenizer tokenizer-slots` for slots). Model names follow their scripts
  (`<VARIANT><-ARM>-s<SEED>`); the list is `runner.MODELS`.
- Recipes: starcoder-codeparrot-lr3e-4 (GPT-BigCode small, 20 layers, width 192, 3 heads,
  MQA, context 1024, 20,000 steps, batch 256 x 1024, lr 3e-4, warmup 1000, cosine to 0.1, wd 0.1);
  llama-codeparrot-lr3e-4, starcoder-mha-codeparrot-lr3e-4, starcoder-w320-codeparrot-lr3e-4
  (width 320, 5 heads); starcoder-small / llama-small / gpt_neox-small (context 320, CodeSearchNet
  or The Vault, 20,000 steps, batch 16).

## How the results answer the question

- A step is done when their own completion marker exists (`*.manifest.json`, `manifest.json`,
  `results/training.json`), as their sbatch files test. `models.csv` lists which models exist.
- Match: R2 against their logs (final training loss within 0.03 of their value) once they send them;
  the analyses' tables (all_numbers.csv in each question) are the real check.

## How to run it

On the cluster. Data jobs need the network (Hugging Face) and CPUs only; training jobs one A100:

    python experiment.py --job data-codeparrot      # then inputs, data-halfvar, ...
    python experiment.py --all --on cluster          # every job; finished steps are skipped
    python experiment.py --summarize                # models.csv

Requirement: `ijson`, used by the benchmark and dataset downloads, comes with
`pip install -e "tinylm[all]"`.

Smoke test (CPU, fixture data, never downloads): `python experiment.py --smoke --job data-halfvar`
(about 15 s) or `--job train:starcoder-codeparrot-lr3e-4-halfvar-s2` (2 steps of a 2-layer
model, written to `models_smoke/`). `data-codesearchnet` and `data-thevault` only print a skip
in smoke.

## Results

State on 19 December 2026: the 17 models in `runner.MODELS` are trained, and all the data steps are done. The models have training seed 2, except the two `-s3` models (seed 3).

Loss of the CodeParrot models on held-out text after 20,000 steps:

| model | training text | loss |
|---|---|---|
| StarCoder, seeds 2 / 3 | plain | 1.688 / 1.693 |
| StarCoder, multi-head attention | plain | 1.757 |
| StarCoder, width 320 | plain | 1.478 |
| Llama | plain | 1.598 |
| StarCoder, seeds 2 / 3 | half of the variables renamed (halfvar) | 1.824 / 1.821 |
| Llama | half of the variables renamed (halfvar) | 1.731 |
| StarCoder, name condition plain | 400,000 rows, names kept | 1.691 |
| StarCoder, name condition random | 400,000 rows, random names | 1.823 |
| StarCoder, name condition exchange | 400,000 rows, names exchanged | 1.730 |
| StarCoder, name condition familiar | 400,000 rows, familiar names | 1.771 |
| StarCoder, reference tokens for half of the variables (slots) | reference tokens | 1.759 |
| StarCoder, reference tokens for all variables (slotsall) | reference tokens | 1.731 |

**These losses compare models only within the same training text**: each one is measured on the last 2,048 blocks of the model's
own training set, which were kept out of training. A higher loss on renamed text does not mean a worse model, because random names
are harder to predict. Two training seeds on the same text differ by .004.

The three small presets have no held-out text in their recipe. Their final training losses are 2.567 (StarCoder), 2.311 (Llama) and 2.204
(GPT-NeoX, which is trained on another dataset).

The comparison with the original training logs (R2, within 0.03) has not been made, because we do not have these logs. The
tables of the other names/ questions remain the real check.

## Notes

- 2026-12-11: the codeparrot halfvar set's build command is reconstructed from their docs
  (variable-renaming.md §3) and 9_adapt (which reads `codeparrot-halfvar/data/codeparrot.jsonl`);
  they should confirm the seed (2) and that it was packed with the default tokenizer.
- The training seed of the baseline is the recipe's (2); `-s3` models use `--seed 3`.
