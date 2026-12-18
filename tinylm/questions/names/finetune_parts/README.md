# Which weights have to change for a trained model to cope with renamed variables?

Status: run (18 Dec 2026): all parts on StarCoder; on Llama all but `mlp`. Papers: none yet (Zakaria's 7_finetune_parts line).
Compute: 6 parts x 2 base models; 1,500 steps x 256 x 1024 tokens of
continued training (his budget: 2 h) plus the pointer analysis (1.5 h) each, about 40
A100-hours on the cluster.

## Question

If a trained baseline is continued on high-diversity (halfvar) data but only one part of it may
change (attention queries and keys, everything but them, values/outputs, embeddings and norms,
MLPs, or all), which part has to change to recover robustness to renaming?

## Hypothesis

Training only the query/key weights recovers most of what full fine-tuning recovers on the
pointer measures (the failure is where the heads look); training everything but qk recovers
little.

## How the experiment works

- Start: `starcoder-codeparrot-lr3e-4` (and `llama-codeparrot-lr3e-4-s2` with recipe
  `finetune-renamed-llama`, his RECIPE option).
- Training (his 7_finetune_parts.sh → 5_train_variant): `run.py train --config
  configs/finetune-renamed.json --data codeparrot-halfvar/... --packed ... --seed 2 --pretrained
  <base>/model [--train-only <part>]`: 1,500 steps, batch 256 x 1024, lr 1e-4, warmup 100, cosine
  to 0.1, no weight decay. Parts: `qk`, `ov+mlp+embeddings+norms` (label ft-renamed-not-qk),
  `all`, `ov`, `embeddings+norms`, `mlp`.
- Analysis: his `pointer` experiment on each result (6_model_experiments task 0, `--batch 48`,
  ARM = label).

## How the results answer the question

- Confirmed if ft-renamed-qk's pointer accuracy on unseen names recovers at least half of the gap
  between the base model and ft-renamed-all, and ft-renamed-not-qk recovers less than qk.
- Refuted if not-qk recovers as much as qk.
- Match: Zakaria's runs; `all_numbers.csv` (R2 rule: single runs, within 0.03).

## How to run it

On the cluster (A100), after names/models_19m (data-halfvar and the base models):

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU: 2 steps of the tiny fixture model, then a toy pointer run, about 1 min):
`python experiment.py --smoke --base starcoder-codeparrot-lr3e-4 --part qk`.

## Results

Runs of 18 December 2026: six parts continued from StarCoder (`starcoder-codeparrot-lr3e-4`, seed 2) and five parts
(all but `mlp`) from Llama (`llama-codeparrot-lr3e-4-s2`). Training seed 2, one run per part. Pointer accuracy
is the accuracy at the first token of a variable name, on 13,574 uses in half B (chance .217). The base-model values
come from names/pointer.

| part trained | StarCoder: original names | StarCoder: unseen names | Llama: original names | Llama: unseen names |
|---|---|---|---|---|
| none (base model) | .569 | .359 | .626 | .420 |
| `qk` | .578 | .377 | .632 | .443 |
| everything but `qk` | .581 | .424 | .633 | .476 |
| `all` | .581 | .425 | .633 | .480 |
| `ov` | .578 | .390 | .632 | .455 |
| `embeddings+norms` | .573 | .389 | .629 | .449 |
| `mlp` | .580 | .410 | missing | missing |

**Answer: refuted.** On unseen names, training only `qk` recovers .018 of the .066 that full training recovers on StarCoder
(.023 of .060 on Llama), less than half. Training everything except `qk` recovers almost all of it in both models
(.424 against .425, and .476 against .480). On StarCoder, each of `ov`, `embeddings+norms` and `mlp` alone recovers more than `qk`; on Llama,
`ov` and `embeddings+norms` recover .035 and .029, slightly more than `qk` (.023).
For comparison, the halfvar StarCoder trained from scratch (names/pointer) reaches .456. Limits: one run per part, one
seed. The Llama `mlp` run is missing.

## Notes

- 2026-12-11: native port pending; his code runs unchanged. In smoke the continued models are
  written under `models_smoke/`, never over the fixture models.
