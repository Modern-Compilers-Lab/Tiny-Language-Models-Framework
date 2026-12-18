# Compute of the R3 continued-pretraining runs [rebuilt from stored outputs]

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only).

## Question

How long did each stored training run take?

## Hypothesis

None pre-set: this is a descriptive question. The only prior figure is a planning estimate in
runs/work/protocols/R3_forgetting.md, "Compute" ("Each 0.5B 900M-token run about 7.3 h on one A100"), which is not a
hypothesis test. What is checked is whether the printed compute is reproduced from the logs.

## How the experiment works

Each cell reads the last JSON progress line ("elapsed_h", "tok_per_s",
"tokens") of every stored log runs/work/logs/r3/<tag>.train.log written by code/r3_cpt_train.py (elapsed_h excludes
the segment lost before a resume). Families: q05 = q05lr2_{plain,halfvar}_s1337-1339 (6 runs); sc2 =
sc2lr2_{plain,halfvar}, sc2lr2m_halfvarmask, sc2lr2q_quartervar (x 3 seeds) and sc2lr2t_halfvartag_s1337 (13 runs).

## How the results answer the question

No pre-set rule; descriptive. No protocol in runs/work/protocols sets a hypothesis or a decision rule for the training
time. The only check is the audit of the printed values against the rebuilt ones (numbers_pretrained.csv): MATCHING
EXACTLY or MATCHING WITH ROUNDING means the printed compute is reproduced from the stored logs.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --all              # 2 cells (family q05, sc2; source stored), CPU
    $PY experiment.py --summarize        # train_time_summary.csv

## Results

q05: 7.28-7.42 h, mean 7.34 h (printed "about 7.3"). sc2: 34.06-34.95 h, mean 34.42 h, 13 runs, mean last
tok_per_s 7.26k (printed "34.1--35.0" and "about 7.2k"): the upper end 34.95 rounds to 34.9 and the rate to 7.3k,
one unit of the last printed digit each (audit: MATCHING WITH ROUNDING).

[rebuilt from stored outputs] Printed values and audit outcome (rows of
question pretrained/r3_compute; summary run 2026-12-17_171713_summary `train_time_summary.csv`).

| quantity | printed | rebuilt (audit value) | audit |
|---|---|---|---|
| 0.5B CPT run, hours on one A100 | about 7.3 | 7.3446 (mean) | MATCHING EXACTLY |
| StarCoder2-3B run, hours on one A100 | 34.1-35.0 | 34.0639-34.9459 | MATCHING WITH ROUNDING |
| number of StarCoder2-3B runs | 13 | 13 | MATCHING EXACTLY |
| StarCoder2-3B throughput, k tokens/s | about 7.2k | 7.26135 | MATCHING WITH ROUNDING |

Answer: not applicable (no pre-set rule; descriptive). The printed compute is reproduced from the stored training logs,
two of the four values to within one unit of the last printed digit.

Limits: elapsed_h excludes the segment lost before a resume (time lost to a resume is not counted); one log per
run (no repeated timing); nothing re-run.
