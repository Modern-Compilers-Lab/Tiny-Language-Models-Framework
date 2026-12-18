# 158M StarCoder: retention and absolute accuracy under renaming

Status: done (12 Dec 2026; R0 against the student's curves_5tasks.csv, 90/90 rows,
max |diff| 5.6e-17). Papers: the ICLR paper, Sec 4.5 Fig 6 (ICLR-13) and App D.4
Table 4 (ICLR-14); TinyLM paper, Sec "Larger-Scale" fig:retention_scores (TL-S4) and App absacc
fig:absacc-large with 0.477/0.505, 0.550/0.581, 0.322/0.318 (TL-S5). Block L1.
Compute: none of its own (CPU, seconds); it reads the outputs of `largescale/m158_table4`.

## Question

At 158M parameters (tiny_starcoder_py shape, 40k steps, 10.49B tokens of codeparrot-clean),
does half-variable renaming (halfvar) keep more of the model's correct answers when N = 1, 2,
4, 8 variables of the test code are renamed, on identifier reproduction, variable-misuse
localization and ClozeTest-all, and what is its absolute accuracy?

## Hypothesis

Retention at N = 8 is higher for halfvar than for plain on identifier reproduction and misuse
localization; cloze moves less; absolute accuracy on unmodified code (N = 0) is slightly lower.

## How the experiment works

- Models and scorers: those of `largescale/m158_table4` (snap100 of plain/halfvar/poolvar x
  seeds 1337-1339; the student's decmech scorers through `table4_items.py`, per item).
- This folder computes, per arm, seed and N (as curves_5tasks.csv): accuracy = correct / scored
  items at N; retention = among each arm's own N = 0-correct items still scored at N, the
  fraction still correct; cloze from `cloze_summary` (safe items: accuracy_safe, retention_safe).
- poolvar rows are included (the small-pool control of `largescale/m158_poolvar`).

## How the results answer the question

- Confirmed if halfvar - plain retention at N = 8 is positive in every seed for identifier
  reproduction and misuse localization.
- Reproduction rule R0: `check_against_stored.csv` equals the student's
  `.../s25_run*/results/curves_5tasks.csv` (snap100) on every (task, arm, seed, N)
  (|diff| <= 1e-12). Printed numbers: `papers/iclr2027/numbers_realcode158m.csv` and
  `papers/tinylm/numbers_realcode158m.csv`, rows tagged `largescale/m158_retention`.

## How to run it

    (in largescale/m158_table4) $PY experiment.py --all
    $PY experiment.py --summarize     # per_seed.csv, summary.csv, check_against_stored.csv

## Results

12 Dec 2026: 90 rows (3 tasks x plain/halfvar x 3 seeds x 5 N) equal curves_5tasks.csv,
max |diff| 5.6e-17. Seed means (summary.csv) e.g. cloze plain/halfvar N = 0: .318/.322.

13 Dec 2026 (summary run 2026-12-13_131618): App D.4 Table 4b added (`table4_paired.csv`, from `paired_table()`:
halfvar - plain, same seed, accuracy and retention, mean / SD / 95% t(2) interval / seeds negative, the definition of
runs/analysis/code/e1_table4_paired.py; `per_seed_full` = unrounded per-seed differences). 27/27 rows equal the stored
E1_table4_paired/table4_paired.csv (max |diff| 1.7e-16; n_neg and per-seed strings identical). Against the revised
ICLR PDF (13 Dec): 114/114 printed numbers equal, including the text's per-seed -.021 / -.018
(unrounded -0.0214708 = -628/29249 and -0.0184622; the stored 4-decimal strings -0.0215 / -0.0185 were ties).
