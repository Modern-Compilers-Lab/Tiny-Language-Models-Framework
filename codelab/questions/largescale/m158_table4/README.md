# 158M StarCoder: seed-paired Table 4 (identifier reproduction, misuse localization, cloze)

Status: done (11-12 Dec 2026; R0: 9/9 snapshots, every per-item array and cloze item file identical; 15/15 paired rows equal the stored paired table). Papers: the ICLR paper, Table 4 (158M,
plain vs halfvar) and its seed-paired version (runs/analysis/E1_table4_paired,
"halfvar - plain, same seed; 95% t-interval df=2"). Block L2. Compute: 9
snapshots x 15-30 A100-minutes.

## Question

At 158M parameters, does training on code with half of each function's local variables renamed
(halfvar) change accuracy on identifier reproduction, variable-misuse localization and
ClozeTest-all, on unmodified code (N = 0) and with N = 1, 2, 4, 8 variables renamed? poolvar
(renaming from a small fixed pool) is the low-diversity control.

## Hypothesis

halfvar costs a little on unmodified code (N = 0) and gains at N = 8 on identifier reproduction
and misuse localization; cloze barely moves.

## How the experiment works

- Models: snap100 (final) of the 158M GPT-BigCode runs, seeds 1337-1339:
  plain and halfvar = the student's runs `.../s25_run{,_s1338,_s1339}/ckpt/{arm}/snap100`
  (asset `m158_ckpt_student`, read in place, never copied); poolvar = our runs
  `runs/s25_run*/ckpt/poolvar/snap100` (asset `m158_ckpt_poolvar`).
- Data: the student's eval corpus (asset `m158_eval_corpus`: real6_corpus.json, 1,998
  CodeSearchNet functions; cloze_all_items_n3000.json).
- Measurement: `runs/analysis/code/table4_items.py` (asset `analysis_code`), which calls the
  student's own task implementations (decmech bundle `.addon45_src` + vendored repro) and saves
  per-item correctness; run unchanged through `codelab.legacy.run` with Python 3.10 / torch 2.5.1
  (py310_env), PYTHONHASHSEED=0. One cell = one (arm, seed), all three tasks.
- Native port: `codelab.evaluate.code_tasks` (idrep, misuse_localization, cloze) replaces the
  legacy call once gate G-E2 (code_tasks vs decmech, per item) has passed.

## How the results answer the question

- Paired difference halfvar - plain per seed; mean, sample SD, 95% t interval (df = 2), number
  of negative seeds (as e1_table4_paired.py).
- Confirmed if the N = 8 difference is positive in all three seeds for identifier reproduction
  and misuse localization; refuted if negative in two or more seeds.
- Reproduction rule R0: `check_against_stored.csv`: every per-item array of every snapshot equal
  to `runs/analysis/table4_items/<tag>.npz` (0 arrays differing); `check_against_paper.csv`:
  paired means equal to `E1_table4_paired/table4_paired.csv` (the stored paired table, built from the
  student's curves_5tasks.csv) to 1e-9.

## How to run it

On the original machine, `source codelab_work/l5_env.sh`:

    $PY experiment.py --all                 # 9 cells
    $PY experiment.py --summarize           # check_against_stored.csv, table4_paired_accuracy.csv, check_against_paper.csv

Smoke test (one GPU, about 1 min, identifier reproduction only):
`$PY experiment.py --smoke --arm plain --seed 1337` then `$PY experiment.py --smoke --summarize`.

## Results

Full run (11-12 Dec): R0 exact (see Status). Smoke (11 Dec): s1337 plain, identifier reproduction: 6 of 6 per-item arrays identical to the
stored file.

13 Dec 2026 (summary run 2026-12-13_131736): App D.4 per-seed paired item bootstrap added (`item_bootstrap()`):
runs/analysis/code/analyze_round2.py, unchanged, through `../round2_on_mirror.py` on a mirror whose table4_items/
holds this folder's per-item outputs (table4_new/, seeds 1340-1342 and fullvar, is the stored folder: out of scope,
not reproduced). The wrapper also records the script's unrounded `paired()` returns (`paired_calls.json`).
`check_round2_against_stored.csv`: 60/60 158M rows identical to round2_results/round2_table4_contrasts.csv.
`table4_item_bootstrap.csv`: unrounded per-seed intervals, seeds 1337-1339. Against the revised ICLR PDF: 11/12
printed bounds equal; seed 1338 identifier lower bound is -0.023489 (the script prints -0.0235), printed -.024: a
double rounding in the text, last digit only; the interval still excludes zero as stated.
