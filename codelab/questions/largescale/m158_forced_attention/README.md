# 158M StarCoder: forced attention of the copy heads

Status: done (12 Dec 2026; R0: 9/9 raw outputs identical to the stored ones, and the rebuilt table byte-identical). Paper: the ICLR paper, Sec 4.5 + App E.2 (ICLR-21): forcing the top-k copy heads to attend to the right earlier occurrence repairs 76/78% of renaming failures at k = 12 (random 3/5%), 70/76% at k = 3 (random 19%, both arms); targets on another variable repair <2% and shift predictions 63/70%; Table 6 heads (ICLR-22); ICLR-26/27/28 come from runs/analysis passA (m158_ablation_passA). Block L1.
Compute: 9 cells (3 seeds x plain/halfvar/poolvar), minutes each.

## Question and hypothesis

Pointing the copy heads at the right earlier occurrence repairs most renaming failures, and random heads do not.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339, via `runs_rescore/` (asset
  `m158_runs_rescore`): the run folders of the poolvar run (`run_poolvar.sh --rescore-baselines`,
  25-26 Sep 2026) that wrote `poolvar_results/force45_numbers.md`, the file holding the printed values.
- Script: the original `add_force45.py` (poolvar package, asset `m158_pkg`), `--worker ARM snap100`, one
  cell per (seed, arm), unchanged through codelab.legacy on a private mirror of the run folders
  (the script writes into <run_dir>/results/; the stored results are never touched); GPU index
  in gpu.json.
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128,
  transformers 5.5.4).** Items: split B of add_mech45's item set under Python 3.12 (about 9,548
  occurrences). Precision: the script's own.

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv` (each raw JSON equal to
  `runs_rescore/<run>/results/raw_force45/<arm>_snap100.json`, run-specific fields dropped) and
  `check_against_paper.csv` (the table rebuilt with `--plot-only` from the cells' JSONs
  byte-identical to the stored `force45_numbers.md`, equal to `poolvar_results/force45_numbers.md`).
- Printed values: `papers/iclr2027/numbers_realcode158m.csv`, rows of this question.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm plain     # GPUs 2-7
    $PY experiment.py --summarize

Smoke: `$PY experiment.py --smoke --seed 1337 --arm plain`.

## Results

12 Dec 2026: R0 exact (see Status).

13 Dec 2026 (summary run 2026-12-13_131856): `ranked_top16.csv` added (`ranked_heads()`: result['ranked_top16'] of
every model, rank order, from the cells' outputs). App E Table 6 (ranks 1-12, low = plain, high = halfvar, seeds
1/2/3 = 1337/1338/1339 = the training seeds in the runs' configs): 72/72 head identities equal the revised PDF.
