# 158M StarCoder: mean ablation of the copy heads

Status: done (12 Dec 2026; R0: 9/9 raw outputs identical to the stored ones, and the rebuilt table byte-identical). Paper: the ICLR paper, Fig 7B (ICLR-20): first-token accuracy on split B after mean-ablating the top-k copy heads, k = 1..15, vs 10 random head sets (gate .214/.298); the layer-matched control and accuracy gap (ICLR-24/25) come from runs/analysis passB (m158_ablation_passB). Block L1.
Compute: 9 cells (3 seeds x plain/halfvar/poolvar), minutes each.

## Question and hypothesis

Removing (mean-ablating) the few heads that copy earlier names costs far more accuracy on renamed code than removing random heads.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339, via `runs_rescore/` (asset
  `m158_runs_rescore`): the run folders of the poolvar run (`run_poolvar.sh --rescore-baselines`,
  25-26 Sep 2026) that wrote `poolvar_results/meanabl45_numbers.md`, the file holding the printed values.
- Script: the original `add_meanablate45.py` (poolvar package, asset `m158_pkg`), `--worker ARM snap100`, one
  cell per (seed, arm), unchanged through codelab.legacy on a private mirror of the run folders
  (the script writes into <run_dir>/results/; the stored results are never touched); GPU index
  in gpu.json.
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128,
  transformers 5.5.4).** Items: split B of add_mech45's item set under Python 3.12 (about 9,548
  occurrences). Precision: the script's own.

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv` (each raw JSON equal to
  `runs_rescore/<run>/results/raw_meanabl45/<arm>_snap100.json`, run-specific fields dropped) and
  `check_against_paper.csv` (the table rebuilt with `--plot-only` from the cells' JSONs
  byte-identical to the stored `meanabl45_numbers.md`, equal to `poolvar_results/meanabl45_numbers.md`).
- Printed values: `papers/iclr2027/numbers_realcode158m.csv`, rows of this question.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm plain     # GPUs 2-7
    $PY experiment.py --summarize

Smoke: `$PY experiment.py --smoke --seed 1337 --arm plain`.

## Results

12 Dec 2026: R0 exact (see Status).
