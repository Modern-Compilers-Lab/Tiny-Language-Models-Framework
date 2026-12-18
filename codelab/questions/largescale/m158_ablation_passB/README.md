# 158M StarCoder: ablation pass B

Status: done (12 Dec 2026; R0 exact, see Results). Paper: the ICLR paper, App E.3: Fig 17 layer-matched random-head mean ablation (.342/.380 vs copy heads .023/.009; ICLR-24), accuracy gap under copy-head removal (DiD -.089 [-.335, +.157]; ICLR-25), per-seed gaps and swapped heads, the layers of the top heads. Block L1. Compute:
9 cells (3 seeds x plain/halfvar/poolvar), 18 (pass A) or 34 (pass B) A100-minutes each.

## Question

Are the copy heads necessary: does removing them hurt more than removing random heads from the SAME layers, and does the plain-halfvar accuracy gap close when they are removed?

## Hypothesis

The copy heads are needed: removing them costs far more than removing random heads of the same layers. If
they also carry the benefit of diverse names, the accuracy gap between the two models closes without them.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339, via `runs/` (asset `m158_runs`).
- Script: our `runs/analysis/code/ablation45_passB.py` (built on the student's add_force45.py /
  add_meanablate45.py, imported unchanged), one cell per (seed, arm), unchanged through codelab.legacy on a
  private mirror of runs/<seed run>; then the original `analyze_passB.py` and `summarize_passB.py`.
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128, transformers 5.5.4),
  PYTHONHASHSEED=0, PYTHONPATH empty (as code/queue.sh).** Items: split B of add_mech45's item set under
  Python 3.12 (1,513 functions, 9,548 occurrences).
- analyze_passB.py reads the stored add_meanablate45 outputs for its gate, read only. summarize_passB.py also reads passB_results/base_first_ood.json, which NO script writes (hand-made on 7 Nov 2026: the 3-seed baseline OOD first-token accuracy per arm); it is copied from the stored folder and flagged. Each cell takes --cross-from = the other arm's pass-A output of the same seed, from largescale/m158_ablation_passA (run that first).

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv` (every per-cell JSON and npz equal to
  `runs/analysis/passB/`; model path, run dir and minutes ignored) and `check_against_paper.csv`
  (e2/e3 summaries and per-seed CSVs, gate_meanabl45.csv, SUMMARY_passB.md byte-identical to `runs/analysis/passB_results/`, the files behind the printed values).

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm plain      # GPUs 2-7
    $PY experiment.py --summarize

Smoke: `$PY experiment.py --smoke --seed 1337 --arm plain` (40 functions).

## Results

12 Dec 2026: R0 exact: 18/18 per-cell outputs (9 JSON, 9 npz; paths of the cross-from file ignored) and 6/6 summary files (e2/e3 summaries and per-seed CSVs, gate_meanabl45.csv, SUMMARY_passB.md) identical to the stored ones, with the hand-made base_first_ood.json copied from the stored folder.
