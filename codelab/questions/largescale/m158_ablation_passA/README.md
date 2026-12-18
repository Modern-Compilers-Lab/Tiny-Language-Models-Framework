# 158M StarCoder: ablation pass A

Status: done (12 Dec 2026; R0 exact, see Results). Paper: the ICLR paper, App E.3: Table 8 whole-identifier accuracy after forced attention (.322 -> .707, .408 -> .846; ICLR-26), Table 9 first-token error taxonomy (34/38% another variable; ICLR-27; the 'renaming_induced' rows, not 'all_renamed_errors'), attention before intervention vs correctness (AUROC .80-.86, +.073 on top-3 heads; ICLR-28). Block L1. Compute:
9 cells (3 seeds x plain/halfvar/poolvar), 18 (pass A) or 34 (pass B) A100-minutes each.

## Question

When the copy heads are forced to attend to the earlier occurrence, is the WHOLE identifier repaired (not only its first token), what kinds of first-token errors does renaming cause, and does the copy heads' attention before any intervention predict correctness?

## Hypothesis

Redirecting the copy heads repairs the whole name in most cases, because the failure is the choice of the
first token; and correct predictions go with more attention to the earlier occurrence.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339, via `runs/` (asset `m158_runs`).
- Script: our `runs/analysis/code/ablation45_passA.py` (built on the student's add_force45.py /
  add_meanablate45.py, imported unchanged), one cell per (seed, arm), unchanged through codelab.legacy on a
  private mirror of runs/<seed run>; then the original `analyze_passA.py` and `summarize_passA.py`.
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128, transformers 5.5.4),
  PYTHONHASHSEED=0, PYTHONPATH empty (as code/queue.sh).** Items: split B of add_mech45's item set under
  Python 3.12 (1,513 functions, 9,548 occurrences).
- analyze_passA.py reads the stored add_force45 outputs (runs/, runs_rescore/) for its gate (gate_force45.csv), read only.

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv` (every per-cell JSON and npz equal to
  `runs/analysis/passA/`; model path, run dir and minutes ignored) and `check_against_paper.csv`
  (e4/e5/e6 summaries and per-seed CSVs, gate_force45.csv, SUMMARY_passA.md byte-identical to `runs/analysis/passA_results/`, the files behind the printed values).

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm plain      # GPUs 2-7
    $PY experiment.py --summarize

Smoke: `$PY experiment.py --smoke --seed 1337 --arm plain` (40 functions).

## Results

12 Dec 2026: R0 exact: 18/18 per-cell outputs (9 JSON, 9 npz) and 8/8 summary files identical to the stored ones.
