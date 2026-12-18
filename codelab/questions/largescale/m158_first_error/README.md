# 158M StarCoder: where a renaming error first falls inside the renamed name

Status: done (12 Dec 2026; R0: 6/6 per-arm JSONs identical to the stored ones and the
regenerated pairedloc45_numbers.md byte-identical to the stored table). Paper: the ICLR paper,
Sec 4.5 + App E.2 (ICLR-18): among names right with the original names and wrong after
renaming, the first error falls on the first token in 89.6% (plain, "low diversity") and 96.9%
(halfvar, "high"); middle 9.7%; end 0.7%; split by name length in tokens. Block L1.
Compute: 6 x about 1 A100-minute.

## Question

When renaming breaks a name the model could reproduce, does the error start at the first token
of the new name (the model does not copy the name at all), or later inside it?

## Hypothesis

Almost always at the first token, for both arms; more so with high name diversity.

## How the experiment works

- Models: snap100 of plain and halfvar, seeds 1337-1339 (asset `m158_runs`: our run
  folders, whose ckpt/ link to the student's snapshots).
- Items and rule: the original `add_pairedloc45.py` (poolvar package, asset `m158_pkg`), which uses
  `add_mech45.py`'s items (every occurrence of a variable already seen earlier in the function,
  teacher-forced, renamed view of the whole function set) and its first-error rule; it follows
  each name through both versions (correct -> incorrect) and stratifies by the renamed name's
  token count (1, 2, 3, 4+). It also recomputes add_mech45's net decomposition.
- Run unchanged through `codelab.legacy` on a private mirror of the run directories (the script
  writes into <run_dir>/results/), one cell per seed, GPU index recorded in gpu.json.
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128,
  transformers 5.5.4, installed 24 Sep 2026, before the runs).** Under Python 3.12 the item set
  is 1,513 functions / 18,723 names; under Python 3.10 it would be 1,958-1,998 functions. The
  printed ICLR-18 numbers are the Python 3.12 ones (pairedloc45_numbers.md); do not mix them with
  the Python 3.10 Table 4 / Fig 7A item sets.
- Precision: the script's own (unchanged).

## How the results answer the question

- Confirmed if the first-token share of correct -> incorrect is above 0.85 for both arms.
- Reproduction rule R0: `check_against_stored.csv` (every per-arm JSON identical to
  `runs/s25_run*/results/pairedloc45/<arm>_snap100.json`) and `check_against_paper.csv` (the
  regenerated table identical to the stored `pairedloc45_numbers.md`, which holds the printed
  0.896 / 0.969 / 0.097 / 0.007).

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337      # GPUs 2-7 (0-1 hang on long jobs)
    $PY experiment.py --summarize                             # CPU: compare + rebuild the table

Smoke test (CPU, 40 functions): `$PY experiment.py --smoke --seed 1337`.

## Results

12 Dec 2026: correct -> incorrect, first token: plain 0.896 +- 0.058, halfvar 0.969 +- 0.011
(3 seeds); identical to the stored outputs.
