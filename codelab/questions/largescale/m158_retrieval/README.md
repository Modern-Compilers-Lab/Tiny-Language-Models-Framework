# 158M StarCoder: Table 4 retrieval task

Status: done (13 Dec 2026; R0: 6/6 cells, retrieval and views_meta identical to
the stored JSONs; 30/30 per-seed rows equal curves_5tasks.csv, max |diff| 1.1e-16; 12/12 Table 4 rows PASS in the audit).
Paper: the ICLR paper, App D.4 Table 4, retrieval rows (ICLR-14: plain/halfvar accuracy at
N = 0, 1, 2, 4, 8 and the N = 8 counts 2727/5994, 4621/5994). Block L1. Compute: 6 cells (plain/halfvar x 3 seeds; poolvar is not in Table 4's Python 3.10 set and has no stored curves output), a few
A100-minutes each (the stored runs took about 40 s for retrieval plus completion).

## Question

At 158M parameters, does renaming N variables stop a function's representation from retrieving its own
original, and does halfvar training change that?

## Hypothesis

Retrieval stays near 1.0 at N = 1-2 and falls by N = 8, less for halfvar than for plain.

## How the experiment works

- Models: snap100 of the student's 158M runs `.../s25_run{,_s1338,_s1339}/ckpt/{plain,halfvar}/snap100`
  (asset `m158_ckpt_student`, read in place, never copied).
- Measurement: the student's `scale25_pkg/lib/eval_snapshot.py --tasks curves`, unchanged, through
  `codelab.legacy.run`: `decmech.curve_views` / `curve_retrieval` (and `curve_completion`, which the script
  runs in the same group; not used for Table 4).
- Settings of `scale25_pkg/04_eval.sh`: `--n 2000 --batch 16 --max-len 320`, `WHYSCALE_BLOCK=400` (curves),
  `PYTHONHASHSEED=0`, `S25_REPRO` = the vendored repro, `WHYSCALE_CACHE` = the student's eval corpus;
  Python 3.10 / torch 2.5.1 (py310_env), the environment of Table 4 (1,998 functions).
- GPU index in gpu.json (GPUs 2-7).

## How the results answer the question

- Reproduction rule R0 (`check_against_stored.csv`): the `retrieval` and `views_meta` parts of each cell's
  JSON equal the stored `<run>/results/raw/<arm>_snap100_curves.json` (timing fields ignored).
- `check_against_curves5tasks.csv`: accuracy and retention per (seed, arm, N) equal the student's
  `curves_5tasks.csv` (the table Table 4 was built from).
- Table 4 rows (`retrieval_summary.csv`): accuracy mean over 3 seeds; N = 8 retained / supported summed over
  seeds. These are the values the audit of `papers/iclr2027/numbers_realcode158m.csv` reads.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm plain
    $PY experiment.py --summarize

Smoke (200 functions): `$PY experiment.py --smoke --seed 1337 --arm plain`.

## Results

13 Dec 2026 (cells on GPUs 2-7, ~1 min each; summary run 2026-12-13_101743): 6/6 identical, 30/30 rows equal
curves_5tasks.csv; plain 1.000 / .993 / .960 / .726 / .455 (N=8 2727/5994), halfvar 1.000 / .998 / .987 / .911 /
.771 (N=8 4621/5994), as printed.
