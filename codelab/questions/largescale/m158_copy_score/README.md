# 158M StarCoder: copy score of the first token (Fig 7A; Table 7)

Status: done (12 Dec 2026; R0: 9/9 raw outputs identical to the stored ones, and the rebuilt table byte-identical). Papers: the ICLR paper, Sec 4.5 Fig 7A
(ICLR-19: .191/.184 plain ID/OOD, .226/.276 halfvar, seed 1337) and App E.3 Table 7 (ICLR-23:
halfvar - plain OOD +.046 [-.055, +.148] over 3 seeds). Block L1.
Compute: 9 cells x about 28 A100-minutes.

## Question

Do the attention heads that copy an earlier occurrence of a name do so more strongly in the
high-diversity (halfvar) model, especially on renamed (OOD) code?

## Hypothesis

halfvar's highest copy score on the renamed view is above plain's in every seed.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339 (our py310 mirror
  `runs/analysis/mech45_py310/`, asset `m158_runs_py310mech`).
- Script: the STUDENT's `add_mech45.py` (`runs/analysis/mech45_student/code/`, asset
  `m158_student_mech_script`; not the poolvar-package copy, which differs), one worker per
  (seed, arm), unchanged through codelab.legacy, Python 3.10 / torch 2.5.1 (py310_env),
  S25_REPRO = the vendored repro, PYTHONHASHSEED=0.
- Copy score of a model = splitB.{id,ood}.highest_copy_score: heads ranked by copy score on half A
  of the renamed functions, the largest half-B score among the top 5.
- **Source trap:** `E4_fig7a/copy_score_per_seed.json` and `mech45_numbers.md` are Python 3.12
  rescores (1,513 functions; e.g. .1966) and do NOT give the printed values; the printed ones are
  the Python 3.10 run (1,958 functions, 13,327 queries per seed) in
  `E4_fig7a/copy_score_per_seed_py310.json`.

## How the results answer the question

- Confirmed if halfvar - plain on OOD is positive in all 3 seeds (Table 7 also reports the t(2)
  interval, which includes 0).
- Reproduction rule R0: `check_against_stored.csv` (each raw JSON equal to
  `mech45_py310/<run>/results/raw_mech45/<arm>_snap100.json`, run-specific fields dropped) and
  `check_against_paper.csv` (copy_id / copy_ood equal to copy_score_per_seed_py310.json);
  `paired.csv` = Table 7.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=5 $PY experiment.py --seed 1337 --arm plain     # GPUs 2-7
    $PY experiment.py --summarize

Smoke: `$PY experiment.py --smoke --seed 1337 --arm plain` (the script's own --smoke item set).

## Results

12 Dec 2026: R0 exact (see Status).
