# Nesting depth: does training on deeper programs generalise deeper still?

Status: retrained with two seeds of each alpha model; logs scored on the original machine. Papers: TinyLM paper,
Sec. q2b (exact match in text: 4% on D6 and 0% on D7-D9 for alpha.1; 1.66% on D7 and 0% on
D8/D9 for alpha.2; ID above 99%) and tab:depth_exp_soft_acc_alpha (soft match 64.45 / 58.69 /
46.58 / 50.39 for alpha.1.20 on D6-D9; 63.57 / 61.82 / 55.08 for alpha.2.20 on D7-D9);
App. ap:q2b_extended tab:depth_expp (beta: 61.13 / 49.71 / 45.02 / 37.01 and 65.53 / 54.88 /
52.64; caption ID 92.68% and 94.82%). Inventory ids TL-O4, TL-O5. Compute: retrain,
4 models of 20M programs (1h30 alpha, 4h30 beta on 4 A100) plus about 4 x 1,024 greedy traces
each; stored, the scoring only.

## Question

Can a TinyTracer that saw programs nested up to depth 5 (or 6) trace programs nested 6 to 9
deep, or does nesting depth bound what it learns?

## Hypothesis

Exact match collapses beyond the training depth (a few % at one level deeper, 0% beyond), while
soft match (final state right) degrades gradually, staying around 40-65%.

## How the experiment works

- Training data: Ibrahim's RQ1 generators `alpha_1.X` (depth <= 5, up to 15 lines), `alpha_2.X`
  (depth <= 6), `beta_1.X`, `beta_2.X` (`codelab.data.tinypy.legacy` scripts alpha_1, ...), 20M
  programs, positional split.
- Test sets D6-D9: exactly that depth. His `alpha_D` / `beta_D` generator (max depth 10, 15 lines)
  was hand-edited and re-run once per depth (`max_actual_nesting_depth == k`), so it cannot run
  unchanged; CodeLab generates the same grammar natively (`alpha_d` / `beta_d` specs, keep programs
  whose deepest line has exactly k tabs). alpha_2 / beta_2 are not scored on D6 (paper).
- Models: TinyTracer 21M, seed 1, 10 checkpoints, best validation (his) / last (retrain).
- Measurement: hard (exact) and soft match (`definition="rq2"`; soft = final line right, trace
  not exact, as simple_arch.py / eval.py print it).
- Sources: `logs` (his eval logs under `ibrahim_logs/experiment_reboot`, exp3_*), `stored` (his
  exp3 checkpoints on his D sets; path patterns at the top of experiment.py, to confirm), `retrain`
  (seed 1; scored on the native D sets `D*` and on his D files `ibD*`), `retrain_s2`, `retrain_s3`
  (seeds 2 and 3, same data), `data` (CPU step: the retrain's 20M programs packed once,
  `tinylm_tracers.rq_data`; no seed in its key, so all three seeds reuse it).
  `trajectory`, `trajectory_s2`, `trajectory_s3`: every snapshot of that seed's finished retrain
  (read from the store, never trained here); `trajectory_his`: his checkpoint_0.10..1.00. Each
  scores ibD* and D* per checkpoint (trajectory.csv); `--summarize` adds trajectory_range.csv
  (min, max, last, mean of the last 3, in %). Why: D+1 accuracy swings by tens of points between
  checkpoints in his runs and ours (alpha_1 D6 hard 1.7-74.9 over his checkpoints, alpha_2 D7
  1.9-90.9), so a single checkpoint is one draw.

## How the results answer the question

- Confirmed if hard match is below 5% on every D set and soft match is between 30% and 70%,
  decreasing roughly with depth, while ID hard match is above 90%.
- Refuted if hard match on D(k+1) is close to ID accuracy.
- Reproduction: `logs` (R0, 2 decimals); `stored` (R0 when his D test files are used, R1 ±0.02
  with natively regenerated D sets); `retrain` (R2, one run, ±0.03; note that D sets regenerated
  natively differ in their programs).
- Printed numbers: `papers/tinylm/numbers_tinypy.csv`, rows tagged `tracing/nesting_depth`.

## How to run it

    python experiment.py --all --source logs                  # original machine
    python experiment.py --all --source stored --on lanes     # original machine
    python experiment.py --all --source retrain --on cluster  # 4 GPUs
    python experiment.py --model alpha_1 --source data        # CPU node first (hours), then:
    python experiment.py --model alpha_1 --source retrain_s2  # GPU job, trains only
    python experiment.py --model alpha_1 --source trajectory_s2  # after it: every snapshot
    python experiment.py --summarize            # depth_soft.csv, depth_hard.csv (%)

Smoke test (CPU, < 20 s): `python experiment.py --smoke --model alpha_2 --source retrain`.

## Results

Two retrained seeds of each alpha model, last checkpoint, exact match (%):

| model (deepest training program) | seed | ID | D6 | D7 | D8 | D9 |
|---|---|---|---|---|---|---|
| alpha.1 (depth 5) | 2 | 99.5 | 33.5 | 0 | 0 | 0 |
| | 3 | 99.5 | 0 | 0 | 0 | 0 |
| alpha.2 (depth 6) | 2 | 99.3 | - | 18.6 | 0 | 0 |
| | 3 | 99.6 | - | 27.3 | 0 | 0 |

Exact match on D7 over the ten checkpoints of one alpha.2 training run goes from 0.2 to 91.3 (seed 2) and from 0.2 to
82.9 (seed 3), while ID accuracy ends above 99%.

**Answer: partly confirmed.**
- Two or more levels beyond the training depth, the last checkpoint never produces an exact trace.
- One level beyond, the result is not stable: 0 to 33% at the last checkpoint and up to 91% earlier in training. The
  printed 4% and 1.66% are single points of this wide range and should not be read as a property of the model.
- Soft match does not fall steadily with depth: for alpha.2 it is higher on D8 than on D7.

Limits: the depth test sets were generated again, so their programs are not those of the printed table.

## Notes

- The table rows are labelled `.20` (20M programs), but the commented-out text (13-appendix:365)
  says beta_.1.12 / .2.12 (12M). `N_PROGRAMS` must be confirmed for beta from the logs.
- The depth convention (k = tabs of the deepest line) is assumed to be Ibrahim's
  `max_actual_nesting_depth`; check on one of his D files (`3Evaluations/alibi_DEEP` has D9/D10).
- The alpha_2 scheduler also evaluates D6; the paper omits it (kept out here).
- The beta captions' ID accuracies (92.68%, 94.82%) are read from the `ID` column.
