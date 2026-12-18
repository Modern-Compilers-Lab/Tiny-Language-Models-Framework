# 158M StarCoder: the small-pool control (poolvar)

Status: done (12 Dec 2026; R0: 27/27 raw outputs, 3/3 curves_4tasks.csv and
poolvar_numbers.md identical to the stored ones). Papers: the ICLR paper, App D.7 /
Fig 16 (ICLR-17: halfvar - poolvar retention at N = 8 = +.225 / +.106 / +.049 for identifier
reproduction, misuse localization, cloze); TinyLM App poolvar fig:poolvar (TL-S6, with the
2,160-document certification). Block L1. Compute: 18 cells x 5-25 A100-minutes.

## Question

Does halfvar's robustness come from name DIVERSITY, or from renaming as such? poolvar renames
the same variables with the same random draws as halfvar, but takes the new names from a small
reused pool (1,024 names, 256 per length 5-8), so the model can memorise them.

## Hypothesis

poolvar keeps much less of halfvar's retention gain: halfvar - poolvar retention at N = 8 is
positive on identifier reproduction and misuse localization.

## How the experiment works

- Models: snap100 of plain/halfvar/poolvar, seeds 1337-1339, via `runs_rescore/` (the poolvar run
  that wrote `poolvar_results/`; asset `m158_runs_rescore`); training data certification from
  `pooldata/` (asset `m158_pooldata`).
- Cells: the original `add_4tasks.py` workers (poolvar package), per (seed, arm, group): group
  "curves" (retrieval, identifier reproduction -> raw_4tasks) and "both" (misuse localization,
  cloze -> raw_vmloc, raw_cloze), unchanged through codelab.legacy on a private mirror.
- summarize: `add_4tasks.py --plot-only` per seed (curves_4tasks.csv) and `poolvar.py compare`
  over a mirror with this question's outputs plus those of `m158_mech45`, `m158_mean_ablation` and
  `m158_forced_attention` (their raw JSONs and rebuilt tables).
- **Environment = the printed one: meanabl45_env (Python 3.12, torch 2.11.0+cu128,
  transformers 5.5.4); item set 1,530 functions (Python 3.12).** Source trap: the "this run"
  column of poolvar_numbers.md is this Python 3.12 rescore; it does NOT reproduce Table 4 (Python
  3.10, 1,998 functions). The paper acknowledges the smaller item set ("slightly fewer test items").

## How the results answer the question

- Confirmed if halfvar - poolvar retention at N = 8 is positive for identifier reproduction and
  misuse localization in every seed.
- Reproduction rule R0: `check_against_stored.csv` (raw outputs equal, run path and provenance
  time ignored) and `check_against_paper.csv` (curves_4tasks.csv per seed and
  poolvar_numbers.md identical to `runs_rescore/*/results/` and `poolvar_results/`).

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --seed 1337 --arm poolvar --group curves   # GPUs 2-7
    $PY experiment.py --all
    $PY experiment.py --summarize     # after m158_mech45, m158_mean_ablation, m158_forced_attention

## Results

12 Dec 2026: R0 exact (see Status). The printed +.225 / +.106 / +.049 are in poolvar_numbers.md.
