# Qwen2.5-Coder-0.5B continued pre-training, plain vs renamed code, LR 1e-4

Status: done (12-13 Dec 2026; R0: 30/30 output files identical to runs/analysis/qwen/; Table 12 rebuilt:
45/45 Qwen contrast rows identical, 27/30 printed values identical and 3 equal up to the last printed digit;
head-analysis block 14/14 lines identical).
Paper: the ICLR paper, App F.2 Table 12 (ICLR-31: renamed-code CPT minus plain-code CPT at
N = 8: +.059 / +.060 / +.022) and the mechanistic follow-up
(first token +.070, copy score .468 vs .469). Block L3. Compute: 12 jobs,
20-50 A100-minutes each.

## Question

Does a short continued pre-training of a pretrained code model on code with renamed variables make it
more robust to renaming than the same training on unmodified code, and through the copy heads?

## Hypothesis

Renamed-code CPT gains several points at N = 8 on identifier reproduction and misuse localization at
no original-code cost; the mechanism (copy score, copy-head ablation) may not transfer.

## How the experiment works

- Models: the stored CPT runs `<store>/cpt_qwen/main_{plain,halfvar}_s{1337,1338,1339}`
  (asset `cpt_qwen_1e4`; 900M tokens, LR 1e-4, code/cpt_train.py), the base Qwen/Qwen2.5-Coder-0.5B in
  `largescale/pretrained_zero_shot`.
- Evaluations (shared helper `../legacy_qwen.py`), unchanged through codelab.legacy, Python 3.10 /
  torch 2.5.1 (py310_env), with the arguments of `runs/analysis/code/eval_dispatch.sh`:
  - kind t4: `table4_items.py --vmloc-batch 32` (Table 4 tasks, student's decmech; bf16 on CUDA);
  - kind mech: `qwen_mech.py --mean-ks 3,12` (copy score, forced attention, mean ablation, taxonomy;
    float32).
- GPU index in gpu.json (GPUs 2-7).

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv`: every output (JSON, npz, cloze items) equal to
  `runs/analysis/qwen/cpt_main_<arm>_s<seed>_{t4,mech}.*` (model path, minutes, timestamps ignored).
- Table 12 (`check_round2_against_stored.csv`): `runs/analysis/code/analyze_round2.py`, unchanged, run by
  `../round2_on_mirror.py` (which only points the script's constant RB at a mirror folder) on a mirror whose
  `qwen/` holds the outputs of this folder and of `largescale/pretrained_zero_shot` (base model). The
  "Qwen0.5B CPT ..." rows (3 contrasts x 3 tasks x 5 N = 45) must equal `round2_results/round2_table4_contrasts.csv`.
  - Out of scope: the script's 158M rows (seeds 1337-1342, fullvar, poolvar). The mirror's `table4_items/` and
    `table4_new/` are the stored folders; seeds 1340-1342 are not reproduced in CodeLab. Sharing the stored 158M
    inputs also keeps the script's single bootstrap stream (default_rng(0), 158M contrasts first) identical.
- Printed values (`check_against_paper.csv`, item / source file:line / printed / computed / full precision):
  ROUND2_extras.md:140-149 (Table 12, mean accuracies, control) and the mechanistic follow-up,
  rebuilt by our own earlier 8 Nov code (`reb6_lines()`, output `reb6_head_analysis.md`) and compared line
  by line with the block it wrote into runs/analysis/ROUND2_NOTES.md:125-138.
- Rounding cases (status "last digit"), each from the full-precision value in the table:
  - idrep N=0 upper bound +0.0014633 printed +.002: a double rounding (the script prints +0.0015);
  - misuse N=8 seed 1339 +0.0525 (= 84/1600) printed +.053: exact tie;
  - base misuse N=0 0.9675 (= 1548/1600) printed .967 here and .968 in section 2: exact tie.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --arm plain --seed 1337 --kind t4
    $PY experiment.py --summarize

## Results

12 Dec 2026: 12 jobs, 30/30 output files identical to the stored ones.
13 Dec 2026 (summary run 2026-12-13_072036): Table 12 45/45 rows identical; printed values 27 identical + 3
last-digit roundings (above); head-analysis follow-up 14/14 lines identical.
