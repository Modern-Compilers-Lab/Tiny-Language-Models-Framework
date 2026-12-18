# Pretrained code models, zero-shot: Table 4 tasks and copy-head analyses

Status: done (12-13 Dec 2026; R0: 15/15 output files identical to runs/analysis/qwen/; Table 11
rebuilt: 26/26 printed items identical).
Paper: the ICLR paper, Sec 4.5 (pretrained-model paragraph) and App F.1 Table 11 (ICLR-30).
Block L3. Compute: 6 jobs, 20-90 A100-minutes each.

## Question

Do pretrained code models (Qwen2.5-Coder-0.5B / 1.5B, StarCoder2-3B), never trained on renamed code,
lose accuracy on identifier reproduction, misuse localization and cloze as more variables are renamed,
and do they have copy heads like the 158M models?

## Hypothesis

All three lose accuracy as N grows on identifier reproduction and misuse localization; copy heads
exist (high copy score in a few heads, forced attention and ablation move accuracy).

## How the experiment works

- Models: the Hugging Face checkpoints, read from the offline cache (`HF_HUB_OFFLINE=1`), no training.
- Evaluations (shared helper `../legacy_qwen.py`), unchanged through codelab.legacy, Python 3.10 /
  torch 2.5.1 (py310_env), PYTHONHASHSEED=0, with the arguments of the 7 Nov launch (`runs/analysis/code/run_partA.sh`):
  - kind t4: `table4_items.py --vmloc-batch B` (Table 4 tasks with the student's decmech; bf16 on CUDA);
  - kind mech: `qwen_mech.py` (copy score, forced attention, mean ablation, first-token taxonomy).
- Arguments that must match the stored runs (traps found while reproducing):
  - `--vmloc-batch` 32 for qwen05 and sc2_3b, 16 for qwen15, as launched on 7 Nov (`run_partA.sh` command
    lines, 7 Nov 14:27 UTC). In bf16 any other batch size changes 4-20 of the 1,600
    misuse-localization items (default 128: 8-20; 32 for qwen15: 4-13).
  - qwen15 and sc2_3b mech: `--skip-mean`. Their stored `mean_curve` is empty; only qwen05 has one.
  - sc2_3b mech: `--dtype float32`, as stored (the Qwen mech runs use the script default).
- GPU index in gpu.json (GPUs 2-7).

## How the results answer the question

- Reproduction rule R0: `check_against_stored.csv`: every output (JSON, npz, cloze items) equal to
  `runs/analysis/qwen/<model>_{t4,mech}.*` (model path, minutes, timestamps ignored).
- Printed values (`check_against_paper.csv`, item / source file:line / printed / computed / full precision):
  ROUND2_extras.md:86-119 (= App F.1 Table 11 and the paragraph around it), rebuilt by `table11_rows()`,
  a port of our earlier 7-9 Nov ad hoc computations (no script was saved): accuracy N=0 -> N=8 with retention, first-token share of renaming-induced errors, copy score,
  Qwen 0.5B mean-ablation curve, forced attention, whole-identifier repair, error types.
  - "end-of-name errors <= 0.1 %" holds at the printed precision only: StarCoder2-3B has 2/1,586 = 0.13 %.

## How to run it

    source codelab_work/l5_env.sh
    CUDA_VISIBLE_DEVICES=2 $PY experiment.py --model qwen05 --kind t4
    $PY experiment.py --summarize

Smoke (identifier reproduction only / 40 items): `$PY experiment.py --smoke --model qwen05 --kind t4`.

## Results

12 Dec 2026: 6 jobs (4 rerun after the two argument traps above), 15/15 output files identical to the
stored ones (`check_against_stored.csv`, summary run 2026-12-12_182311).
13 Dec 2026 (summary run 2026-12-13_072208): Table 11, 26/26 printed items identical.
