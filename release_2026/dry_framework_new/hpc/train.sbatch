#!/bin/bash
#SBATCH -J tt-train
#SBATCH -o /home/zs3741/om_aux/tt/logs/tt-train-%j.out
#SBATCH -t 2-00:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=48G
# Train one tracing model (diversity PCT, seed SEED) with the paper's settings (App. A.8-A.9):
# 24 shards of 1M snippets, one epoch, global batch 512 x 512 tokens, AdamW (0.9, 0.95),
# weight decay 0.1, cosine 1e-3 -> 1e-4 with 10% warm-up, clip 1.0, bf16, torch.compile.
# The paper split the global batch over 4 GPUs; here one GPU takes it in ACCUM micro-batches
# (default 4 of 128 sequences), which gives the same gradient. A restarted job resumes from
# the last shard checkpoint. Set PCT and SEED at submission; SHARDS_LIMIT=1 for a short check.
source "$HOME/Tiny-Language-Models-Framework/release_2026/dry_framework_new/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv
PCT="${PCT:?set PCT}"
SEED="${SEED:?set SEED}"
OUT="${OUT:-$RUNS_DIR/run_stage1_pct${PCT}_seed${SEED}}"
LIMIT=()
[ -n "${SHARDS_LIMIT:-}" ] && LIMIT=(--num-shards "$SHARDS_LIMIT")
python -u 02_training/train_stage1.py --pct "$PCT" --data-dir "$DATA_DIR" --device-ids 0 \
    --base-seed "$SEED" --out-dir "$OUT" --skip-eval --grad-accum "${ACCUM:-4}" --resume "${LIMIT[@]}"
ls -la "$OUT/checkpoints" | tail -3
