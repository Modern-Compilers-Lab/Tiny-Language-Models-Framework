#!/bin/bash
#SBATCH -J om-gate
#SBATCH -o om-gate-%j.out
#SBATCH -t 04:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=48G
# How much a published model expects the names of the code
# (experiments/robustness_to_variable_renaming/gate.py), on the functions and items of
# crosslang.py. Set at submission:
#   MODEL   folder name under <models> (or CHECKPOINT=<path> to a model folder, with LABEL)
#   LABEL   output folder name under <experiments> (default MODEL)
#   EXTRA   more options of gate.py, for example "--bos --languages python"
# Writes <experiments>/<LABEL>/gate/gate.json.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ -n "${CHECKPOINT:-}" ]; then
    SOURCE="$CHECKPOINT"
    LABEL="${LABEL:?set LABEL with CHECKPOINT}"
else
    MODEL="${MODEL:?set MODEL to a folder under <models>}"
    SOURCE="$(location models)/$MODEL/model"
    LABEL="${LABEL:-$MODEL}"
fi
OUT="$(location experiments)/$LABEL/gate"
if [ -f "$OUT/gate.json" ]; then
    echo "$OUT already finished"
    exit 0
fi
read -r -a MORE <<<"${EXTRA:-}"
python -u tinylm/originals/other_models/experiments/robustness_to_variable_renaming/gate.py \
    --model "$SOURCE" --data-dir "$(location datasets)/multilang/test" --out "$OUT" "${MORE[@]}"
