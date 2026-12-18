#!/bin/bash
#SBATCH -J om-crosslang
#SBATCH -o om-crosslang-%j.out
#SBATCH -t 06:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=48G
# Uses of local variables in several programming languages, under several namings and through
# the reference tokens (experiments/robustness_to_variable_renaming/crosslang.py), for a
# trained, adapted or published model. Set at submission:
#   MODEL   folder name under <models> (or CHECKPOINT=<path> to a model folder, with LABEL)
#   LABEL   output folder name under <experiments> (default MODEL)
#   EXTRA   more options of crosslang.py, for example "--bos --limit 200"
#   OUTNAME name of the result folder (default crosslang)
# Reads the functions of <datasets>/multilang/test and writes
# <experiments>/<LABEL>/<OUTNAME>/crosslang.json.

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
OUT="$(location experiments)/$LABEL/${OUTNAME:-crosslang}"
if [ -f "$OUT/crosslang.json" ]; then
    echo "$OUT already finished"
    exit 0
fi
read -r -a MORE <<<"${EXTRA:-}"
python -u tinylm/originals/other_models/experiments/robustness_to_variable_renaming/crosslang.py \
    --model "$SOURCE" --data-dir "$(location datasets)/multilang/test" --out "$OUT" "${MORE[@]}"
