#!/bin/bash
#SBATCH -J om-slots-data
#SBATCH -o om-slots-data-%j.out
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem=64G
# Training set with reference tokens: the local variables of every CodeParrot document
# replaced by reference tokens (experiments/robustness_to_variable_renaming/slots.py), half of
# them (MODE=slots) or all (MODE=slotsall), then tokenized once for packed training with the
# tokenizer that has those tokens. No GPU. Set at submission:
#   MODE   slots or slotsall
# Writes <datasets>/codeparrot-<MODE>/ and, once, <datasets>/tokenizer-slots/. Rerunning skips
# what is finished.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
MODE="${MODE:?set MODE to slots or slotsall}"
SET="$(location datasets)/codeparrot-$MODE"
TOKENIZER="$(location datasets)/tokenizer-slots"
EXPERIMENT=tinylm/originals/other_models/experiments/robustness_to_variable_renaming

if [ ! -f "$TOKENIZER/tokenizer.json" ]; then
    # Written to a private folder first: two jobs may start together.
    python -c "
import sys
sys.path.insert(0, '$EXPERIMENT')
import slots
slots.tokenizer_with_slots('bigcode/tiny_starcoder_py', '$TOKENIZER.$SLURM_JOB_ID')
"
    mv -n "$TOKENIZER.$SLURM_JOB_ID" "$TOKENIZER" 2>/dev/null || rm -rf "$TOKENIZER.$SLURM_JOB_ID"
fi
if [ ! -f "$SET/data/codeparrot.jsonl.manifest.json" ]; then
    mkdir -p "$SET/data"
    "${CLI[@]}" experiment transform --input "$DATA" --output "$SET/data/codeparrot.jsonl" \
        --mode "$MODE" --seed 2 --workers "$CPUS"
fi
if [ ! -f "$SET/packed/manifest.json" ]; then
    if [ -e "$SET/packed" ]; then
        echo "$SET/packed exists without a manifest; not overwriting" >&2
        exit 1
    fi
    "${CLI[@]}" pack --data "$SET/data/codeparrot.jsonl" --run "$SET/packed" --workers "$CPUS" \
        --tokenizer "$TOKENIZER"
fi
echo "Ready: $SET"
