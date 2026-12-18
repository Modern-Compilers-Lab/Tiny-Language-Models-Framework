#!/bin/bash
#SBATCH -J om-adapt
#SBATCH -o om-adapt-%j.out
#SBATCH -t 12:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=64G
# Adapt a trained or published model with low-rank adapters
# (experiments/robustness_to_variable_renaming/adapt.py). Set at submission:
#   SOURCE  model folder (a published model, or <models>/<name>/model)
#   ARM     handles (functions of several languages, half of the local variables replaced by
#           reference tokens with declared spellings; adds the tokens), random (the same
#           functions with random names, the comparison), mixed (one function in two from
#           each of the two), handles4 and random4 (handles and random with Go added), mixedpy and
#           randompy (mixed and random on Python functions only), matched and matchedpy (every
#           variable random or every one bare, in turn), matched3 and matched3py (the same with
#           every variable declared as a third treatment) or mplain (the same functions as
#           they are); on CodeParrot files:
#           slots, slotsall, halfvar or plain
#   LABEL   name of the result under <models>
#   EXTRA   more options of adapt.py, for example "--steps 3000 --micro-batch 2 --checkpointing"
# The adapted model is written to <models>/<LABEL>/model and can be analysed with
# 6_model_experiments.sbatch (MODEL=<LABEL>).

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv
SOURCE="${SOURCE:?set SOURCE to the model folder}"
ARM="${ARM:?set ARM to slots, slotsall, halfvar or plain}"
LABEL="${LABEL:?set LABEL}"
case "$ARM" in
    handles) FILE="$(location datasets)/multilang/handles.jsonl"; OPTION=(--slots) ;;
    random) FILE="$(location datasets)/multilang/random.jsonl"; OPTION=() ;;
    mixed) FILE="$(location datasets)/multilang/mixed.jsonl"; OPTION=(--slots) ;;
    handles4) FILE="$(location datasets)/multilang/handles4.jsonl"; OPTION=(--slots) ;;
    random4) FILE="$(location datasets)/multilang/random4.jsonl"; OPTION=() ;;
    mixedpy) FILE="$(location datasets)/multilang/mixedpy.jsonl"; OPTION=(--slots) ;;
    randompy) FILE="$(location datasets)/multilang/randompy.jsonl"; OPTION=() ;;
    matched) FILE="$(location datasets)/multilang/matched.jsonl"; OPTION=(--slots) ;;
    matchedpy) FILE="$(location datasets)/multilang/matchedpy.jsonl"; OPTION=(--slots) ;;
    matched3) FILE="$(location datasets)/multilang/matched3.jsonl"; OPTION=(--slots) ;;
    matched3py) FILE="$(location datasets)/multilang/matched3py.jsonl"; OPTION=(--slots) ;;
    mplain) FILE="$(location datasets)/multilang/plain.jsonl"; OPTION=() ;;
    plain) FILE="$(location datasets)/codeparrot/data/codeparrot.jsonl"; OPTION=() ;;
    halfvar) FILE="$(location datasets)/codeparrot-halfvar/data/codeparrot.jsonl"; OPTION=() ;;
    slots | slotsall) FILE="$(location datasets)/codeparrot-$ARM/data/codeparrot.jsonl"; OPTION=(--slots) ;;
    *) echo "ERROR: unknown ARM $ARM" >&2; exit 1 ;;
esac
RUN="$(location models)/$LABEL"
if [ -f "$RUN/results/training.json" ]; then
    echo "Already adapted: $RUN"
    exit 0
fi
read -r -a MORE <<<"${EXTRA:-}"
python -u tinylm/originals/other_models/experiments/robustness_to_variable_renaming/adapt.py \
    --model "$SOURCE" --data "$FILE" --out "$RUN" "${OPTION[@]}" "${MORE[@]}"
