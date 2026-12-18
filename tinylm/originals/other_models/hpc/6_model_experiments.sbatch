#!/bin/bash
#SBATCH -J om-model-exp
#SBATCH -o om-model-exp-%A_%a.out
#SBATCH -t 03:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=24G
#SBATCH --array=0-9
# Analyses of one trained model, of any architecture, with unseen names: the pointer
# experiment (task 0), five entries of the paper suite (tasks 1 to 5), the pointer probe
# (task 6), the four namings and the name-structure conflict (task 7) and the heads at the
# second token of a name (task 8), the alias wrapper (task 9) and the routes, structure and name
# terms of the choice of a variable (task 10). Corpus and lexicon are those of the lr 3e-4 baseline (same
# evaluation functions, same tokenizer). Set at submission:
#   MODEL   folder name under <models> (or CHECKPOINT=<path> to a model or checkpoint folder)
#   LABEL   output folder name under <experiments> (default MODEL)
#   ARM, SEED   recorded with the results (default plain, 2)
#   EXTRA   more options for every run, for example "--limit 60" for a short check
# Rerunning the array skips what has finished.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv

ENTRIES=(pointer fig7a mean force firsterror idrep probe conflict continuation alias routes)
ENTRY="${ENTRY:-${ENTRIES[$SLURM_ARRAY_TASK_ID]}}"
BASE="$(location experiments)/starcoder-codeparrot-lr3e-4"
if [ -n "${CHECKPOINT:-}" ]; then
    SOURCE="$CHECKPOINT"
    LABEL="${LABEL:?set LABEL with CHECKPOINT}"
else
    MODEL="${MODEL:?set MODEL to a folder under <models>}"
    SOURCE="$(location models)/$MODEL/model"
    LABEL="${LABEL:-$MODEL}"
fi
OUT="${OUTROOT:-$(location experiments)}/$LABEL"
COMMON=(--config "$PAPER" --model "$SOURCE" --corpus "$BASE/corpus" --lexicon "$BASE/lexicon"
    --device cuda --arm "${ARM:-plain}" --training-seed "${SEED:-2}")
read -r -a MORE <<<"${EXTRA:-}"
COMMON+=("${MORE[@]}")
echo "Entry $ENTRY on $SOURCE -> $OUT"

if [ -z "$ENTRY" ]; then
    echo "ERROR: no entry for array task ${SLURM_ARRAY_TASK_ID:-}" >&2
    exit 1
fi
if [ "$ENTRY" = pointer ] || [ "$ENTRY" = probe ] || [ "$ENTRY" = conflict ] ||
    [ "$ENTRY" = continuation ] || [ "$ENTRY" = alias ] || [ "$ENTRY" = routes ]; then
    MODULE="$ENTRY"
    [ "$ENTRY" = probe ] && MODULE=pointerprobe
    RUN="$OUT/$ENTRY"
    if [ -f "$RUN/results/$MODULE.json" ]; then
        echo "$RUN already finished"
        exit 0
    fi
    RESUME=()
    [ -f "$RUN/config.json" ] && RESUME=(--resume)
    "${CLI[@]}" experiment mechanistic "${COMMON[@]}" --experiments "$MODULE" \
        --run "$RUN" "${RESUME[@]}"
    exit 0
fi
case "$ENTRY" in
    idrep) DONE="$OUT/suite/$ENTRY/results/tasks_$ENTRY.json" ;;
    *) DONE="$OUT/suite/$ENTRY/results/metrics.json" ;;
esac
if [ -f "$DONE" ]; then
    echo "$ENTRY already finished"
    exit 0
fi
RESUME=()
[ -f "$OUT/suite/$ENTRY/config.json" ] && RESUME=(--resume)
"${CLI[@]}" experiment suite "${COMMON[@]}" --entries "$ENTRY" --run "$OUT/suite" "${RESUME[@]}"
