#!/bin/bash
#SBATCH -J om-exp
#SBATCH -o om-exp-%A_%a.out
#SBATCH -e om-exp-%A_%a.err
#SBATCH -t 12:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=24G
#SBATCH --array=0-10
# One task per experiment, each on its own GPU and in its own folder: the nine
# entries of the paper suite, then A3, A4 and ID-to-ID together ("further"), then
# QK1, QK2, QK3 and QK5 ("qk").
# The misuse scoring in bench peaks near 18 GiB of GPU memory: use 24 GB or more.
# Rerunning the array skips what has finished.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv

ENTRIES=(fig7a zero mean force firsterror idrep bench comp vm further qk)
ENTRY="${ENTRY:-${ENTRIES[$SLURM_ARRAY_TASK_ID]}}"
COMMON=(--config "$PAPER" --model "$MODEL_RUN/model" --corpus "$CORPUS"
    --lexicon "$LEXICON" --device cuda)
# EXTRA adds options to every run, for example EXTRA="--limit 30" for a short check.
read -r -a MORE <<<"${EXTRA:-}"
COMMON+=("${MORE[@]}")

if [ "$ENTRY" = further ] || [ "$ENTRY" = qk ]; then
    RUN="$EXP_ROOT/$ENTRY"
    MODULES=qkov,idswap,upstream
    [ "$ENTRY" = qk ] && MODULES=qkfail
    RESUME=()
    [ -f "$RUN/config.json" ] && RESUME=(--resume)
    "${CLI[@]}" experiment mechanistic "${COMMON[@]}" \
        --experiments "$MODULES" --run "$RUN" "${RESUME[@]}"
    exit 0
fi
case "$ENTRY" in
    idrep | bench) DONE="$EXP_ROOT/suite/$ENTRY/results/tasks_$ENTRY.json" ;;
    comp | vm) DONE="$EXP_ROOT/suite/$ENTRY/results/pilot_$ENTRY.json" ;;
    *) DONE="$EXP_ROOT/suite/$ENTRY/results/metrics.json" ;;
esac
if [ -f "$DONE" ]; then
    echo "$ENTRY already finished"
    exit 0
fi
RESUME=()
[ -f "$EXP_ROOT/suite/$ENTRY/config.json" ] && RESUME=(--resume)
"${CLI[@]}" experiment suite "${COMMON[@]}" --entries "$ENTRY" \
    --run "$EXP_ROOT/suite" "${RESUME[@]}"
