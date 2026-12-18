#!/bin/bash
#SBATCH -J om-variant-train
#SBATCH -o om-variant-train-%j.out
#SBATCH --open-mode=append
#SBATCH -t 12:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=24G
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
# One model variant trained with the lr 3e-4 recipe of the 17.5M StarCoder baseline; only
# the architecture, the width or the data differ. Set at submission:
#   VARIANT  recipe in configs/ without ".json": llama-codeparrot-lr3e-4,
#            starcoder-mha-codeparrot-lr3e-4, starcoder-w320-codeparrot-lr3e-4, ...
#   ARM      plain (default, original CodeParrot), halfvar (high name diversity), or slots /
#            slotsall (half / all of the local variables replaced by reference tokens)
#   SEED     training seed (default 2)
#   EXTRA    more options for the train command, for example "--steps 40" for a short check
#   OUT      model folder (default <models>/<VARIANT>[-halfvar]-s<SEED>)
# Requeues itself ten minutes before the time limit and resumes, as 2_train does.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv

VARIANT="${VARIANT:?set VARIANT to a recipe name}"
ARM="${ARM:-plain}"
SEED="${SEED:-2}"
RECIPE="tinylm/originals/other_models/configs/$VARIANT.json"
if [ ! -f "$RECIPE" ]; then
    echo "ERROR: no recipe $RECIPE" >&2
    exit 1
fi
TOKENIZER_OPTION=()
case "$ARM" in
    plain) SET="$(location datasets)/codeparrot"; SUFFIX="" ;;
    halfvar) SET="$(location datasets)/codeparrot-halfvar"; SUFFIX="-halfvar" ;;
    # Local variables replaced by reference tokens (8_slots_data.sbatch): half of them, or all.
    slots | slotsall)
        SET="$(location datasets)/codeparrot-$ARM"
        SUFFIX="-$ARM"
        TOKENIZER_OPTION=(--tokenizer "$(location datasets)/tokenizer-slots")
        ;;
    # The name conditions of 13_name_conditions.sbatch (names-plain, names-random,
    # names-exchange, names-familiar): the same documents and locals, other new names.
    names-plain | names-random | names-exchange | names-familiar)
        SET="$(location datasets)/codeparrot-$ARM"
        SUFFIX="-$ARM"
        ;;
    *) echo "ERROR: ARM must be plain, halfvar, slots, slotsall or names-<condition>" >&2; exit 1 ;;
esac
RUN="${OUT:-$(location models)/$VARIANT$SUFFIX-s$SEED}"
echo "Variant $VARIANT, arm $ARM, seed $SEED -> $RUN"

if [ -f "$RUN/results/training.json" ]; then
    echo "Training already finished: $RUN"
    exit 0
fi
RESUME=()
if [ -f "$RUN/config.json" ]; then
    RESUME=(--resume)
fi
read -r -a MORE <<<"${EXTRA:-}"
"${CLI[@]}" train --config "$RECIPE" --data "$SET/data/codeparrot.jsonl" --packed "$SET/packed" \
    --run "$RUN" --seed "$SEED" "${TOKENIZER_OPTION[@]}" "${MORE[@]}" "${RESUME[@]}" &
PID=$!
trap 'echo "Time limit close: requeue"; scontrol requeue "$SLURM_JOB_ID"' USR1
set +e
wait "$PID"
STATUS=$?
# wait returns early when the signal arrives; the requeue then stops this job.
if [ "$STATUS" -gt 128 ] && kill -0 "$PID" 2>/dev/null; then
    wait "$PID"
    STATUS=$?
fi
exit "$STATUS"
