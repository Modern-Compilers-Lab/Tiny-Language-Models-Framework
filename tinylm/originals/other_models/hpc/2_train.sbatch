#!/bin/bash
#SBATCH -J om-train
#SBATCH -o om-train-%j.out
#SBATCH -e om-train-%j.err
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
# Train the 17.5M StarCoder on packed CodeParrot. Peak GPU memory is about 16 GiB at
# micro-batch 16, so any GPU with 24 GB or more works; host RAM peaks near 2 GiB.
# Ten minutes before the time limit the job requeues itself and resumes.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -f "$MODEL_RUN/results/training.json" ]; then
    echo "Training already finished: $MODEL_RUN"
    exit 0
fi
RESUME=()
if [ -f "$MODEL_RUN/config.json" ]; then
    RESUME=(--resume)
fi
"${CLI[@]}" train --config "$RECIPE" --data "$DATA" --packed "$PACKED" \
    --run "$MODEL_RUN" "${RESUME[@]}" &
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
