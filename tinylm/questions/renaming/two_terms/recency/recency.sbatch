#!/bin/bash
#SBATCH -J om-recency
#SBATCH -o logs/om-recency-%A_%a.out
#SBATCH -t 05:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=48G
#SBATCH --array=0-4
# The recency test (recency_move.py): the last-use lines of a and b moved next to each other, in
# both orders, every model of the summary. Task 0: the 13 trained models; tasks 1-4: the published
# ones. Each model writes <OUT>/<name>/recency.json and is skipped when that file exists.
# Submit from the repository root.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv

OUT="${OUT:-/scratch/$USER/om_runs/recency}"
CORPUS=/scratch/$USER/om_runs/experiments/starcoder-codeparrot-lr3e-4/corpus
MODELS=/scratch/$USER/om_runs/models
PUBLIC=/scratch/$USER/om_runs/public
LIMIT="${LIMIT:-2000}"
# PLACEBO=1: the control (two adjacent statements holding neither a nor b swapped), written to
# <OUT>/<name>/recency_placebo.json.
if [ "${PLACEBO:-0}" = 1 ]; then STEM=recency_placebo; FLAG=--placebo; PER="${PER:-1000}"
else STEM=recency; FLAG=; PER="${PER:-4}"; fi

# name|model directory|batch|extra options
TRAINED=(
    "starcoder-codeparrot-lr3e-4-s1|$MODELS/starcoder-codeparrot-lr3e-4-s1/model|32|"
    "starcoder-codeparrot-lr3e-4|$MODELS/starcoder-codeparrot-lr3e-4/model|32|"
    "starcoder-codeparrot-lr3e-4-s3|$MODELS/starcoder-codeparrot-lr3e-4-s3/model|32|"
    "starcoder-codeparrot-lr3e-4-s4|$MODELS/starcoder-codeparrot-lr3e-4-s4/model|32|"
    "starcoder-codeparrot-halfvar-s2|$MODELS/starcoder-codeparrot-halfvar-s2/model|32|"
    "starcoder-codeparrot-halfvar-s3|$MODELS/starcoder-codeparrot-halfvar-s3/model|32|"
    "starcoder-codeparrot-halfvar-s4|$MODELS/starcoder-codeparrot-halfvar-s4/model|32|"
    "llama-codeparrot-lr3e-4-s2|$MODELS/llama-codeparrot-lr3e-4-s2/model|32|"
    "llama-codeparrot-lr3e-4-s3|$MODELS/llama-codeparrot-lr3e-4-s3/model|32|"
    "llama-codeparrot-lr3e-4-halfvar-s2|$MODELS/llama-codeparrot-lr3e-4-halfvar-s2/model|32|"
    "llama-codeparrot-lr3e-4-halfvar-s3|$MODELS/llama-codeparrot-lr3e-4-halfvar-s3/model|32|"
    "starcoder-w320-codeparrot-lr3e-4-s2|$MODELS/starcoder-w320-codeparrot-lr3e-4-s2/model|32|"
    "starcoder-w320-codeparrot-lr3e-4-halfvar-s2|$MODELS/starcoder-w320-codeparrot-lr3e-4-halfvar-s2/model|32|"
)
case "$SLURM_ARRAY_TASK_ID" in
    0) RUNS=("${TRAINED[@]}") ;;
    1) RUNS=("public-tiny_starcoder_py|$PUBLIC/tiny_starcoder_py|32|"
             "public-qwen-0.5b|$PUBLIC/Qwen2.5-Coder-0.5B|32|"
             "public-deepseek-1.3b|$PUBLIC/deepseek-coder-1.3b-base|16|--bos"
             "public-qwen-1.5b|$PUBLIC/Qwen2.5-Coder-1.5B|16|") ;;
    2) RUNS=("public-qwen-3b|$PUBLIC/Qwen2.5-Coder-3B|16|") ;;
    3) RUNS=("public-codellama-7b|$PUBLIC/CodeLlama-7b-hf|16|--bos") ;;
    4) RUNS=("public-qwen-7b|$PUBLIC/Qwen2.5-Coder-7B|16|") ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac

for entry in "${RUNS[@]}"; do
    IFS='|' read -r name model batch extra <<<"$entry"
    if [ -f "$OUT/$name/$STEM.json" ]; then
        echo "$name already finished"
        continue
    fi
    echo "START $name $(date)"
    # shellcheck disable=SC2086
    REPO="$PWD" python -u "$PWD/tinylm/questions/renaming/two_terms/recency/recency_move.py" --corpus "$CORPUS" --model "$model" \
        --out "$OUT/$name" --limit "$LIMIT" --per-function "$PER" --batch "$batch" --device cuda $extra $FLAG
    echo "END $name $(date)"
done
