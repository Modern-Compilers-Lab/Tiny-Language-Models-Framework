#!/bin/bash
#SBATCH -J om-multilang
#SBATCH -o om-multilang-%j.out
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
# Training files in several programming languages for the adaptation with reference tokens
# (experiments/robustness_to_variable_renaming/multidata.py). No GPU. The functions must have
# been exported first, on a node with network access:
#   python tinylm/originals/other_models/experiments/robustness_to_variable_renaming/multidata.py \
#       export --split train --languages python,javascript,java --out <datasets>/multilang/train
#   ... export --split test --limit 6000 --out <datasets>/multilang/test
# Set at submission:
#   LANGUAGES     languages of the training files (default python,javascript,java)
#   PER_LANGUAGE  functions per language (default 60000)
# Writes <datasets>/multilang/{plain,handles,random,mixed}.jsonl. Rerunning skips what is finished.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"
SET="$(location datasets)/multilang"
EXPERIMENT=tinylm/originals/other_models/experiments/robustness_to_variable_renaming
for ARM in plain handles random mixed; do
    if [ -f "$SET/$ARM.jsonl.manifest.json" ]; then
        echo "$ARM already built"
        continue
    fi
    python -u "$EXPERIMENT/multidata.py" build --input "$SET/train" \
        --languages "${LANGUAGES:-python,javascript,java}" --arm "$ARM" \
        --per-language "${PER_LANGUAGE:-60000}" --out "$SET/$ARM.jsonl"
done
