#!/bin/bash
# Submit the whole pipeline. Each job waits for the jobs whose outputs it reads.
set -euo pipefail
cd "$(dirname "$0")/../../.."
H=tinylm/originals/other_models/hpc

data=$(sbatch --parsable "$H/1_data.sbatch")
train=$(sbatch --parsable --dependency=afterok:"$data" "$H/2_train.sbatch")
inputs=$(sbatch --parsable --dependency=afterok:"$data" "$H/3_inputs.sbatch")
experiments=$(sbatch --parsable --dependency=afterok:"$train":"$inputs" \
    "$H/4_experiments.sbatch")
echo "data $data, train $train, inputs $inputs, experiments $experiments"
