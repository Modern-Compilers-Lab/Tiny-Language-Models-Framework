#!/bin/bash
# Which weights have to change for a model to cope with renamed variables?
# Continues a trained baseline for 1500 steps on the high-diversity data (lr 1e-4, recipe
# configs/finetune-renamed.json) while training only one part of it, then runs the pointer
# experiment on each result. One training job and one analysis job per part.
#   BASE   model folder under <models> to start from (default starcoder-codeparrot-lr3e-4)
#   PARTS  space-separated list; a part is "all" or parts joined by "+"
#          (default: qk, everything but qk, all, ov, embeddings+norms, mlp)
#   LOGS   folder for the job outputs (default: the current folder)
#   TAG    suffix of the result folders, for a second starting model (for example s3)
#   RECIPE recipe in configs/ without ".json" (default finetune-renamed; a Llama start
#          needs finetune-renamed-llama)
# Run from the repository root.
set -euo pipefail
H=tinylm/originals/other_models/hpc
BASE="${BASE:-starcoder-codeparrot-lr3e-4}"
PARTS="${PARTS:-qk ov+mlp+embeddings+norms all ov embeddings+norms mlp}"
LOGS="${LOGS:-$PWD}"
MODELS="$(python -c "import sys; sys.path.insert(0, 'tinylm/originals'); from other_models.runtime import output_path; print(output_path('models'))")"

for part in $PARTS; do
    label="ft-renamed-${part//+/-}"
    [ "$part" = ov+mlp+embeddings+norms ] && label=ft-renamed-not-qk
    label="$label${TAG:+-$TAG}"
    extra="--pretrained $MODELS/$BASE/model"
    [ "$part" != all ] && extra="$extra --train-only $part"
    train=$(VARIANT="${RECIPE:-finetune-renamed}" ARM=halfvar SEED=2 EXTRA="$extra" OUT="$MODELS/$label" \
        sbatch --parsable -t 02:00:00 -J "om-$label" -o "$LOGS/$label-train-%j.out" \
        --export=ALL "$H/5_train_variant.sbatch")
    analysis=$(MODEL="$label" ARM="$label" SEED=2 EXTRA="--batch 48" \
        sbatch --parsable --array=0 -t 01:30:00 -J "om-$label-ptr" \
        -o "$LOGS/$label-pointer-%A.out" --dependency=afterok:"$train" --export=ALL \
        "$H/6_model_experiments.sbatch")
    echo "$label: train $train, pointer $analysis"
done
