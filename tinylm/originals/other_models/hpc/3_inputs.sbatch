#!/bin/bash
#SBATCH --job-name=om-inputs
#SBATCH --output=om-inputs-%j.out
#SBATCH --error=om-inputs-%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
# Inputs of the experiments: evaluation corpus, training names (lexicon) and the
# ClozeTest cache, in the order they need each other. Downloads ClozeTest. No GPU.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"

if [ ! -f "$CORPUS/real6_corpus.json" ]; then
    "${CLI[@]}" experiment prepare --out "$CORPUS" --n 2000
fi
if [ ! -f "$LEXICON/audit.json" ]; then
    "${CLI[@]}" experiment lexicon --input "$DATA" --output "$LEXICON" \
        --packed "$PACKED" --audit-corpus "$CORPUS"
fi
if [ ! -f "$CORPUS/cloze_all_items_n3000.json" ]; then
    "${CLI[@]}" experiment prepare --out "$CORPUS" --n 2000 --cloze 3000 \
        --lexicon "$LEXICON"
fi
