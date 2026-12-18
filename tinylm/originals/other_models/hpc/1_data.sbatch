#!/bin/bash
#SBATCH --job-name=om-data
#SBATCH --output=om-data-%j.out
#SBATCH --error=om-data-%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
# Download and prepare CodeParrot-clean, then tokenize it once for packed training.
# Needs internet access. No GPU. A finished step is skipped when the job is rerun.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"

if [ ! -f "$DATA.manifest.json" ]; then
    "${CLI[@]}" prepare --dataset codeparrot --run "$DATA_RUN" --workers "$CPUS"
fi
if [ ! -f "$PACKED/manifest.json" ]; then
    rm -rf "$PACKED"
    "${CLI[@]}" pack --data "$DATA" --run "$PACKED" --workers "$CPUS"
fi
echo "Data ready: $(du -sh "$DATA" | cut -f1) of JSONL, $(du -sh "$PACKED" | cut -f1) packed"
