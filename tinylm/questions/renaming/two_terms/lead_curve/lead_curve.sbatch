#!/bin/bash
#SBATCH -J om-lead-curve
#SBATCH -o logs/om-lead-curve-%j.out
#SBATCH -t 01:00:00
#SBATCH -c 8
#SBATCH --mem=32G
# The per-pair analysis of answers2's stored pairs (lead_curve.py): numpy only, no model, no GPU.
source "${CONDA_ACTIVATE:?set CONDA_ACTIVATE to the conda activate script, e.g. <miniconda>/bin/activate}"
conda activate python3.11
cd "${SLURM_SUBMIT_DIR:-$PWD}"  # submit from this folder
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one process per model
echo "Host $(hostname), job ${SLURM_JOB_ID}, Python $(command -v python), $(date)"
python -u lead_curve.py
echo "done $(date)"
