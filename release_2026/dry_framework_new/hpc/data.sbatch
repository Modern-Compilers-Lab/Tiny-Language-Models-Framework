#!/bin/bash
#SBATCH -J tt-data
#SBATCH -o /home/zs3741/om_aux/tt/logs/tt-data-%j.out
#SBATCH -t 1-12:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --mem=200G
# Step 1 of run_all.sh at the paper's sizes: 24M training snippets named at every diversity in
# PCTS, the 1024-snippet test sets, the 10240-snippet paired evaluation pool, and 24 token
# shards of 1M snippets per diversity. CPU only; it runs under the GPU partition's QOS without
# a GPU because the shared CPU allowance of the default account is usually full.
source "$HOME/Tiny-Language-Models-Framework/release_2026/dry_framework_new/hpc/common.sh"
export NPROC_CPU="${SLURM_CPUS_PER_TASK:-64}"
echo "WORK=$WORK PCTS=$PCTS NUM_TRAIN=${NUM_TRAIN:-24000000} NUM_SHARDS=${NUM_SHARDS:-24}"
bash run_all.sh data
df -h "$WORK" | tail -1
du -sh "$DATA_DIR"
