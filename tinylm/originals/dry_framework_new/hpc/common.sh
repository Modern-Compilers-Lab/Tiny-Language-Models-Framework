# Sourced by the Slurm scripts of this folder (written for one university cluster); not run.
# Code in ~/Tiny-Language-Models-Framework/tinylm/originals/dry_framework_new, outputs in $WORK (required:
# export WORK=<your output folder> before sbatch), job logs in logs/ of the folder sbatch is run from
# (#SBATCH -o; create it first). CONDA_ACTIVATE (required) is the conda activate script of the cluster.
set -eo pipefail
module purge 2>/dev/null || true
# torch.compile (Inductor, Triton) builds kernels with a C compiler; the nodes have none by default.
# gcc/9.2.0 is the module that builds Triton's helper here (13.2.0 runs in a container without its
# headers; 11.5.0 to 15.2.0 trip the system linker).
module load gcc/9.2.0
export CC="$(command -v gcc)"
# Slurm does not source ~/.bashrc, so activate conda explicitly.
source "${CONDA_ACTIVATE:?set CONDA_ACTIVATE to the conda activate script, e.g. <miniconda>/bin/activate}"
conda activate python3.11
REPRO="$HOME/Tiny-Language-Models-Framework/tinylm/originals/dry_framework_new"
cd "$REPRO"
export PYTHON=python PYTHONHASHSEED=0
# run_all.sh reads these from the environment through config.sh. Keep them plain strings:
# config.sh turns the lists into arrays, which a child process would not inherit.
export WORK="${WORK:?set WORK to the output folder}"
export DATA_DIR="${DATA_DIR:-$WORK/data}" RUNS_DIR="${RUNS_DIR:-$WORK/runs}"
export EVAL_DIR="${EVAL_DIR:-$WORK/eval}" RESULTS_DIR="${RESULTS_DIR:-$WORK/results}"
export LOG_DIR="${LOG_DIR:-$WORK/logs}"
# The diversities of the paper's Figure 2 (0.5% to 70%), the three paper seeds.
export PCTS="${PCTS:-0.5 1 10 20 40 70}"
export CURVE_PCTS="${CURVE_PCTS:-$PCTS}" TRAP_PCTS="${TRAP_PCTS:-$PCTS}"
export SEEDS="${SEEDS:-2345 97346 4089576}"
export DELETE_TRAIN_TXT="${DELETE_TRAIN_TXT:-1}"
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$EVAL_DIR" "$RESULTS_DIR" "$LOG_DIR"
