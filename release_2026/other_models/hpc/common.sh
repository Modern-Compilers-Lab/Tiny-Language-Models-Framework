# Environment and folders shared by the jobs of this pipeline; sourced, not run.
# Output folders come from other_models/paths.json; edit that file to move them.
set -eo pipefail

# sbatch runs a copy of the job script, so the repository is where it was submitted.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO/release_2026/other_models/run.py" ]; then
    echo "ERROR: submit from the repository root (or set REPO); got $REPO" >&2
    exit 1
fi
cd "$REPO"

if [ -z "${SKIP_MODULES:-}" ]; then
    module purge
    # Slurm does not source ~/.bashrc, so activate conda explicitly.
    # CONDA_ACTIVATE: the conda activate script of the cluster (required unless SKIP_MODULES is set).
    source "${CONDA_ACTIVATE:?set CONDA_ACTIVATE to the conda activate script, e.g. <miniconda>/bin/activate}"
    conda activate python3.11
fi

python -c "import torch, transformers, pyarrow, huggingface_hub, ijson, tree_sitter_python" 2>/dev/null || {
    echo "Installing the other_models requirements..."
    pip install --user -r release_2026/other_models/requirements.txt
    pip cache purge
}

export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
CLI=(python -u release_2026/other_models/run.py)

location() {
    python -c "import sys; sys.path.insert(0, 'release_2026'); from other_models.runtime import output_path; print(output_path('$1'))"
}
NAME="${NAME:-starcoder-codeparrot}"
DATA_RUN="$(location datasets)/codeparrot"
DATA="$DATA_RUN/data/codeparrot.jsonl"
PACKED="$DATA_RUN/packed"
MODEL_RUN="$(location models)/$NAME"
EXP_ROOT="$(location experiments)/$NAME"
CORPUS="$EXP_ROOT/corpus"
LEXICON="$EXP_ROOT/lexicon"
RECIPE="${RECIPE:-release_2026/other_models/configs/starcoder-codeparrot.json}"
PAPER=release_2026/other_models/experiments/robustness_to_variable_renaming/paper.json
CPUS="${SLURM_CPUS_PER_TASK:-4}"
# Downloads of tokenizers and benchmarks go next to the data, not to the home directory.
export HF_HOME="${HF_HOME:-$(location datasets)/hf-cache}"

echo "Host $(hostname), job ${SLURM_JOB_ID:-local}, $CPUS CPUs, Python $(command -v python)"
echo "Data $DATA_RUN | model $MODEL_RUN | experiments $EXP_ROOT"
