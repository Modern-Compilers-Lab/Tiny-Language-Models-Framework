#!/bin/bash
#SBATCH -J om-names-data
#SBATCH -o om-names-data-%j.out
#SBATCH -t 04:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
# The training corpora of the name conditions (experiments/.../augment.py): the first ROWS
# documents of CodeParrot with half of the locals of every function renamed, the same locals in
# every condition, only the new names differing; then packed for training. CPU work only; it
# runs in the GPU partition without a GPU, because the compute partition shares one CPU
# allowance with every user of the default account and was full for days. Set:
#   MODES    conditions, separated by spaces (default: plain random exchange familiar)
#   ROWS     documents (default 400000)
#   WORKERS  processes per condition (default 4)
# Output: <datasets>/codeparrot-names-<mode>/{data/codeparrot.jsonl,packed}; train on it with
# 5_train_variant.sbatch ARM=names-<mode>. A finished corpus is skipped.

source "${SLURM_SUBMIT_DIR:-$PWD}/tinylm/originals/other_models/hpc/common.sh"

MODES="${MODES:-plain random exchange familiar}"
ROWS="${ROWS:-400000}"
WORKERS="${WORKERS:-4}"
LEX="$(location experiments)/starcoder-codeparrot-lr3e-4/lexicon"

build() {
    local mode=$1
    local set="$(location datasets)/codeparrot-names-$mode"
    local out="$set/data/codeparrot.jsonl"
    if [ ! -f "$out.manifest.json" ]; then
        python -u tinylm/originals/other_models/experiments/robustness_to_variable_renaming/augment.py \
            --input "$DATA" --output "$out" --mode "$mode" --rows "$ROWS" --seed 2 --lexicon "$LEX" \
            --workers "$WORKERS" > "$set.log" 2>&1 || { echo "FAILED: $mode (see $set.log)"; return 1; }
    fi
    if [ ! -f "$set/packed/manifest.json" ]; then
        rm -rf "$set/packed"
        "${CLI[@]}" pack --data "$out" --run "$set/packed" --workers "$WORKERS" >> "$set.log" 2>&1 ||
            { echo "FAILED: pack $mode (see $set.log)"; return 1; }
    fi
    echo "Condition $mode ready: $(du -sh "$out" | cut -f1) of JSONL, $(du -sh "$set/packed" | cut -f1) packed"
}

mkdir -p "$(location datasets)"
pids=()
for mode in $MODES; do
    mkdir -p "$(location datasets)/codeparrot-names-$mode/data"
    build "$mode" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
