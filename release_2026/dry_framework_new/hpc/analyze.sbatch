#!/bin/bash
#SBATCH -J tt-analyze
#SBATCH -o /home/zs3741/om_aux/tt/logs/%x-%j.out
#SBATCH -t 06:00:00
#SBATCH -p condo
#SBATCH -q c2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --mem=48G
# The analyses of one trained tracing model (PCT, SEED), each skipped when its output exists:
#   eval_final  greedy traces on rows 0..EVAL_END-1 of the paired pool (paper Sec. 4.2)
#   decisions   where each name is decided, at its first letter or at its end (05_xai/name_decisions.py)
#   trap        the memorisation trap (05_xai/memorisation_trap.py)
#   failures    where every failed trace first goes wrong, over every evaluated model (CPU, seconds)
source "$HOME/Tiny-Language-Models-Framework/release_2026/dry_framework_new/hpc/common.sh"
source config.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
PCT="${PCT:?set PCT}"
SEED="${SEED:?set SEED}"
CKPT="$RUNS_DIR/run_stage1_pct${PCT}_seed${SEED}/checkpoints/shard$(printf %03d $((NUM_SHARDS - 1))).pt"
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }
failed=()
for s in ${STEPS:-eval_final decisions trap failures}; do
    echo "=== $s $(date +%T)"
    case "$s" in
        eval_final)
            out="$EVAL_DIR/final/eval_pct${PCT}_seed${SEED}.csv"
            [ -f "$out" ] && { echo "done before"; continue; }
            python -u 03_evaluation/eval_checkpoint.py --pct "$PCT" --seed "$SEED" \
                --shard $((NUM_SHARDS - 1)) --runs-dir "$RUNS_DIR" --data-dir "$DATA_DIR" \
                --out-dir "$EVAL_DIR/final" --num-test "$NUM_TEST_EVAL" --start 0 \
                --end "$EVAL_END" || failed+=("$s") ;;
        decisions)
            out="$RESULTS_DIR/xai/decisions/decisions_pct${PCT}_seed${SEED}_summary.json"
            [ -f "$out" ] && { echo "done before"; continue; }
            python -u 05_xai/name_decisions.py --pct "$PCT" --seed "$SEED" --ckpt "$CKPT" \
                --data-dir "$DATA_DIR" --pool "$NUM_TEST_EVAL" --end "${DECISION_END:-2048}" \
                --out-dir "$RESULTS_DIR/xai/decisions" || failed+=("$s") ;;
        trap)
            python -u 05_xai/memorisation_trap.py --pct "$PCT" --seed "$SEED" --ckpt "$CKPT" \
                --data-dir "$DATA_DIR" --pool "$NUM_TEST_EVAL" --start "$TRAP_START" \
                --n-snippets "$N_TRAP_SNIPPETS" --draws "$TRAP_DRAWS" \
                --out-dir "$RESULTS_DIR/xai/trap" || failed+=("$s") ;;
        failures)
            python -u 04_behavioral/failure_analysis.py --csv "$EVAL_DIR/final/eval_pct*_seed*.csv" \
                --dump --out-dir "$RESULTS_DIR/failures" || failed+=("$s") ;;
        *) echo "unknown step $s"; failed+=("$s") ;;
    esac
done
echo "=== end $(date +%T); failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ]
