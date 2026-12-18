#!/usr/bin/env bash
#
# Reproduce every tracing-model result of
#   "Understanding Brittleness to Variable Renaming in Decoder-Only Code Models"
# end to end: data generation -> training -> evaluation -> failure localisation ->
# copy-head analyses -> figures and tables.
#
#   bash run_all.sh                 # every step, in order
#   bash run_all.sh train eval_final failures   # only these steps, in this order
#   bash run_all.sh --list          # list the steps
#
#   nohup bash run_all.sh > run_all.log 2>&1 &     # recommended: it takes ~1.5 days
#
# Settings live in config.sh (paths, seeds, diversities, GPUs); override any of them
# from the environment. Every step skips work whose output already exists, so an
# interrupted run is resumed by starting it again. A step fails loudly (exit 1) if
# any of its expected outputs is missing at the end, and the later steps do not run.
#
# Steps (paper section in brackets), rough cost on 8x A100 + 64 CPU cores:
#   data         [Sec. 3, App. A.5]  skeletons, naming at every diversity, 10240 eval
#                                    pool, tokenization into 24 x 1M-snippet shards   ~ 3-5 h CPU
#   train        [Sec. 4.1, A.8]     10 diversities x 3 seeds = 30 models, 4 GPUs each,
#                                    2 at a time (~2 h per model)                     ~ 30 h
#   eval_final   [Sec. 4.2]          final checkpoints on rows 0..5119 of the pool     ~ 30 min
#   eval_curves  [Sec. 4.1, Fig. 2]  every shard checkpoint on the 1024 test sets      ~ 1.5 h
#   failures     [Sec. 4.2]          first-divergence analysis of every failure        ~ minutes
#   probes       [Sec. 4.3, E.1]     name-end probes from the 0.5% models' failures    ~ minutes
#   copy         [Sec. 4.3, Fig. 3]  copy score of all 192 heads, 30 models            ~ 15 min
#   ablate       [Sec. 4.3, Fig. 4]  zero top-3 copy heads vs 50 random triples        ~ 1 h
#   cumulative   [Sec. 4.3, Fig. 5]  zero top-1..15 heads vs random sets               ~ 2.5 h
#   force        [Sec. 4.4, Table 5] redirect the copy heads' attention (0.5/1/10%)    ~ 40 min
#   trap         [new]               memorisation trap: unseen names that start a training
#                                    name; does the model complete the training name?  ~ 25 min
#   figures      [Figs. 2-5, Sec. 4.2 numbers, Table 5]                                ~ seconds
#
set -uo pipefail
REPRO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPRO/config.sh"

ALL_STEPS=(data train eval_final eval_curves failures probes copy ablate cumulative force trap decisions figures)

# =============================================================================
# helpers
# =============================================================================
say()  { echo "[$(date '+%F %T')] $*"; }
die()  { say "!!! $*"; exit 1; }
py()   { "$PYTHON" -u "$@"; }

# require FILE... : abort the pipeline if any expected output is missing
require() {
  local missing=0 f
  for f in "$@"; do
    [[ -e "$f" ]] || { say "!!! missing expected output: $f"; missing=1; }
  done
  (( missing == 0 )) || die "step '$STEP' did not produce all of its outputs (see $LOG_DIR/$STEP)"
}

# run_on_gpus FN JOB... : one lane per GPU in $GPUS; lane l runs jobs l, l+n, l+2n, ...
# FN is called as `FN GPU WORD...` where the words are the job string split on spaces.
# A failing job is reported and the lane moves on; `require` catches it afterwards.
run_on_gpus() {
  local fn=$1; shift
  local jobs=("$@") n=${#GPUS[@]} l
  for ((l = 0; l < n; l++)); do
    (
      local i
      for ((i = l; i < ${#jobs[@]}; i += n)); do
        # shellcheck disable=SC2086
        "$fn" "${GPUS[$l]}" ${jobs[$i]} || say "!!! FAILED $fn ${jobs[$i]} (GPU ${GPUS[$l]})"
      done
    ) &
  done
  wait
}

ckpt() { echo "$RUNS_DIR/run_stage1_pct$1_seed$2/checkpoints/shard$(printf %03d "$3").pt"; }
FINAL=$((NUM_SHARDS - 1))

# =============================================================================
# 1. data   (Sec. 3 / App. A.5)
# =============================================================================
step_data() {
  local G="$REPRO/01_data" p missing=()
  mkdir -p "$DATA_DIR"

  # 1a. training skeletons (24M) + training-curve test skeletons (1024), traced once,
  #     then named at every diversity; OOD test names come from the last 15% of the orbit.
  for p in "${PCTS[@]}"; do
    [[ -f "$DATA_DIR/${TRAIN_TAG}_${p}_snippets_train.txt" && \
       -f "$DATA_DIR/${NUM_TEST_CURVE}_${p}_snippets_test_ID.txt" ]] || missing+=("$p")
  done
  if [[ ! -f "$DATA_DIR/${TRAIN_TAG}_skeleton_snippets.txt" || \
        ! -f "$DATA_DIR/${NUM_TEST_CURVE}_skeleton_snippets.txt" ]]; then
    say "data: skeletons + naming for ${PCTS[*]}"
    py "$G/generate_training_snippets.py" --stage all --min-pct "$MIN_PCT" \
      --percentages "${PCTS[@]}" --num-train "$NUM_TRAIN" --num-test "$NUM_TEST_CURVE" \
      --train-tag "$TRAIN_TAG" --num-processes "$NPROC_CPU" --data-dir "$DATA_DIR" \
      > "$LOG_DIR/data/training_corpus.log" 2>&1 || die "skeleton generation failed"
  elif (( ${#missing[@]} )); then
    say "data: naming only (skeletons exist) for ${missing[*]}"
    py "$G/generate_training_snippets.py" --stage naming --min-pct "$MIN_PCT" \
      --percentages "${missing[@]}" --num-train "$NUM_TRAIN" --num-test "$NUM_TEST_CURVE" \
      --train-tag "$TRAIN_TAG" --num-processes "$NPROC_CPU" --data-dir "$DATA_DIR" \
      > "$LOG_DIR/data/training_naming.log" 2>&1 || die "naming failed"
  else
    say "data: training corpora exist, skipping"
  fi

  # 1b. paired 10240-snippet evaluation pool (its own skeleton seed)
  missing=()
  for p in "${PCTS[@]}"; do
    [[ -f "$DATA_DIR/${NUM_TEST_EVAL}_${p}_snippets_test_ID.txt" ]] || missing+=("$p")
  done
  if [[ ! -f "$DATA_DIR/${NUM_TEST_EVAL}_skeleton_snippets.txt" ]]; then
    say "data: ${NUM_TEST_EVAL}-snippet eval pool for ${PCTS[*]}"
    py "$G/generate_eval_set.py" --num-test "$NUM_TEST_EVAL" --min-pct "$MIN_PCT" \
      --percentages "${PCTS[@]}" --num-processes "$NPROC_CPU" --data-dir "$DATA_DIR" \
      > "$LOG_DIR/data/eval_pool.log" 2>&1 || die "eval pool generation failed"
  elif (( ${#missing[@]} )); then
    say "data: eval pool naming only for ${missing[*]}"
    py "$G/generate_eval_set.py" --num-test "$NUM_TEST_EVAL" --min-pct "$MIN_PCT" \
      --percentages "${missing[@]}" --num-processes "$NPROC_CPU" --data-dir "$DATA_DIR" \
      --skip-skeletons > "$LOG_DIR/data/eval_pool_naming.log" 2>&1 || die "eval pool naming failed"
  else
    say "data: eval pool exists, skipping"
  fi

  # 1c. tokenize every training corpus into 1M-snippet uint8 shards
  for p in "${PCTS[@]}"; do
    if [[ -f "$DATA_DIR/1M_${p}_manifest.json" ]]; then
      say "data: shards for $p% exist, skipping"
    else
      say "data: tokenizing $p%"
      py "$G/tokenize_corpus.py" --input "$DATA_DIR/${TRAIN_TAG}_${p}_snippets_train.txt" \
        --pct "$p" --out-dir "$DATA_DIR" --shard-size 1000000 --shard-tag 1M \
        --num-processes "$NPROC_CPU" --expect "$NUM_TRAIN" \
        > "$LOG_DIR/data/tokenize_pct${p}.log" 2>&1 || die "tokenizing $p% failed"
    fi
    if [[ "$DELETE_TRAIN_TXT" == 1 && -f "$DATA_DIR/1M_${p}_manifest.json" ]]; then
      rm -f "$DATA_DIR/${TRAIN_TAG}_${p}_snippets_train.txt"
    fi
  done

  local out=("$DATA_DIR/${NUM_TEST_CURVE}_snippets_test_OOD.txt"
             "$DATA_DIR/${NUM_TEST_EVAL}_snippets_test_OOD.txt")
  for p in "${PCTS[@]}"; do
    out+=("$DATA_DIR/1M_${p}_manifest.json"
          "$DATA_DIR/1M_${p}_$(printf %03d $FINAL)_train.bin"
          "$DATA_DIR/${NUM_TEST_CURVE}_${p}_snippets_test_ID.txt"
          "$DATA_DIR/${NUM_TEST_EVAL}_${p}_snippets_test_ID.txt")
  done
  require "${out[@]}"
}

# =============================================================================
# 2. train   (Sec. 4.1 / App. A.8): one model per (diversity, seed), from scratch
# =============================================================================
train_one() {   # train_one PCT SEED DEVICE_IDS PORT
  local p=$1 s=$2 devs=$3 port=$4
  local out="$RUNS_DIR/run_stage1_pct${p}_seed${s}"
  if [[ -f "$(ckpt "$p" "$s" $FINAL)" ]]; then
    say "train: pct $p seed $s complete, skipping"; return 0
  fi
  local n; n=$(wc -w <<< "$devs")
  say "train: pct $p seed $s on GPUs [$devs] port $port -> $out"
  # shellcheck disable=SC2086
  "$PYTHON" -m torch.distributed.run --nnodes=1 --nproc-per-node="$n" --master-port="$port" \
    "$REPRO/02_training/train_stage1.py" \
    --pct "$p" --data-dir "$DATA_DIR" --device-ids $devs --base-seed "$s" \
    --out-dir "$out" --skip-eval --resume \
    >> "$LOG_DIR/train/pct${p}_seed${s}.log" 2>&1 \
    || say "!!! FAILED training pct $p seed $s (see $LOG_DIR/train/pct${p}_seed${s}.log)"
}

step_train() {
  mkdir -p "$RUNS_DIR"
  # seed-major order: a complete diversity curve exists after each seed
  local jobs=() s p g
  for s in "${SEEDS[@]}"; do for p in "${PCTS[@]}"; do jobs+=("$p $s"); done; done
  local ng=${#TRAIN_GPU_GROUPS[@]}
  for ((g = 0; g < ng; g++)); do
    (
      local i
      for ((i = g; i < ${#jobs[@]}; i += ng)); do
        # shellcheck disable=SC2086
        train_one ${jobs[$i]} "${TRAIN_GPU_GROUPS[$g]}" "${TRAIN_PORTS[$g]}"
      done
    ) &
  done
  wait
  local out=()
  for s in "${SEEDS[@]}"; do for p in "${PCTS[@]}"; do out+=("$(ckpt "$p" "$s" $FINAL)"); done; done
  require "${out[@]}"
}

# =============================================================================
# 3. eval_final   (Sec. 4.2): final checkpoints, rows 0..EVAL_END-1 of the 10240 pool
# =============================================================================
eval_final_one() {   # GPU PCT SEED
  CUDA_VISIBLE_DEVICES=$1 py "$REPRO/03_evaluation/eval_checkpoint.py" --pct "$2" --seed "$3" \
    --shard $FINAL --runs-dir "$RUNS_DIR" --data-dir "$DATA_DIR" --out-dir "$EVAL_DIR/final" \
    --num-test "$NUM_TEST_EVAL" --start 0 --end "$EVAL_END" \
    > "$LOG_DIR/eval_final/pct$2_seed$3.log" 2>&1
}

step_eval_final() {
  local jobs=() out=() s p
  for s in "${SEEDS[@]}"; do for p in "${PCTS[@]}"; do
    jobs+=("$p $s"); out+=("$EVAL_DIR/final/eval_pct${p}_seed${s}.csv")
  done; done
  run_on_gpus eval_final_one "${jobs[@]}"
  require "${out[@]}"
}

# =============================================================================
# 4. eval_curves   (Sec. 4.1, Fig. 2): every checkpoint on the 1024 ID / OOD test sets
# =============================================================================
eval_curve_one() {   # GPU PCT SEED SHARD
  CUDA_VISIBLE_DEVICES=$1 py "$REPRO/03_evaluation/eval_checkpoint.py" --pct "$2" --seed "$3" \
    --shard "$4" --runs-dir "$RUNS_DIR" --data-dir "$DATA_DIR" --out-dir "$EVAL_DIR/curves" \
    --num-test "$NUM_TEST_CURVE" --start 0 --end "$NUM_TEST_CURVE" --no-traces \
    > "$LOG_DIR/eval_curves/pct$2_seed$3_shard$4.log" 2>&1
}

step_eval_curves() {
  local jobs=() out=() s p k
  for s in "${SEEDS[@]}"; do for p in "${CURVE_PCTS[@]}"; do for ((k = 0; k < NUM_SHARDS; k++)); do
    jobs+=("$p $s $k")
    out+=("$EVAL_DIR/curves/eval_pct${p}_seed${s}_shard$(printf %03d $k).csv")
  done; done; done
  run_on_gpus eval_curve_one "${jobs[@]}"
  require "${out[@]}"
}

# =============================================================================
# 5. failures   (Sec. 4.2): where does each failed trace first diverge?
# =============================================================================
step_failures() {
  py "$REPRO/04_behavioral/failure_analysis.py" --csv "$EVAL_DIR/final/eval_pct*_seed*.csv" \
    --dump --out-dir "$RESULTS_DIR/failures" > "$LOG_DIR/failures/failure_analysis.log" 2>&1 \
    || die "failure analysis failed"
  local out=("$RESULTS_DIR/failures/failures_summary.csv") s
  for s in "${SEEDS[@]}"; do
    out+=("$RESULTS_DIR/failures/eval_pct${PROBE_PCT}_seed${s}_OOD_failures.csv")
  done
  require "${out[@]}"
}

# =============================================================================
# 6. probes   (Sec. 4.3 / App. E.1): name-end probes from the 0.5% models' failures
# =============================================================================
step_probes() {
  py "$REPRO/05_xai/build_copy_probes.py" --seeds "${SEEDS[@]}" --pct "$PROBE_PCT" \
    --eval-dir "$EVAL_DIR/final" --fail-dir "$RESULTS_DIR/failures" \
    --out-dir "$RESULTS_DIR/copy_probes" > "$LOG_DIR/probes/build_copy_probes.log" 2>&1 \
    || die "probe building failed"
  local out=() s
  for s in "${SEEDS[@]}"; do out+=("$RESULTS_DIR/copy_probes/copy_probes_seed${s}.csv"); done
  require "${out[@]}"
}

# =============================================================================
# 7-10. XAI   (Sec. 4.3 / 4.4): every model is scored on all three probe sets
# =============================================================================
xai_one() {   # GPU SCRIPT LOGTAG PCT SEED [extra flags...]
  local gpu=$1 script=$2 tag=$3 p=$4 s=$5; shift 5
  local common=(--runs-dir "$RUNS_DIR" --probe-dir "$RESULTS_DIR/copy_probes"
                --probe-seeds "${SEEDS[@]}" --n-probes "$N_PROBES")
  CUDA_VISIBLE_DEVICES=$gpu py "$REPRO/05_xai/$script" --pct "$p" --seed "$s" \
    --ckpt "$(ckpt "$p" "$s" $FINAL)" "${common[@]}" "$@" \
    > "$LOG_DIR/$tag/pct${p}_seed${s}.log" 2>&1
}

copy_one()  { xai_one "$1" copy_score.py copy "$2" "$3" --out-dir "$RESULTS_DIR/xai/copy"; }
ablate_one() {
  xai_one "$1" ablate_heads.py ablate "$2" "$3" --n-rand "$N_RAND_ABLATE" \
    --copy-summary "$RESULTS_DIR/xai/copy/copy_summary_all.csv" --out-dir "$RESULTS_DIR/xai/ablation"
}
cumul_one() {
  xai_one "$1" cumulative_ablation.py cumulative "$2" "$3" --max-k "$MAX_K" \
    --n-rand "$N_RAND_CUMUL" --copy-dir "$RESULTS_DIR/xai/copy" --out-dir "$RESULTS_DIR/xai/cumulative"
}
force_one() {
  xai_one "$1" force_heads.py force "$2" "$3" --max-k "$MAX_K" \
    --n-rand "$N_RAND_FORCE" --copy-dir "$RESULTS_DIR/xai/copy" --out-dir "$RESULTS_DIR/xai/force"
}

# xai_step FN OUTDIR FILEPREFIX AGGREGATE_KIND PCT...
xai_step() {
  local fn=$1 dir=$2 prefix=$3 kind=$4; shift 4
  local jobs=() out=() s p
  for s in "${SEEDS[@]}"; do for p in "$@"; do
    jobs+=("$p $s"); out+=("$dir/${prefix}_pct${p}_seed${s}_summary.csv")
  done; done
  mkdir -p "$dir"
  run_on_gpus "$fn" "${jobs[@]}"
  require "${out[@]}"
  py "$REPRO/05_xai/aggregate.py" "$kind" "$dir" > "$LOG_DIR/$STEP/aggregate.log" 2>&1 \
    || die "aggregating $kind failed"
  tail -n 25 "$LOG_DIR/$STEP/aggregate.log"
}

step_copy()       { xai_step copy_one   "$RESULTS_DIR/xai/copy"       copy   copy       "${PCTS[@]}"; }
step_ablate()     { xai_step ablate_one "$RESULTS_DIR/xai/ablation"   ablate ablation   "${PCTS[@]}"; }
step_cumulative() { xai_step cumul_one  "$RESULTS_DIR/xai/cumulative" cumabl cumulative "${PCTS[@]}"; }
step_force()      { xai_step force_one  "$RESULTS_DIR/xai/force"      force  force      "${FORCE_PCTS[@]}"; }

# =============================================================================
# 11. trap   (memorisation trap, new): rename programs with unseen names that are the
#     start of a training name and test whether the model completes the training name
# =============================================================================
trap_one() {   # GPU PCT SEED
  CUDA_VISIBLE_DEVICES=$1 py "$REPRO/05_xai/memorisation_trap.py" --pct "$2" --seed "$3" \
    --ckpt "$(ckpt "$2" "$3" $FINAL)" --data-dir "$DATA_DIR" --pool "$NUM_TEST_EVAL" \
    --start "$TRAP_START" --n-snippets "$N_TRAP_SNIPPETS" --draws "$TRAP_DRAWS" \
    --out-dir "$RESULTS_DIR/xai/trap" > "$LOG_DIR/trap/pct$2_seed$3.log" 2>&1
}

step_trap() {
  local jobs=() out=() s p dir="$RESULTS_DIR/xai/trap"
  for s in "${SEEDS[@]}"; do for p in "${TRAP_PCTS[@]}"; do
    jobs+=("$p $s"); out+=("$dir/trap_pct${p}_seed${s}_summary.csv")
  done; done
  mkdir -p "$dir"
  run_on_gpus trap_one "${jobs[@]}"
  require "${out[@]}"
  py "$REPRO/05_xai/memorisation_trap_summary.py" "$dir" > "$LOG_DIR/trap/summary.log" 2>&1 \
    || die "trap summary failed"
  head -n 30 "$LOG_DIR/trap/summary.log"
}

# =============================================================================
# 12. decisions   (new): where a name is decided, at its first letter or at its end; is the
#     first letter a choice, and is the end copied or recalled from the training names?
# =============================================================================
decisions_one() {   # GPU PCT SEED
  CUDA_VISIBLE_DEVICES=$1 py "$REPRO/05_xai/name_decisions.py" --pct "$2" --seed "$3" \
    --ckpt "$(ckpt "$2" "$3" $FINAL)" --data-dir "$DATA_DIR" --pool "$NUM_TEST_EVAL" \
    --end "$DECISION_END" --out-dir "$RESULTS_DIR/xai/decisions" \
    > "$LOG_DIR/decisions/pct$2_seed$3.log" 2>&1
}

step_decisions() {
  local jobs=() out=() s p dir="$RESULTS_DIR/xai/decisions"
  for s in "${SEEDS[@]}"; do for p in "${DECISION_PCTS[@]}"; do
    jobs+=("$p $s"); out+=("$dir/decisions_pct${p}_seed${s}_summary.json")
  done; done
  mkdir -p "$dir"
  run_on_gpus decisions_one "${jobs[@]}"
  require "${out[@]}"
}

# =============================================================================
# 13. figures   (Figs. 2-5, Sec. 4.2 numbers, Table 5)
# =============================================================================
step_figures() {
  py "$REPRO/06_figures/make_figures.py" --eval-dir "$EVAL_DIR" --results-dir "$RESULTS_DIR" \
    --out-dir "$RESULTS_DIR/paper" 2>&1 | tee "$LOG_DIR/figures/make_figures.log"
  require "$RESULTS_DIR/paper"
}

# =============================================================================
# main
# =============================================================================
if [[ "${1:-}" == "--list" ]]; then printf '%s\n' "${ALL_STEPS[@]}"; exit 0; fi
STEPS=("$@"); (( ${#STEPS[@]} )) || STEPS=("${ALL_STEPS[@]}")
for STEP in "${STEPS[@]}"; do
  [[ " ${ALL_STEPS[*]} " == *" $STEP "* ]] || die "unknown step '$STEP' (try --list)"
done

[[ -x "$PYTHON" ]] || command -v "$PYTHON" > /dev/null || die "PYTHON=$PYTHON not found"
say "python   $PYTHON"
say "data     $DATA_DIR"
say "runs     $RUNS_DIR"
say "eval     $EVAL_DIR"
say "results  $RESULTS_DIR"
say "seeds    ${SEEDS[*]}  | diversities ${PCTS[*]}  | GPUs ${GPUS[*]}"
say "steps    ${STEPS[*]}"

T0=$SECONDS
for STEP in "${STEPS[@]}"; do
  mkdir -p "$LOG_DIR/$STEP"
  say "==================== $STEP ===================="
  t=$SECONDS
  "step_$STEP"
  say "==================== $STEP done in $(( (SECONDS - t) / 60 )) min"
done
say "ALL DONE in $(( (SECONDS - T0) / 3600 )) h $(( (SECONDS - T0) % 3600 / 60 )) min"
say "figures and tables: $RESULTS_DIR/paper"
