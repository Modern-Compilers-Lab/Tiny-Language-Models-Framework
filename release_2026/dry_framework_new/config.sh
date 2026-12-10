#!/usr/bin/env bash
# Configuration for run_all.sh. Sourced, not executed.
#
# Every value can be overridden from the environment, e.g.
#     WORK=/big/disk SEEDS="2345" PCTS="0.5 1 10" bash run_all.sh train
# List-valued settings take a space-separated string.

REPRO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- interpreter -------------------------------------------------------------
# Needs torch >= 2.4 (nn.RMSNorm), numpy, pandas, tqdm, matplotlib.
PYTHON=${PYTHON:-python3}   # e.g. PYTHON=/path/to/conda/envs/cu124/bin/python

# ---- where everything goes ---------------------------------------------------
# A from-scratch run needs ~600 GB: ~25 GB skeletons, ~15 GB per diversity of
# named text, ~11 GB per diversity of token shards, ~6 GB per trained run (x30),
# plus the eval CSVs. Set DELETE_TRAIN_TXT=1 to drop the named text once tokenized.
# To reuse existing artefacts instead of regenerating them, point DATA_DIR at the
# folder with the corpora/shards and RUNS_DIR at the folder with run_stage1_* dirs
# (every step skips outputs that already exist).
WORK=${WORK:-$REPRO/work}
DATA_DIR=${DATA_DIR:-$WORK/data}          # corpora, test sets, token shards
RUNS_DIR=${RUNS_DIR:-$WORK/runs}          # run_stage1_pct{P}_seed{S}/checkpoints/shard{NNN}.pt
EVAL_DIR=${EVAL_DIR:-$WORK/eval}          # final/ (Sec. 4.2 + probes) and curves/ (Fig. 2)
RESULTS_DIR=${RESULTS_DIR:-$WORK/results} # failures/, copy_probes/, xai/, paper/
LOG_DIR=${LOG_DIR:-$WORK/logs}
DELETE_TRAIN_TXT=${DELETE_TRAIN_TXT:-0}

# ---- what to run -------------------------------------------------------------
read -ra SEEDS      <<< "${SEEDS:-2345 97346 4089576}"             # paper: 3 training seeds
read -ra PCTS       <<< "${PCTS:-0.5 1 10 20 30 40 50 60 70 80}"   # trained diversities (%)
read -ra CURVE_PCTS <<< "${CURVE_PCTS:-0.5 1 10 20 40 70}"         # Fig. 2 diversities
read -ra FORCE_PCTS <<< "${FORCE_PCTS:-0.5 1 10}"                  # forced-attention models
read -ra TRAP_PCTS  <<< "${TRAP_PCTS:-0.5 1 10 20 30 40 50 60 70 80}"  # memorisation-trap models
read -ra DECISION_PCTS <<< "${DECISION_PCTS:-0.5 1 10 20 40 70}"   # name-decision models
PROBE_PCT=${PROBE_PCT:-0.5}       # whose failures define the copy probes (Sec. 4.3/4.4)
MIN_PCT=${MIN_PCT:-0.5}           # skeleton feasibility floor; never change between calls

# ---- data sizes (paper values) -----------------------------------------------
NUM_TRAIN=${NUM_TRAIN:-24000000}  # 24M snippets = 24 shards of 1M
TRAIN_TAG=${TRAIN_TAG:-24M}
NUM_TEST_CURVE=${NUM_TEST_CURVE:-1024}   # training-curve test sets (Fig. 2)
NUM_TEST_EVAL=${NUM_TEST_EVAL:-10240}    # paired evaluation pool
EVAL_END=${EVAL_END:-5120}               # rows [0, EVAL_END) of the pool are scored
NUM_SHARDS=${NUM_SHARDS:-24}
N_PROBES=${N_PROBES:-2048}               # probes sampled per probe file (half select heads)
N_RAND_ABLATE=${N_RAND_ABLATE:-50}       # Fig. 4 random head triples
N_RAND_CUMUL=${N_RAND_CUMUL:-10}         # Fig. 5 random sets per k
N_RAND_FORCE=${N_RAND_FORCE:-5}          # Table 5 random head sets per k
MAX_K=${MAX_K:-15}
N_TRAP_SNIPPETS=${N_TRAP_SNIPPETS:-2048} # memorisation trap: programs per renaming
TRAP_DRAWS=${TRAP_DRAWS:-3}              # independent random renamings per arm
TRAP_START=${TRAP_START:-5120}           # first pool row: the half no other step uses
DECISION_END=${DECISION_END:-2048}          # name decisions: pool rows [0, DECISION_END)

# ---- hardware ----------------------------------------------------------------
NPROC_CPU=${NPROC_CPU:-64}                          # data generation workers
read -ra GPUS <<< "${GPUS:-0 1 2 3 4 5 6 7}"        # one eval / XAI job per GPU
# Training: one torchrun per GPU group, groups run concurrently (paper: 4x A100 per run).
TRAIN_GPU_GROUPS=("${TRAIN_GPU_GROUP_A:-0 1 2 3}" "${TRAIN_GPU_GROUP_B:-4 5 6 7}")
TRAIN_PORTS=(29501 29502)
