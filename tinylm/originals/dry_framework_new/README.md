# TinyTracer: variable-renaming brittleness, tracing-model experiments

This folder re-runs, end to end, every **tracing-model** result in *Understanding Brittleness to Variable Renaming in Decoder-Only Code Models*. That covers Sec. 3, Sec. 4.1–4.4, Figs. 2–5, Table 5 and Appendix E.1. It also adds two new experiments: the **memorisation trap** (§5, step 11) and the **name decisions** (§5, step 12), which ask why a tracing model fails at the end of a renamed variable, where code models fail at its first token.

One command runs everything:

```bash
pip install -e "tinylm[all]"           # from the repository root; or use an existing env and set PYTHON=...
nohup bash run_all.sh > run_all.log 2>&1 &
```

The scripts here are cleaned copies of the ones the paper was produced with (§7 lists the changes). `reference_results/` holds the summary tables of the original runs, for checking a re-run (§6). **Executed in part (December 2026, on our university cluster with the `hpc/` jobs):** `data`, the training of eight models (0.5, 1, 10, 20, 40 and 70% with seed 2345, and seeds 97346 and 4089576 at 0.5%), and for each model `eval_final`, `decisions`, `trap` and `failures`. The results reproduce the paper's (§6, "Re-run"). Not executed yet: `eval_curves`, `probes`, `copy`, `ablate`, `cumulative`, `force` and `figures` (Figs. 3–5, Table 5).

---

## 1. Quick start

```bash
bash run_all.sh --list                          # the 13 steps, in order
bash run_all.sh                                 # all of them
bash run_all.sh eval_final failures probes      # a subset, in the order given
WORK=/big/disk bash run_all.sh                  # put all outputs somewhere else
SEEDS="2345" PCTS="0.5 1 10" bash run_all.sh    # a smaller sweep
```

**Re-use what already exists.** Every step skips outputs that are already on disk. To use existing corpora and trained models instead of regenerating them, point the pipeline at them:

```bash
DATA_DIR=/path/to/data RUNS_DIR=/path/to/runs \
  bash run_all.sh eval_final eval_curves failures probes copy ablate cumulative force trap decisions figures
```

**Resume.** Start it again; finished work is skipped. A training run that died mid-way continues from its last shard checkpoint (`train_stage1.py --resume`, which checks that the diversity and the schedule match).

**On a Slurm cluster.** `hpc/` holds the jobs used on our university cluster (export `WORK`, the output folder, and `CONDA_ACTIVATE`, the cluster's conda `activate` script, before `sbatch`, and create `logs/` in the folder you submit from; edit the module lines of `hpc/common.sh` for another cluster): `data.sbatch` runs step 1 on one 64-CPU node; `train.sbatch` trains one model (`PCT=… SEED=… sbatch hpc/train.sbatch`) on one GPU with the paper's global batch taken in `ACCUM` micro-batches (default 4 × 128 sequences, the same gradient as the paper's 4 GPUs × 128), resuming from its last shard checkpoint if restarted; `analyze.sbatch` runs `eval_final`, `decisions`, `trap` and `failures` for one trained model.

**Failure handling.** Each step checks at the end that every expected output exists. If anything is missing, it stops the pipeline (exit 1) and names the missing file. Per-job logs are in `$LOG_DIR/<step>/`.

---

## 2. Layout

```
reproduce/
├── run_all.sh                         master script: 12 steps, data → figures
├── config.sh                          every setting (paths, seeds, diversities, GPUs, sizes)
├── README.md                          this file
├── reference_results/                 summary tables of the original runs (§6)
│   └── memorisation_trap/             results of the memorisation trap (§5, step 11)
├── common/
│   ├── tinypy_tokenizer.py            52-token character-level tokenizer
│   └── eval_harness.py                KV-cache model + batched greedy decoding
├── 01_data/
│   ├── generate_training_snippets.py  skeletons → 24M training corpus + 1024 test sets
│   ├── generate_eval_set.py           10240-snippet paired ID/OOD evaluation pool
│   └── tokenize_corpus.py             text → 24 shards of 1M snippets (uint8 token ids)
├── 02_training/
│   └── train_stage1.py                trains one model (one diversity, one seed)
├── 03_evaluation/
│   └── eval_checkpoint.py             scores one checkpoint (final or per-shard)
├── 04_behavioral/
│   └── failure_analysis.py            first-divergence analysis of failed traces
├── 05_xai/
│   ├── build_copy_probes.py           name-end probes from the 0.5% models' failures
│   ├── copy_score.py                  copy score of all 192 heads
│   ├── ablate_heads.py                zero the top-3 copy heads vs random triples
│   ├── cumulative_ablation.py         zero the top-1..15 heads vs random sets
│   ├── force_heads.py                 redirect the copy heads' attention
│   ├── aggregate.py                   merges per-model summaries into one table
│   ├── memorisation_trap.py           memorisation trap, one model
│   ├── memorisation_trap_summary.py   merges the trap results of every model
│   └── name_decisions.py              where a name is decided: first letter or end, one model
└── 06_figures/
    └── make_figures.py                Figs. 2–5, Sec. 4.2 numbers, Table 5
```

Default output tree, under `WORK=reproduce/work`:

```
work/data/       corpora, test sets, token shards
work/runs/       run_stage1_pct{P}_seed{S}/checkpoints/shard000..023.pt
work/eval/       final/   eval_pct{P}_seed{S}.csv            (full traces)
                 curves/  eval_pct{P}_seed{S}_shard{NNN}.csv (correct flags only)
work/results/    failures/  copy_probes/  xai/{copy,ablation,cumulative,force,trap,decisions}/  paper/
work/logs/       one folder per step
```

---

## 3. The pipeline at a glance

```
 01 data ──► 02 train ──► 03 eval_final ──► 04 failures ──► 05 probes ──► copy ──► ablate
                │                                                          │
                └──────► 03 eval_curves                                    ├──► cumulative
                                                                           └──► force
                02 train ──► trap   (memorisation trap: needs only the data and the models)
                02 train ──► decisions   (name decisions: likewise)
                                                all ──► 06 figures
```

| # | Step | Script | Paper | What it produces | Cost (8×A100, 64 CPUs) |
|---|---|---|---|---|---|
| 1 | `data` | `01_data/*` | Sec. 3, App. A.4–A.7 | 24M-snippet corpus and test sets at 10 diversities, 10240-snippet eval pool, 24 token shards per diversity | ~3–5 h CPU |
| 2 | `train` | `train_stage1.py` | Sec. 4.1, App. A.8–A.9 | 30 models (10 diversities × 3 seeds), 24 checkpoints each | **~30 h** (4 GPUs per run, 2 at a time, ~2 h each) |
| 3 | `eval_final` | `eval_checkpoint.py` | Sec. 4.2 | final-checkpoint traces on 5120 paired snippets | ~30 min |
| 4 | `eval_curves` | `eval_checkpoint.py --no-traces` | Sec. 4.1, Fig. 2 | ID/OOD correctness at every checkpoint (6 diversities × 3 seeds × 24) | ~1.5 h |
| 5 | `failures` | `failure_analysis.py` | Sec. 4.2 | where each failed trace first diverges | minutes, CPU |
| 6 | `probes` | `build_copy_probes.py` | Sec. 4.3, App. E.1 | name-end probe sets, one per seed | minutes, CPU |
| 7 | `copy` | `copy_score.py` | Sec. 4.3, Fig. 3 | copy score per head; selected heads | ~15 min |
| 8 | `ablate` | `ablate_heads.py` | Sec. 4.3, Fig. 4 | '=' accuracy with top-3 heads zeroed vs 50 random triples | ~1 h |
| 9 | `cumulative` | `cumulative_ablation.py` | Sec. 4.3, Fig. 5 | '=' accuracy with top-k heads zeroed, k = 1..15 | ~2.5 h |
| 10 | `force` | `force_heads.py` | Sec. 4.4, Table 5 | repair rate when the heads are forced onto the right delimiters | ~40 min |
| 11 | `trap` | `memorisation_trap.py` | new | does an unseen name that starts a training name get completed into it? | ~25 min |
| 12 | `decisions` | `name_decisions.py` | new | is a name's first letter a choice, and is its end copied or recalled? | ~10 min |
| 13 | `figures` | `make_figures.py` | Figs. 2–5, Sec. 4.2, Table 5 | PNG/PDF figures, CSV/MD tables | seconds |

**Disk.** A from-scratch run needs about **600 GB**. That is about 25 GB of skeletons, about 15 GB of named text and 11 GB of shards per diversity, and about 6 GB per trained model. `DELETE_TRAIN_TXT=1` removes each 15 GB named-text file once it is tokenized.

---

## 4. Configuration (`config.sh`)

Any value can be overridden from the environment. Lists are space-separated strings.

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `python3` | needs torch ≥ 2.4 (`nn.RMSNorm`), numpy, pandas, tqdm, matplotlib |
| `WORK` | `reproduce/work` | root of all outputs |
| `DATA_DIR`, `RUNS_DIR`, `EVAL_DIR`, `RESULTS_DIR`, `LOG_DIR` | under `$WORK` | individual output roots |
| `SEEDS` | `2345 97346 4089576` | the paper's three training seeds |
| `PCTS` | `0.5 1 10 20 30 40 50 60 70 80` | diversities trained and analysed |
| `CURVE_PCTS` | `0.5 1 10 20 40 70` | diversities with training curves (Fig. 2 shows these) |
| `FORCE_PCTS` | `0.5 1 10` | models in the forced-attention experiment |
| `TRAP_PCTS` | all 10 diversities | models in the memorisation trap |
| `N_TRAP_SNIPPETS` / `TRAP_DRAWS` / `TRAP_START` | `2048` / `3` / `5120` | trap: programs per renaming, independent renamings per arm, first pool row (rows 5120.. are used by no other step) |
| `DECISION_PCTS` / `DECISION_END` | `0.5 1 10 20 40 70` / `2048` | models in the name decisions; pool rows `[0, DECISION_END)` they read |
| `PROBE_PCT` | `0.5` | whose failures define the probes |
| `MIN_PCT` | `0.5` | skeleton feasibility floor. **Keep it fixed**, so every diversity gets the same snippets. |
| `NUM_TRAIN` / `NUM_SHARDS` | `24000000` / `24` | corpus size, 1M snippets per shard |
| `NUM_TEST_CURVE` / `NUM_TEST_EVAL` / `EVAL_END` | `1024` / `10240` / `5120` | test-set sizes; rows `[0, EVAL_END)` of the pool are scored |
| `N_PROBES` | `2048` | probes sampled per probe file (1024 select heads, 1024 are scored) |
| `N_RAND_ABLATE` / `N_RAND_CUMUL` / `N_RAND_FORCE` / `MAX_K` | `50` / `10` / `5` / `15` | random-control draws and largest k |
| `GPUS` | `0 … 7` | one eval or XAI job per GPU at a time |
| `TRAIN_GPU_GROUP_A/B` | `0 1 2 3` / `4 5 6 7` | one `torchrun` per group, both concurrently |
| `NPROC_CPU` | `64` | data-generation worker processes |
| `DELETE_TRAIN_TXT` | `0` | `1` = delete named training text after tokenizing |

---

## 5. Step by step

### Step 1 — `data` (Sec. 3; App. A.4–A.7)

**`01_data/generate_training_snippets.py`.** It builds the training data and the 1024-snippet test sets in two stages.

1. **Skeletons.** It generates TINY-α programs whose variables are slots (`__V0__`, …), then traces each one once with `sys.settrace`.
   - Programs have 5–10 statements, assignments with `+` or `-`, `if` with `<` or `>`, nesting depth ≤ 2, at most 2 `if` blocks per depth, and integers within [-999, 999].
   - Snippets that leave that integer range are dropped.
   - Duplicates are removed by hashing the skeleton.
   - Training skeletons use seed 454647 and test skeletons use seed 909091.
2. **Naming.** Each slot gets a name of the length recorded in the skeleton. No re-tracing happens; it is a regex substitution on the stored trace.
   - Names of length L come from a full-period LCG ordering of all 26^L strings.
   - **ID** names at diversity p% use the first p% of that ordering. **OOD** names use the last 15%, so the two never overlap for p ≤ 85%.
   - Row i is the same program in every file, so ID and OOD rows pair by index.
   - `--min-pct 0.5` drops any skeleton that could not be named at 0.5%. Every diversity therefore sees exactly the same programs.

Outputs:
- `24M_skeleton_snippets.txt`
- `1024_skeleton_snippets.txt`
- `24M_{p}_snippets_train.txt`
- `1024_{p}_snippets_test_ID.txt`
- `1024_snippets_test_OOD.txt`

**`01_data/generate_eval_set.py`.** Same machinery, with a separate skeleton seed (8675309471923). It builds the paired evaluation pool: `10240_skeleton_snippets.txt`, `10240_{p}_snippets_test_ID.txt` for every diversity, and `10240_snippets_test_OOD.txt`.

**`01_data/tokenize_corpus.py`.** It tokenizes each training corpus into `1M_{p}_{000..023}_train.bin`, flat uint8 token ids with snippets separated by the `\n\n` token. It also writes a `.json` sidecar per shard and `1M_{p}_manifest.json`. Shard k holds the same 1M programs at every diversity.

**`common/tinypy_tokenizer.py`** (App. A.7). Character-level, 52 tokens:
- letters, digits, `= + - : < >`, `if`, `\n`, `\t`, `\n\n`, `\n#STEP\n`, `; ? @ ^ $`,
- spaces dropped,
- `if` is matched only as a whole word, so it never splits a name.

### Step 2 — `train` (Sec. 4.1; App. A.8–A.9)

**`02_training/train_stage1.py`** trains one model from scratch on the 24 shards of one diversity, in a single epoch.

| Item | Value |
|---|---|
| Architecture | 12 layers, 16 heads, d = 384 (~21M parameters) |
| Positions | ALiBi, no positional embeddings |
| Norms | RMSNorm pre-norm in blocks; LayerNorm(bias=False) at the end |
| Feed-forward | 4× expansion, SiLU, no biases except `lm_head` |
| Context | 512 tokens |
| Batch | global 512 sequences |
| Optimizer | AdamW (0.9, 0.95), weight decay 0.1 |
| Learning rate | cosine schedule, 1e-3 peak to 1e-4, 10% warmup |
| Other | gradient clip 1.0, bf16, `torch.compile`, no dropout |

- Data is read sequentially with no shuffling, so the **seed changes only the initialisation**.
- After every shard it saves `checkpoints/shard{NNN}.pt`, holding the model, optimizer, `config` and the counters.
- `run_all.sh` launches it with `torch.distributed.run` on 4 GPUs and passes `--skip-eval`, as the original sweep did. Evaluation happens offline in steps 3–4.

### Step 3 — `eval_final` (Sec. 4.2)

**`03_evaluation/eval_checkpoint.py`** scores the final checkpoint (`shard023.pt`) on rows 0–5119 of the 10240 pool.
- It uses greedy generation of the whole trace from the prompt (everything up to the first `#STEP`), with a KV cache from `common/eval_harness.py` and bf16 autocast.
- A row is correct only if the generated trace matches the reference token for token.
- Output is `eval/final/eval_pct{P}_seed{S}.csv`, one row per snippet, with `idx, id_correct, ood_correct`, both reference snippets and both model traces (space-joined tokens).

### Step 4 — `eval_curves` (Sec. 4.1, Fig. 2)

The same script runs with `--shard k --num-test 1024 --no-traces` on every checkpoint of the `CURVE_PCTS` models, against the 1024 ID and OOD test sets. Output is `eval/curves/eval_pct{P}_seed{S}_shard{NNN}.csv`.

The renamed accuracy in Fig. 2 follows the paper's definition: keep the snippets traced correctly, rename them, and divide by the original 1024. That is `mean(id_correct AND ood_correct)`, computed by `make_figures.py`.

### Step 5 — `failures` (Sec. 4.2)

**`04_behavioral/failure_analysis.py`** finds, for every failed trace, the first token where the model's trace departs from the reference. It does this on the trace only; the prompt is checked to be identical. It records what was expected and what was generated, and how many complete `#STEP` blocks came before.

A **name-end failure** is one where the previous reference token is a letter and the expected token is not.

Outputs, in `results/failures/`:
- `*_ID_failures.txt` and `*_OOD_failures.txt` reports,
- per-failure CSVs (`--dump`),
- `failures_summary.csv`, with `pct_name_end` (the paper's 91.2% and 93.7%) and `pct_expected_eq` (the strict '=' share).

### Step 6 — `probes` (Sec. 4.3; App. E.1)

**`05_xai/build_copy_probes.py`** builds probes from the OOD failures of the **0.5% model** of each seed. A failure qualifies if the model should have written '=', wrote a letter instead, and traced the same snippet's ID version correctly.

Each probe is a teacher-forced prefix that ends on the last letter of the name, so the correct next token is '='. It exists in an OOD version and a token-aligned ID version. Its `targets` column holds the positions of the delimiter right after every earlier occurrence of that name.

Output is `results/copy_probes/copy_probes_seed{S}.csv`. **Every diversity's model is scored on these same three probe sets.**

### Steps 7–10 — XAI (Sec. 4.3, 4.4; App. E.1)

All four scripts share the same setup:
- 2048 probes are sampled per probe file with a fixed seed.
- They are split 50/50 by snippet. Heads are **selected** on one half using OOD prefixes, and everything is **measured** on the other 1024.
- Every model is scored on all three probe sets.
- The models run in fp32 (TF32 off) with a hand-written forward pass that exposes each head.

| Script | Paper | What it does | Main outputs (`results/xai/…`) |
|---|---|---|---|
| `copy_score.py` | Fig. 3 | Copy score = attention mass from the query (last name letter) to `targets`, for all 12×16 heads, on OOD and ID prefixes. Selects the top 4 heads; the paper shows top-1 and the ablations use the first 3. | `copy/copy_pct{P}_seed{S}.npz` (per-probe scores for every head), `copy_summary_all.csv` |
| `ablate_heads.py` | Fig. 4 | Zeroes the model's own top-3 heads at every position and measures how often the next token is '=', on OOD and ID. Compares with 50 random triples drawn from any layer. | `ablation/ablation_summary_all.csv` |
| `cumulative_ablation.py` | Fig. 5 | Zeroes the top-k heads (ranking from the copy npz) for k = 1..15, with 10 random sets per k drawn outside the top 15. | `cumulative/cumulative_ablation_all.csv` |
| `force_heads.py` | Sec. 4.4, Table 5 | At the query only, replaces the attention row of the top-k heads with uniform weight on the target delimiters and recomputes their output from the model's own values. Conditions: matching name; other name (another variable's delimiters); and 5 random head sets from the same layers. Reports the repair rate over the probes the model gets wrong. A self-check with the heads' own attention rows must reproduce the model (max logit difference about 3e-5). | `force/force_all.csv` |
| `aggregate.py` | — | Merges the per-model `*_summary.csv` files. `ablate_heads.py` reads `copy_summary_all.csv`. | `*_all.csv` |

### Step 11 — `trap`: the memorisation trap (new; not in the paper)

**Question.** When a low-diversity model fails to end an unseen name (Sec. 4.2), is it completing a *training* name? A model that ends names by copying from context should not care which unseen string the name is. A model that ends them by memorising should be trapped by an unseen string that is the start of a training name, and complete it.

**`05_xai/memorisation_trap.py`** (one model). It rebuilds the exact name pools from the generator's own name ordering:
- the **ID pool** is the first p% of each length's ordering, i.e. every name the model trained on;
- the **OOD pool** is the last 15%, never in training.

Then it builds three name sets:
- **bait**: OOD names of length 2–4 that are a proper prefix of at least one ID name, e.g. `ja` when the model trained on `jabd`;
- **no-bait**: OOD names that start no ID name (the control);
- **ood**: plain OOD names, i.e. the paper's renaming.

It renames 2048 held-out skeletons (rows 5120–7167 of the 10240 pool) with each set, three independent times. Length-5 slots always get plain OOD names. No name in a program may be a prefix of another, so the context never contains a legitimate longer name.

**Probes.** At every name end in the trace, teacher-forced, it records whether the model writes the delimiter or a letter (an **overrun**). After every overrun it decodes greedily to get the **name the model actually writes**, and checks it against the ID pool.

**Randomness controls:**
- `chance_gen_in_ID`: the rate at which random extra letters would land on a training name;
- `gen_in_OOD` against its chance: the rate of landing on an unseen held-out name instead. A model typing plausible strings would hit both sets at chance; memorisation hits only the training set;
- the no-bait control;
- 3 renaming draws and 3 training seeds, with Wilson CIs. All renaming randomness is CRC32-seeded and independent of the model, so every seed sees identical inputs.

**Outputs** in `results/xai/trap/`, per model:
- `*_summary.csv`, with cuts by name length, bait status, first re-print `k = 1` vs all, and `=` vs any delimiter;
- `*_overruns.csv`: every overrun, with the name, what the model wrote, whether it is a training name, and the training names it starts;
- `*_examples.txt`: readable, e.g. `ja -> jabd [ID name]`;
- `*.npz`: every probe.

**`memorisation_trap_summary.py`** merges them into `trap_headline.csv`/`.md` (mean and sd over seeds, plus sd over renaming draws), `trap_summary_all.csv` and `trap_overruns_all.csv.gz`.

**Results** of the original run (`reference_results/memorisation_trap/`). The table covers the first re-print of a name with `=` expected, mean over 3 seeds:

| Diversity | Length | Bait? | Overrun | Overrun → training name | Random-letter chance | → unseen held-out name (chance) |
|---|---|---|---|---|---|---|
| 0.5% | 2 | yes | 98% | **91%** | 1.0% | 1.4% (14.8%) |
| 0.5% | 3 | yes | 67% | **60%** | 1.0% | 6.7% (15.2%) |
| 0.5% | 3 | no | 59% | 0% (by construction) | 0 | 15.2% (15.3%) |
| 0.5% | 4 | yes | 4.8% | **68%** | 4.1% | 6.0% (14.5%) |
| 0.5% | 4 | no | 3.6% | 0% | 0 | 15.0% (15.1%) |
| 1% | 2 | yes | 84% | **79%** | 1.9% | 3.3% (14.5%) |
| 1% | 3 | yes | 25% | **44%** | 1.8% | 9.7% (15.3%) |
| 1% | 3 | no | 17% | 0% | 0 | 5.9% (16.6%) |
| 10% | 2 | yes | 6% | 34% | 10% | 13% (14%) |
| ≥ 20% | any | – | ≈ 0–1% | at or below chance | – | – |

Length-5 names never overrun at any diversity.

**Reading:**
1. **At 0.5% and 1% an overrun is mostly a training name.** 44–91% of overruns are training names, 20–90× the random-letter rate.
2. **It is recall, not plausible-string typing.** The same completions hit unseen held-out names *below* their chance rate. When there is no training name to complete (no-bait), continuations hit held-out names at exactly chance.
3. **Bait status mainly decides *what* is written, not *whether* the model overruns.** At length 3 the overrun rate is only modestly higher for bait than for no-bait names (67% vs 59%). Name length matters far more: at 0.5% the training set has only 3 two-letter names but about 59k five-letter ones. This fits an "is this a complete name I know?" decision that then autocompletes from memory.
4. **The pull is visible even without failing.** A length-3 bait at 0.5% puts 65% of its letter probability on letters that continue a training name, against 13% for a uniform spread.
5. **Diversity removes the trap.** From 10% up the model almost never overruns.

Renaming draws move the rates by ≤ 1 point. Training seeds move them by up to about 15 points at length 3.

**Caveats:**
- At low diversity every 2-letter string starts some training name, so length 2 has no no-bait control.
- At 0.5% only 96 three-letter no-bait names exist.
- Probes are teacher-forced single decisions.
- "Training name" means the generator's pool, which at high diversity includes names that may never have appeared in the 24M snippets.

### Step 12 — `decisions`: where a name is decided (new; not in the paper)

**Question.** Code models trained on real code fail on renamed variables at the *first* token of a name: that is where they choose which variable comes next, and names are part of the evidence for the choice. The tracing model fails at the *end* of a name instead (Sec. 4.2). Is the first letter of a name ever a choice for the tracing model, and is the end of a name copied from its earlier occurrences or recalled from the training names?

**`05_xai/name_decisions.py`** (one model) reads rows `[0, DECISION_END)` of the paired pool (the same programs with training names, ID, and with held-out names, OOD). For every name it writes, teacher-forced, it records three kinds of decision: the **start** (the token before the name: which letter, i.e. which variable, comes next), each **later letter**, and the **end** (the delimiter after the name, or one more letter: an overrun). Names fall in three regions:
- the **prompt**, before the first `#STEP`. Here the generator drew each variable used at random among those already defined, so the first letter is a real choice;
- the **trace**. Every `#STEP` re-prints the program, so the variable that comes next is fixed by the same place of the previous step;
- the **state** (`$name?value;…`), whose order is also fixed by the previous step.

For OOD names it also records, from the generator's own name pools, whether each letter keeps the name a prefix of a training name, and whether the whole name is a proper prefix of one (bait).

On 1,000 programs, split in halves (heads ranked on one half, measured on the other), it runs three more tests:
- **attention at the start.** It takes the 3 heads with the most attention on the right variable's earlier first letters and measures the share of the right variable among all candidates. Close shares mean a choice among variables; a share near 1 means a copy. At the end, it uses the paper's copy score (attention on the delimiters after the earlier occurrences);
- **exchange.** Two variables with names of equal length swap names everywhere. At the first letter of either, the change of the log-probability difference splits into a part that follows the variable (S) and a part that follows the name (N), as in the code-model experiments;
- **hidden.** Every earlier occurrence of the name, letters and delimiter, is made invisible to all later positions. What the model still does at the start and at the end then comes from the string alone.

**Outputs** in `results/xai/decisions/`: `decisions_pct{P}_seed{S}.npz` (every record) and `decisions_pct{P}_seed{S}_summary.json` (per region, name length, bait status; `--summarize-only` rebuilds it from the npz).

### Step 13 — `figures`

**`06_figures/make_figures.py`** writes the following to `results/paper/`:

| Output | Paper item | Notes |
|---|---|---|
| `fig2_training_curves.{png,pdf,csv}` | Fig. 2 | mean ± std over seeds, one panel per diversity |
| `sec42_failure_localisation.{csv,md}` | Sec. 4.2 | pooled over seeds, weighted by the number of analysed failures |
| `fig3_copy_score.{png,pdf,csv}` | Fig. 3 | top-1 head, OOD vs ID |
| `fig4_ablation.{png,pdf,csv}` | Fig. 4 | top-3 OOD, top-3 ID, random-3 OOD |
| `fig5_cumulative.{png,pdf,csv}` | Fig. 5 | 10, 20, 40, 60 and 80%, plus random |
| `table5_forced_attention.{csv,md}` | Table 5 | k = 3, pooled over the three probe sets, rates averaged over seeds |

Figs. 3–5 use the **own-seed** rows: the model of seed S scored on the probes from the 0.5% model of seed S.

---

## 6. Expected numbers

These are recomputed from the original runs' tables in `reference_results/`. The memorisation-trap results are in `reference_results/memorisation_trap/` and summarised in §5, step 11. Those files have the same format as the pipeline's merged outputs: `copy_summary_all.csv`, `ablation_summary_all.csv`, `cumulative_ablation_all.csv`, `force_all.csv`, `failures_summary.csv`, and the final-eval `summary.csv` (renamed `eval_final_summary.csv`). `make_figures.py` can be pointed at copies of them laid out as `results/xai/{copy,ablation,cumulative,force}/` and `results/failures/`. Use them to check a re-run.

| Item | Value in the original artefacts |
|---|---|
| Final OOD accuracy (5120 pool, mean of 3 seeds) | 20.7% at 0.5%, 36.7% at 1%, 94.4% at 10%, ≥ 97.9% from 20% up; ID ≈ 99% throughout |
| Sec. 4.2 name-end share of OOD first failures (pooled) | 91.18% at 0.5%, 93.68% at 1% (strict '=': 91.13% / 92.06%) |
| Fig. 3 top-1 copy score, OOD / ID (own-seed mean) | 0.355 / 0.735 at 0.5%, 0.561 / 0.834 at 1%, 0.885 / 0.910 at 10%, about 0.93–0.95 from 20% up |
| Fig. 4 drop in '=' accuracy, top-3 OOD (own-seed) | 0.28 at 1%, 0.38 at 10%, 0.40 at 20%; random-3 mean ≤ 0.04; ID ≤ 0.016 |
| Fig. 5 '=' accuracy after zeroing 15 heads | 0.16 at 10%, 0.14 at 20%, 0.28 at 40%, 0.36 at 60%, 0.43 at 80%; random ≥ 0.84 |
| Table 5 repair rate, k = 3 (matching / other name / random) | 0.219 / 0.146 / 0.010 at 0.5%; 0.370 / 0.248 / 0.023 at 1%; failures 2878 / 2760 / 2627 at 0.5% |

A re-run will not match these exactly:
- Retraining is not bit-identical (it uses DDP, bf16 and `torch.compile`).
- The random-head controls are now seeded deterministically (see §7), so they draw different random sets from the original runs.

**Re-run (December 2026, on our university cluster).** `data` took 1 h 7 min on one 64-CPU node. Each model trained on one GPU with the paper's global batch in 4 micro-batches of 128 sequences, one epoch of 43,249 steps: about 8 h (2.5 h for the one run that landed on an H200). `analyze.sbatch` took 11–22 min per model. Measured on the same evaluation pool:

| Item | Re-run | Original |
|---|---|---|
| Final OOD accuracy | 23.2% at 0.5% (three seeds: 19–30%), 35.6% at 1%, 88.7% at 10%, 98.1% at 20%, 99.0% at 40%, 99.6% at 70% | 20.7%, 36.7%, 94.4%, ≥ 97.9% from 20% up |
| Final ID accuracy | 98.8–99.9% | ≈ 99% |
| Name-end share of OOD first failures | 92.3% at 0.5%, 94.3% at 1% | 91.18%, 93.68% |
| Of those, at the first re-print of the name | 97.9% at 0.5% | 98.9% |
| Trap, 0.5%, two-letter OOD names that begin a training name (three seeds pooled) | 96% overrun; 91% of the overruns write a training name (random letters: 1%) | 98%; 91% |

The one difference beyond seed noise is the 10% model (88.7% against 94.4%, one seed).

---

## 7. What changed versus the original scripts

| New file | Original | Changes |
|---|---|---|
| `common/tinypy_tokenizer.py` | `data_gen/tinypy_tokenizer.py` (byte-identical copies in 5 folders) | none; single copy, found through a `sys.path` entry |
| `common/eval_harness.py` | `evaluation/eval_harness.py` (identical in 3 folders) | none |
| `01_data/generate_training_snippets.py` | `data_gen/generate_training_snippets.py` | docstring (stale name `tinypy_skeleton_pipeline.py`); default `--percentages` is now the full sweep |
| `01_data/generate_eval_set.py` | `data_gen/generate_extentded_test.py` | renamed (typo, stale name `build_eval_10240.py`); default `--percentages` is now the full sweep instead of 0.5 and 50 |
| `01_data/tokenize_corpus.py` | `data_gen/tokenize_corpus.py` | imports from `common/`; default `--percentages` is now the full sweep |
| `02_training/train_stage1.py` | `training/train_test_stage01.py` | docstring (stale name `train_stage1.py`); imports from `common/`; adds `--grad-accum` (the paper's global batch on fewer GPUs, same gradient) and `--resume` (continue from the last shard checkpoint) |
| `03_evaluation/eval_checkpoint.py` | `evaluation/eval_sweep.py` | adds `--shard`, `--num-test` and `--no-traces` for the per-checkpoint curves; summary adds `shard` and `ood_paired_acc`; `--train-dir` becomes `--runs-dir` |
| `04_behavioral/failure_analysis.py` | `behavioral_investigation/failure_analysis.py` | docstring (stale name `analyze_failures.py`, and which column is the paper's number); default `--out-dir` |
| `05_xai/build_copy_probes.py` | `data_gen/build_probes.py` | renamed to match its own docstring; default seeds are all three; default paths |
| `05_xai/copy_score.py`, `ablate_heads.py`, `cumulative_ablation.py`, `force_heads.py` | `XAI/paper/*.py` | `--train-dir` becomes `--runs-dir` (old name still accepted). The default `--probe-dir` was wrong in the original (`../data/…` from `XAI/paper/`). **The random-head RNG is seeded with `stable_seed()` (CRC32)** instead of `hash(...)`, which Python salts per process. |
| `05_xai/aggregate.py` | the inline `python3 - <<EOF` blocks of `XAI/paper/run_*.sh` | one script for all four merges |
| `05_xai/memorisation_trap.py`, `memorisation_trap_summary.py` | — | new experiment (step 11); the name-pool code follows `behavioral_investigation/memorisation_check.py` and the probe definition follows `build_copy_probes.py` |
| `05_xai/name_decisions.py` | — | new experiment (step 12); the windowed teacher-forced forward and the name pools come from `memorisation_trap.py` |
| `hpc/*.sbatch`, `hpc/common.sh` | — | Slurm jobs for the cluster (data, one training, the analyses of one model) |
| `06_figures/make_figures.py` | — (no plotting code existed for Figs. 2–5 or Table 5) | new |
| `run_all.sh`, `config.sh` | `data_gen/*.sh`, `training/train_test_stage01_3_seeds.sh`, `evaluation/run_eval_sweep.sh`, `XAI/paper/run_*.sh` | one pipeline, one config, skip-if-done, output checks |

No computation was changed, apart from the random-control seeding and the new per-checkpoint evaluation mode. The memorisation trap and the name decisions are new code.

---

## 8. Caveats to keep in mind

- **Fig. 2 source.** The original 1–80% sweep was trained with `--skip-eval`, and no per-checkpoint evaluation of it exists in the tree. Step 4 is new code that rebuilds Fig. 2 from the paper's description. The 0.5% runs did evaluate during training, but at 8 GPUs and on the unconditional OOD metric.
- **Sec. 4.2 wording.** The paper's 91.2% and 93.7% are the pooled **name-should-end** share: any delimiter, '=' being the vast majority. The text says "instead of the delimiter (`=`)". The strict '=' share is 91.1% and 92.1%.
- **Name lengths.** The generator draws names of length 2–5 (`MIN_VAR_LENGTH = 2`). App. A.4.3 describes lengths 1–5 with every single letter included.
- **Deduplication** is within each skeleton file. App. A.5.3 describes one global hash set across train, validation and test. The test sets use different skeleton seeds but are not checked against the training set.
- **Precision.** Evaluation uses bf16 autocast; the XAI scripts run fp32 with TF32 off. Do not compare '=' accuracies across the two without saying so.
- **Training world size.** Every run here uses 4 GPUs, with the same global batch of 512. The original 0.5% seed runs used 8 GPUs, which gives identical maths but not identical bits.

## 9. Not covered (no code for it in the tree)

| Paper part | Status |
|---|---|
| Sec. 4.5, App. D, App. E.2 (StarCoder, 158M, CodeSearchNet tasks, mean ablation, forced attention) | no code in the tree |
| App. C (300M-snippet data-scaling run, Fig. 14; positional-encoding and tokenizer variants, Table 3) | no code in the tree; the paper says it used an earlier data version |
| Original seed (`run_stage1_pct0.5`) and seed 985673208 | extra models trained in the original project, not part of the paper's 3-seed analyses; not run here |
| Stage-2 fine-tuned models (`run_stage2_*`), divergence sets (`extended_testing.py`), the post-hoc memorisation check (`memorisation_check.py`; superseded by the trap, step 11) | not in the paper; left out |
| the separate exploratory XAI pipeline of the original project | not used by the paper; left out |
