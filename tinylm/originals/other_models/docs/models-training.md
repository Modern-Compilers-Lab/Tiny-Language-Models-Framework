# Models and training

The presets build small Hugging Face causal models with random weights. They
are architecture variants of StarCoder, Llama and GPT-NeoX; a model name does not
load pretrained weights. To use saved weights, supply a checkpoint explicitly.

| Model | `--arch` | Parameters | Default dataset | Small context |
| --- | --- | ---: | --- | ---: |
| Small StarCoder | `gpt_bigcode` or `starcoder` | 18,919,552 | CodeSearchNet | 8,192 |
| Small Llama | `llama` | 18,292,416 | CodeSearchNet | 1,024 |
| Small GPT-NeoX | `gpt_neox` or `gpt-neox` | 18,334,848 | The Vault | 1,024 |

These counts use the default 49,152-token vocabulary and small configurations.
All three use width 192, 20 layers, 3 heads and tied embeddings. StarCoder uses
multi-query attention and learned positions. Llama uses rotary positions and
RMSNorm. GPT-NeoX uses partial rotary positions and parallel residuals.

The JSON `scale` field also accepts `large`: width 768, 20 layers and 12 heads.
Its context is 2,048 for Llama/NeoX and 8,192 for StarCoder. A JSON `model` object
can override `hidden`, `layers`, `heads` and `context`. For StarCoder it also takes
`multi_query` (default `true`); `false` gives every head its own key and value. These
overrides affect fresh models; a loaded checkpoint supplies its own architecture and
context.

## Training recipes

The defaults live in [`configs/`](../configs/). The CLI starts with the selected
architecture's small recipe, overlays `--config`, then applies explicit command
options. Supply `--data` when selecting a particular prepared file.

```powershell
python tinylm/originals/other_models/run.py train --config tinylm/originals/other_models/configs/llama-small.json --data tinylm/originals/other_models/runs/csn-prepared/data/codesearchnet.jsonl --run tinylm/originals/other_models/runs/llama
```

Without an explicit file, `train` looks in `<data-run>/data/<dataset>.jsonl`.
`--data-run` defaults to `other_models/runs/datasets`; a missing file triggers
complete preparation. An explicit `--dataset` changes the default corpus and
supersedes a recipe's `data` field unless `--data` is also supplied.

| Field | Default | Meaning |
| --- | --- | --- |
| `arch` | Required | Model family |
| `scale` | `small` | Architecture preset |
| `dataset` | Model default | Corpus selection/provenance |
| `data` | Selected by CLI | Training JSONL path |
| `tokenizer` | `bigcode/tiny_starcoder_py` | Hugging Face ID or local tokenizer directory |
| `pretrained` | Unset | Existing checkpoint for weight continuation |
| `train_only` | Unset | Parts to train, the rest frozen: `qk`, `ov`, `mlp`, `embeddings`, `norms` (CLI: `--train-only qk+ov`); needs `weight_decay` 0 |
| `steps` | 20,000 | Optimizer updates |
| `batch_size` | 16 | Sequences per update |
| `micro_batch` | 1 | Sequences per forward/backward pass |
| `max_len` | 320 | Token truncation length, capped by model context |
| `lr` | 0.0003 | Learning rate after warmup |
| `warmup` | 2,000 | Linear warmup updates; zero disables warmup |
| `seed` | 2 | Model initialization and data-order seed |
| `save_every` | 2,000 | Intermediate model/tokenizer checkpoint interval |
| `shuffle_buffer` | 1,024 | Maximum tokenized documents buffered for shuffling |
| `device` | `auto` | CPU or CUDA |
| `precision` | `float32` | `float32`, `bfloat16` or `float16` autocast; `auto` picks bfloat16, float16 on GPUs without it, float32 on CPU |
| `threads` | 4 | PyTorch CPU threads |
| `gradient_checkpointing` | `false` | Reduce activation memory during training |
| `packed` | Unset | Folder written by `pack`; see below |
| `schedule` | `constant` | `constant`, or `cosine` decay after warmup |
| `final_lr_ratio` | 0.1 | Cosine schedule: final rate as a share of `lr` |
| `betas` | `[0.9, 0.999]` | AdamW betas |
| `weight_decay` | 0.01 | AdamW weight decay |
| `exclude_1d_from_decay` | `false` | No weight decay on norm weights and biases |
| `dropout` | Model default | Dropout of a fresh model |
| `eval_blocks` | 0 | Packed blocks held out for a validation loss |

Field names in JSON use underscores; CLI options use hyphens. `scale`, `model`,
`shuffle_buffer`, `gradient_checkpointing` and the fields after it except `packed`
are JSON settings. The rest of the
training options are listed by `train --help`.

`batch_size` must be divisible by `micro_batch`. The trainer accumulates gradients
across that many microbatches and clips gradients at 1.0. Without `packed` it cycles
over the JSONL with a bounded shuffle buffer, truncating each document to `max_len`.
This is a single-device trainer.

## Packed training

`pack` tokenizes a prepared JSONL once into `tokens.bin`, with every document ended
by EOS, and saves the tokenizer next to it:

```powershell
python tinylm/originals/other_models/run.py pack --data tinylm/originals/other_models/runs/datasets/data/codeparrot.jsonl --run tinylm/originals/other_models/runs/codeparrot-packed --workers 8
```

With `--packed` (or `packed` in the recipe), training cuts these tokens into blocks
of `max_len`, so no token is truncated or padded, and reads them in a new random
order each epoch. The last `eval_blocks` blocks are never trained on; their mean loss
is logged at every checkpoint and stored as `eval_loss` in the report. The blocks
read at a step depend only on the step, so a packed run saves its model, optimizer
and random state every `save_every` steps in `checkpoints/last/`, and `--resume`
with the same options continues from there.

## StarCoder on CodeParrot

[`configs/starcoder-codeparrot.json`](../configs/starcoder-codeparrot.json) trains the
small GPT-BigCode preset (hidden 192, 20 layers, 3 heads, multi-query attention) with
context 1024, which gives 17.5M parameters. It follows `bigcode/tiny_starcoder_py`
where that recipe is public and departs from it where a model nine times smaller
gains little:

| | tiny_starcoder_py (158.6M) | This recipe (17.5M) |
| --- | --- | --- |
| Context, tokenizer | 1024, original | Same |
| Data | CodeParrot-clean, 10.49B tokens | Same, after `prepare` removes duplicates and benchmark functions |
| Tokens per step | 262,144 | Same (256 × 1024) |
| Steps | 40,000, about one epoch | 20,000, about half an epoch (5.24B tokens) |
| Learning rate | Not published | 2e-3, 1,000 warmup steps, cosine down to 10% |
| Optimizer | Not published | AdamW (0.9, 0.95), weight decay 0.1 except norms and biases, clipping 1.0 |
| Dropout | Not published | 0 |
| Precision | Not published | bfloat16 on A100, float16 on V100 |

Why these values:

- **Steps.** 5.24B tokens is already 300 tokens per parameter, 15 times the
  compute-optimal amount for this size. The second half-epoch would cost as much
  again for an estimated 0.1 nats. To train the full epoch anyway, set `steps` to
  40,000 before the run starts; the schedule depends on `steps`, so a finished or
  resumed run cannot be extended.
- **Learning rate and batch.** The DeepSeek LLM scaling fits give about 2e-3 and
  170k tokens per step for this compute (about 4e17 FLOPs). The batch stays at
  262,144 tokens, close to that and the same as the reference model.
- **Dropout 0.** Less than one epoch means almost no repeated data, so dropout only
  slows learning. It also saves GPU memory.
- **Packing.** Files average about 2,600 tokens. Truncating each one to 1024, as the
  unpacked trainer does, would discard most of the data.

Held-out loss is logged every 500 steps (`eval_loss` in `logs/training.jsonl`),
together with `tokens_per_second` and `gpu_peak_gib`.

## Running on the HPC

[`hpc/`](../hpc/) holds one Slurm job per stage. Submit the whole pipeline from the
repository root; each job starts once the jobs it reads from have finished:

```bash
bash tinylm/originals/other_models/hpc/submit.sh
```

| Job | Does | CPUs | RAM | GPU | Time limit |
| --- | --- | --- | --- | --- | --- |
| `1_data` | Download, prepare and pack CodeParrot (internet) | 16 | 32G | None | 12 h |
| `2_train` | Train the recipe above | 4 | 16G | 1, 24 GB or more | 12 h, requeues itself |
| `3_inputs` | Experiment corpus, training-name lexicon, ClozeTest (internet) | 2 | 16G | None | 8 h |
| `4_experiments` | Array of 11 tasks: the 9 suite entries, A3, A4 and ID-to-ID together, then the QK experiments | 4 | 16G | 1 each, 24 GB or more | 12 h |

Training peaks at about 16 GiB of GPU memory and 2 GiB of RAM. Among the experiments,
the variable-misuse scoring in `bench` peaks near 18 GiB (batch 128, as in the paper);
the others stay under 4 GiB. Slurm cannot reserve an amount of GPU memory, only a GPU,
so both jobs need a GPU with at least 24 GB. The GPU jobs ask for
`--constraint=a100|h100|h200`: the current PyTorch wheels are built for CUDA 13, which
no longer supports the V100. Ten minutes before the time limit, `2_train` saves its state, requeues
itself and resumes, so the 12-hour limit does not bound the training time.

Every job skips the steps whose outputs already exist, so rerunning a failed job
or `submit.sh` continues where it stopped. Outputs go to the folders in
`paths.json`; point them at scratch storage (about 90 GB in all) by editing that
file or by setting `OTHER_MODELS_PATHS` to another copy. The two GPU jobs run on
the `condo` partition with QOS `c2`; the CPU jobs use the default partition. The
conda environment is set in `hpc/common.sh`: export `CONDA_ACTIVATE` (the cluster's
conda `activate` script) before submitting, or `SKIP_MODULES=1` to use the current one. Set `EXTRA`
to add options to every experiment, for example `EXTRA="--limit 30"` for a short
check.

## Continue from saved weights

```powershell
python tinylm/originals/other_models/run.py train --arch llama --pretrained tinylm/originals/other_models/runs/llama/model --tokenizer tinylm/originals/other_models/runs/llama/model --data tinylm/originals/other_models/runs/csn-prepared/data/codesearchnet.jsonl --steps 100 --warmup 0 --run tinylm/originals/other_models/runs/llama-continued
```

Use the checkpoint's tokenizer. Vocabulary and architecture mismatches are
rejected. This starts a new optimizer and schedule from saved weights. To continue
an interrupted packed run instead, use `--resume` (see above).

Final weights and tokenizer files go in `model/`. Intermediate checkpoints go in
`checkpoints/step-N/`; the training report is `results/training.json`. A completed
output cannot be overwritten by another training command.

## Load and generate

```powershell
python tinylm/originals/other_models/run.py generate --model tinylm/originals/other_models/runs/llama/model --prompt 'def add(a, b):' --max-new-tokens 32 --local-files-only
```

Generation is greedy. Prompt plus generation budget must fit the model context.
The Python interfaces are `build_config`, `build_model`, `load_model` and
`HFModel` in [`models.py`](../models.py). `load_model` returns the model and
tokenizer; `HFModel` supplies the prediction/scoring methods used by benchmarks.

[Benchmark fine-tuning](benchmarks.md#optional-fine-tuning) uses the same trainer
but obtains architecture and tokenizer from the source checkpoint. BIFI and
ManyTypes4Py mask prompt loss and append EOS to complete targets; PY150 uses
ordinary causal training. Each fine-tune saves a separate checkpoint.
