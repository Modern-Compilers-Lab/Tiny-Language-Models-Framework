# Commands

From the repository root, use:

```powershell
python tinylm/originals/other_models/run.py COMMAND [options]
```

Append `--help` to an action for its current parser options. The tables below
describe the workflows; the linked guides cover recipes and output files.

## Training and inference

| Action | Required selection | Main options |
| --- | --- | --- |
| `list` | None | Lists model defaults, dataset repositories and tokenizer |
| `download` | `--dataset` or `--arch` | `--run`, `--revision`, `--dry-run`, `--max-files`, repeatable `--allow-pattern` |
| `prepare` | `--dataset` or `--arch` | `--run`, `--cache`, `--reference-cache`, `--n-docs`, `--max-files`, `--workers`, repeatable `--exclude-repo` |
| `pack` | `--data` | `--run`, `--tokenizer`, `--workers`, `--limit` |
| `train` | Architecture through `--arch` or `--config` | `--data`, `--data-run`, `--dataset`, `--tokenizer`, `--pretrained`, `--packed`, `--resume`, training budgets |
| `generate` | `--model`, `--prompt` | `--max-new-tokens`, `--device`, `--local-files-only` |

`download` and `prepare` default to `other_models/runs/datasets`.
`train` defaults to `other_models/runs/<arch>`. Explicit paths make separate
preparation and training runs easier to track. `--dataset all` selects every
training corpus for downloading/preparation.

### Output folders

`other_models/paths.json` sets the folders used when no path is given:

| Key | Default | Used by |
| --- | --- | --- |
| `datasets` | `runs/datasets` | `download --run`, `prepare --run`, `train --data-run` |
| `models` | `runs` | `train`, which writes to `<models>/<arch>` |
| `benchmarks` | `runs/benchmarks` | ClozeTest download of `experiment prepare` |
| `experiments` | `experiments/robustness_to_variable_renaming/runs` | `experiment mechanistic` and `suite`, which write to `<experiments>/<timestamp>` |

Relative paths start at `other_models/`. Absolute paths, `~` and environment
variables such as `$SCRATCH/runs` also work. The environment variable
`OTHER_MODELS_PATHS` can name another file of the same form, for example one per
cluster. `experiment prepare` looks for a
local CodeSearchNet download in all of these folders and in `other_models/runs`.
An option on the command line always wins. Commands that require `--run`, such as
the benchmark commands, have no default and write where `--run` says.

See [datasets](datasets.md) and [models and training](models-training.md).

## Benchmark commands

| Action | Required arguments | Main options |
| --- | --- | --- |
| `benchmark list` | None | Lists protocols and fine-tuning availability |
| `benchmark download` | `--benchmark`, `--run` | `--max-download-mb`; `--benchmark all` is supported |
| `benchmark prepare` | `--benchmark`, `--run` | `--source`, `--limit` or `--full`, `--include-train` or `--test-only`, `--version`, `--max-download-mb` |
| `benchmark finetune` | `--data`, `--model`, `--config`, `--run` | Writes a new model checkpoint |
| `benchmark evaluate` | `--data`, `--model`, `--run` | `--limit`, `--device`, `--dtype`, `--batch`, `--max-len`, `--max-new-tokens`, `--finetune-config` |

`benchmark prepare --benchmark all` supports automatic downloads; `--source`
requires one benchmark. In `evaluate`, `--data` is the prepared benchmark
directory with `manifest.json`, rather than the parent run.

`benchmark evaluate` defaults to `--device auto`, float32, batch 4 and context 1,024.
It selects CUDA when available and otherwise CPU. Use `--device cpu` or
`--device cuda` to override this selection. Fine-tuning uses the `device` field in its recipe.

Generation options for evaluation are `--samples`, `--temperature`, `--top-p`,
`--seed` and `--timeout`. ManyTypes4Py can use `--type-vocabulary` when a vocabulary
was not built from TRAIN. See [benchmarks](benchmarks.md).

## Experiment commands

Each action below follows `experiment` and runs one script of the
variable-renaming experiment in a new process with `PYTHONHASHSEED=0`. Options
after the action go to the script; `experiment ACTION --help` lists them.

| Action | Required arguments | Purpose |
| --- | --- | --- |
| `list` | None | List the actions and their scripts |
| `lexicon` | `--input`, `--output` | Names and token counts of the training data, for `--lexicon` |
| `prepare` | `--out` | Evaluation corpus (`--n`) and optional ClozeTest cache (`--cloze`, which needs `--lexicon`) |
| `transform` | `--input`, `--output` | Training set for `--mode plain`, `halfvar`, `highdiv`, `slots` or `slotsall` |
| `tasks` | `--model`, `--corpus`, `--run`, `--group` | Identifier reproduction (`idrep`) or misuse localization and ClozeTest (`bench`) |
| `nonidentifier` | `--model`, `--corpus`, `--run` | Appendix D.5 non-identifier accuracy and retention |
| `misuse-detection` | `--model`, `--corpus`, `--run` | Appendix D.5 two-way misuse detection |
| `copy-score` | `--model`, `--corpus`, `--run` | Figure 7A copy score |
| `zero-ablation` | `--model`, `--corpus`, `--run` | Zero ablation of k = 1..`--kmax` heads |
| `mean-ablation` | `--model`, `--corpus`, `--run` | Figure 7B mean ablation |
| `forced-attention` | `--model`, `--corpus`, `--run` | Table 6 forced attention for `--ks` |
| `first-error` | `--model`, `--corpus`, `--run` | Appendix E.2 paired first-error positions |
| `mechanistic` | `--model`, `--corpus`, `--run` | The four mechanistic protocols in one run |
| `id-to-id` | `--model`, `--corpus`, `--lexicon`, `--run` | Renaming to training names against OOD names |
| `qk-ov` | `--model`, `--corpus`, `--lexicon`, `--run` | A3: copy heads failing to find a name or to write it |
| `upstream` | `--model`, `--corpus`, `--lexicon`, `--run` | A4: path patching into the keys and queries of copy heads |
| `qk-failure` | `--model`, `--corpus`, `--lexicon`, `--run` | QK1-QK5: why copy heads attend to the wrong position |
| `pointer` | `--model`, `--corpus`, `--lexicon`, `--run` | Copy heads as a pointer over variables; attention edits with and without the answer |
| `pointer-probe` | `--model`, `--corpus`, `--lexicon`, `--run` | A head trained on the frozen stream, against the real heads |
| `conflict` | `--model`, `--corpus`, `--lexicon`, `--run` | The same items with original, familiar, unseen and exchanged names; which variable is chosen when the name and the structure disagree |
| `continuation` | `--model`, `--corpus`, `--lexicon`, `--run` | The copy heads one token after a name has begun, where it can be matched, next to the token before it |
| `alias` | `--model`, `--corpus`, `--lexicon`, `--run` | A wrapper that renames local variables to letters, generic names or reference tokens before the model reads the code |
| `functions` | `export --out` or `build --input --languages --arm --out` | Functions of several languages from CodeSearchNet; training files with reference tokens (`handles`), random names (`random`), both (`mixed`) or unchanged (`plain`) |
| `adapt` | `--model`, `--data`, `--out` | Low-rank adaptation of a model of any architecture; `--slots` adds the reference tokens |
| `crosslang` | `--model`, `--data-dir`, `--out` | Uses of local variables in Python, JavaScript, Java and Go under several namings and through reference tokens |
| `suite` | `--model`, `--corpus`, `--run` | Every paper entry point, each in its own process |
| `report` | `--runs`, `--out` | Mean and sample SD over seeds of `mechanistic` runs, by `--arm` |
| `toy` | `--run` | All mechanistic protocols on small random models |

Every action with `--model` also needs `--lexicon LEXICON`, so that OOD names are
checked against the training data, or `--allow-seen-names` for the paper's renaming
(see [variable renaming](variable-renaming.md#1-record-the-training-names)).
`adapt` and `crosslang` are the exceptions: they work on published models, whose
training data is not known, and draw their unseen names as random letters that
differ from every word of the function.

`--model` accepts a training run directory or a Hugging Face model directory.
The analyses default to 2,000 functions, context 320, batch 16 and `--device cpu`;
`--device auto` or `cuda` selects a GPU. `--limit N` keeps the first N functions,
and `--config` reads defaults from a JSON file such as the experiment's
`paper.json`. The tasks default to `--device auto`.

See [variable renaming](variable-renaming.md) for complete command sequences.
