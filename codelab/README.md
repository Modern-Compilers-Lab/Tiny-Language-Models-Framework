# CodeLab

One framework for experiments on code language models: tiny models trained from scratch on
generated programs (TinyPy), small models trained on real code, and pretrained models up to 7B.

CodeLab reproduces the experiments of our papers on renamed variables and on tiny language models.
Each experiment is one folder with a README and a short Python file. Where a published result was
produced by an older script, CodeLab can run that script unchanged and compare the numbers.

New here? Start with the [README of the repository](../README.md): it explains the framework step by step.

## The idea in one paragraph

A research question is a folder `questions/<topic>/<name>/` with two files. `README.md` holds the
question, the hypothesis, how the experiment works and how its results answer the question.
`experiment.py` is a short Python file: settings at the top, `run(...)` for one cell of the
experiment, `summarize()` for figures and tables, and `cli(...)` at the end. Results are plain
CSV files written automatically to a separate results folder with the same structure as
`questions/`, one folder per run, together with a `config.json` saying what produced them.

```bash
pip install -e "codelab[models]"             # from the repository root, in a new environment
export CODELAB_RESULTS=~/codelab_results CODELAB_STORE=~/codelab_store
cd codelab                                   # run every command from this folder
python -m codelab new mytopic/myquestion     # creates README.md and experiment.py
python questions/mytopic/myquestion/experiment.py --seed 1      # one cell
python questions/mytopic/myquestion/experiment.py --all         # every cell
python questions/mytopic/myquestion/experiment.py --summarize
```

## Library

| Module | Job |
|---|---|
| `codelab.results` | `add`, `save`, `read`: CSV files in the current run's folder |
| `codelab.runs` | run folders, `config.json`, logs (used by `cli`) |
| `codelab.store` | `@stored`: large outputs (datasets, checkpoints) computed once and reused |
| `codelab.cli` | the command line of every experiment |
| `codelab.executors` | run cells here, as Slurm jobs, or on GPU lanes of a machine without Slurm |
| `codelab.data` | generated and real-code datasets, tokenizers, variable renaming |
| `codelab.models` | tiny decoders, small StarCoder-style models, Hugging Face models |
| `codelab.train` | one training loop and the named recipes of the papers |
| `codelab.evaluate` | code-tracing accuracy, real-code tasks, benchmarks |
| `codelab.interp` | copy scores, head removal, attention forcing, patching |
| `codelab.audit` | compare the printed numbers of a paper with the results of the runs |

Tests: `python -m pytest tests`, from this folder (about 10 minutes on a CPU).

## Reproducing a result

1. Set the results, storage and cluster settings: copy `codelab/codelab/profiles/example.json`, edit it, and set
   `CODELAB_PROFILE` to the copy.
2. Open the folder of the question in `questions/`. Its README says what is run, what each cell costs, and
   which numbers to expect.
3. Try it first with `--smoke`, which runs a tiny version on a CPU: `python experiment.py --smoke --all`.
   Cells that need a dataset or a checkpoint that you do not have are reported as skipped.
4. Run it with `--all` (add `--on cluster` for one Slurm job per cell), then `--summarize`.

The trained models and the test sets are not distributed. Experiments marked `retrain` or `native` build
everything from scratch; `stored` and `legacy` cells need the original checkpoints.
