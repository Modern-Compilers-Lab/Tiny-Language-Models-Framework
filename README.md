![Tiny Language Models Framework](.github/tinylmframework.png)

# Tiny Language Models Framework: CodeLab

A research framework designed as a free and accessible playground for formulating and testing hypotheses about transformer-based language models. Experiments start with small models trained on controlled synthetic programs, and the findings are then checked on models trained on real code and on larger pretrained models. The goal is to uncover fundamental properties and behaviors that may also arise in larger language models.

**CodeLab** is the new version of the framework. It replaces separate sets of scripts with one library and one way of running every experiment.

- [In short](#in-short): what CodeLab is and the five commands you need
- [Getting started](#getting-started): install it and run a first experiment, step by step
- [Add a new question](#add-a-new-question): step by step, with a complete example
- [Reproduce an existing result](#reproduce-an-existing-result)
- [TinyTracer](#tinytracer), [Other Models](#other-models) and [Interpretability](#interpretability): the details
- [Reference](#reference): commands, settings, library
- [Where the older experiments are now](#where-the-older-experiments-are-now)

## In short

**One question, one folder.** Each research question is a folder `codelab/questions/<topic>/<name>/` with two files:

| File | Contents |
| --- | --- |
| `README.md` | The question, the hypothesis, how the experiment works, how its results answer the question, how to run it, and the results |
| `experiment.py` | A short Python file: the settings at the top, `run(...)` for one cell of the experiment, and `summarize()` for the tables and figures |

A **cell** is one combination of settings, for example one model size and one training seed. The framework does the rest: it runs the cells here or on a cluster, skips the ones already finished, and saves every result as a CSV file in a separate results folder.

**Every question is run in the same way:**

```bash
cd codelab
python questions/<topic>/<name>/experiment.py --smoke --all     # 1. tiny version, on a CPU, to check that it works
python questions/<topic>/<name>/experiment.py --<setting> VALUE # 2. one cell (give every setting)
python questions/<topic>/<name>/experiment.py --all             # 3. every cell
python questions/<topic>/<name>/experiment.py --status          # 4. what is done, failed or not run
python questions/<topic>/<name>/experiment.py --summarize       # 5. tables and figures
```

**To add a question**, run `python -m codelab new mytopic/myquestion` and edit the two files it creates.

The existing questions are listed in [`codelab/questions/`](codelab/questions/). They cover tiny models trained on generated programs, 19M and 158M models trained on real code, and pretrained models.

## Research pipeline

<p align="center">
  <img src=".github/research_pipeline.png" width="1100" alt="Research pipeline: question, language definition, data generation, model training, model evaluation, and results" />
</p>

| Step | In CodeLab |
| --- | --- |
| 1. **Define a research question.** For example, can a model trace programs longer than those seen during training? | `python -m codelab new topic/name`, then write the question and the hypothesis in its `README.md` |
| 2. **Define the language and distributions.** Choose the allowed statements, the rules for names, and what differs between training and testing. | `codelab.data.tinypy` (programs), `codelab.data.names` (variable names) |
| 3. **Generate the data.** Synthesize programs, execute them to obtain reference traces, and split them. | `tinypy.generate(...)`, `train.pack(...)` |
| 4. **Train a model** and save checkpoints. | `models.new(...)`, `train.train(...)` |
| 5. **Evaluate** on in-distribution and out-of-distribution test sets. | `codelab.evaluate` |
| 6. **Analyze the results**: compare settings, look inside the model, draw the figures. | `summarize()`, `codelab.interp` |

## Getting started

### 1. Get the code

```bash
git clone -b CodeLab https://github.com/Modern-Compilers-Lab/Tiny-Language-Models-Framework.git
cd Tiny-Language-Models-Framework
```

### 2. Install

Python 3.10 or later is needed. A GPU is needed for real training, but not for the tests and the smoke runs.

Use a new environment: CodeLab needs `torch` 2.6 to 2.10 and `transformers` 5.5. The model hooks depend on the internals of `transformers`, and tests fail with newer versions.

```bash
python -m venv ~/codelab_env && source ~/codelab_env/bin/activate      # or a conda environment
pip install -e "codelab[models,test]" matplotlib
pip install -r release_2026/other_models/requirements.txt              # only for the names/ questions
```

### 3. Say where results and large files go

Both folders are outside the repository. Put them on a disk with space.

```bash
export CODELAB_RESULTS=~/codelab_results     # CSV files, figures, logs
export CODELAB_STORE=~/codelab_store         # generated datasets and trained models
export PYTHONHASHSEED=0                      # the same random choices in every run
```

This is enough to begin. To use a cluster, or data that you already have, write a [profile](#the-profile-folders-cluster-and-data) instead.

### 4. Check the installation

Run every CodeLab command from the `codelab/` folder of the repository.

```bash
cd codelab
python -m pytest tests                       # about 10 minutes on a CPU
```

Tests that need a model or a dataset that you do not have are skipped.

### 5. Run a first experiment

Try an existing question at its tiny size:

```bash
python questions/renaming/diversity_sweep_iclr/experiment.py --dry-run --all          # the list of its cells
python questions/renaming/diversity_sweep_iclr/experiment.py --smoke --all            # a tiny version of every cell, about 5 minutes
python questions/renaming/diversity_sweep_iclr/experiment.py --smoke --summarize
```

A cell that needs a checkpoint or a dataset that you do not have is reported as **skipped**, with the name of the missing item. It is not an error. Smoke results check only that the code runs: their numbers mean nothing, and they are never mixed with real results.

### 6. Read the results

Each run writes one folder, and `--summarize` writes one more:

```
~/codelab_results/<topic>/<name>/
    2026-12-18_101500_programs-100000_seed-1/    one cell
        accuracy.csv                             its results
        config.json                              the settings, the code version, the machine
        log.txt                                  everything it printed
        README.md, experiment.py                 copies of the files that were run
    2026-12-18_120000_summary/                   tables and figures over all the cells
```

## Add a new question

This example asks: *how many training programs does a small tracing model need?*

**1. Create the folder.**

```bash
cd codelab
python -m codelab new tutorial/training_size
```

This creates `questions/tutorial/training_size/` with a `README.md` and an `experiment.py` to fill in.

**2. Write the README first.** Fill in the question, the hypothesis, how the experiment works, and how its results answer the question. Do this before running anything, so that the result cannot change the question. Keep the section titles: a test checks that they are there. The `Status:` line says what has been run.

**3. Write the experiment.** This is the complete file:

```python
"""How many training programs does a small tracing model need? See README.md."""
from codelab import cli, models, profile, results, train
from codelab.data import names, tinypy
from codelab.data.tokenizers import TinyPyTokenizer
from codelab.evaluate import trace_exact_match

PROGRAMS = [10_000, 100_000]
SEEDS = [1, 2]
N_TEST = 200


def run(programs, seed):
    recipe, sizes, n_test = train.TINYTRACER.but(seed=seed, distributed="none"), {}, N_TEST
    if profile.smoke():                          # tiny sizes: only checks that the code runs
        programs, n_test = 40, 4
        sizes = dict(n_layer=2, n_head=4, n_embd=32)
        recipe = recipe.but(context=64, batch_sequences=8, micro_batch=8, total_steps=4, epochs=None, precision="fp32")
    # 1. Data: programs with their traces; names drawn from 10% of all possible names.
    data = list(tinypy.generate("alpha", n=programs + n_test, seed=0, names=names.coverage(0.1, seed=0)))
    test, training = data[:n_test], data[n_test:]
    # 2. Training, from random weights.
    tokenizer = TinyPyTokenizer()
    stream = train.pack(tinypy.to_texts(training, "trace"), tokenizer, results.folder() / "tokens",
                        eos_token_id=None, vocab_size=52)
    model = models.new("tinytracer-5.6m", vocab_size=52, seed=seed, **sizes)
    train.train(model, recipe, {"main": stream}, results.folder() / "model")
    # 3. Evaluation: the share of traces that are exactly right.
    scores = trace_exact_match(model, test)
    results.add("accuracy.csv", programs=programs, seed=seed, accuracy=scores.accuracy, n=scores.n)


def summarize():
    table = results.read("accuracy.csv", which="smoke" if profile.smoke() else "latest")
    summary = table.groupby("programs").accuracy.agg(["mean", "min", "max"]).reset_index()
    results.save("summary.csv", summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    cli(run, grid=dict(programs=PROGRAMS, seed=SEEDS), summarize=summarize, resources=dict(gpus=1, hours=1))
```

- The arguments of `run` are the settings of one cell. `grid` gives their values; here it makes 2 x 2 = 4 cells.
- `results.add` adds one row to a CSV file in the folder of the run. `results.read` gathers the rows of all the finished cells.
- `resources` is what a cluster job asks for.
- `profile.smoke()` is true with `--smoke`. Use tiny sizes there, so that the whole code can be tested on a CPU in seconds.

**4. Test it at the tiny size**, then run it:

```bash
python questions/tutorial/training_size/experiment.py --smoke --all
python questions/tutorial/training_size/experiment.py --programs 10000 --seed 1     # one cell
python questions/tutorial/training_size/experiment.py --all                         # the others
python questions/tutorial/training_size/experiment.py --summarize
```

**5. Write the results** in the README of the question: the numbers, whether they support the hypothesis, what they do not show, and the number of seeds. Then update the `Status:` line.

Some advice:

- To change a setting, add a value to the grid. Finished cells are not run again.
- If several cells need the same large dataset or model, put the function that builds it under `@stored` ([`codelab/codelab/store.py`](codelab/codelab/store.py)). It is then built once and reused.
- To start from something close to your question, copy the `experiment.py` of an existing question.

## Reproduce an existing result

1. Find the question in [`codelab/questions/`](codelab/questions/) and read its README. It says what is run, what a cell costs, and what we found.
2. Run it with `--smoke --all`.
3. Run it with `--all` (add `--on cluster` for one Slurm job per cell), then `--summarize`.
4. Compare your summary with the Results section of the README.

The trained models and the test sets are not distributed. Some questions have a setting that chooses how the result is obtained: `native` and `retrain` cells build everything from scratch, while `stored`, `legacy` and similar cells need the original checkpoints and are skipped without them.

To compare your own results with the numbers printed in our papers:

```bash
cp papers/tinylm/numbers_tinypy.csv my_check.csv      # or papers/iclr2027/...
python -m codelab audit my_check.csv --recheck --write
```

The command prints a count for each status and lists every mismatch. The columns `status`, `compared_against` and `audit_value` of `my_check.csv` then give the detail of each printed number. The statuses are `MATCHING EXACTLY`, `MATCHING WITH ROUNDING`, `WITHIN TOLERANCE` (a retrained model, close to the printed value), `MISMATCH`, `NOT RUN` (you have not run the question that the number comes from) and `NOT CHECKED`. The files in `papers/` hold the statuses of **our** runs: without `--recheck`, the command shows those and not yours.

## TinyTracer

TinyTracer is a controlled testbed for studying how small decoder-only transformers learn program behavior. It pairs synthetic Python programs with execution traces, so experiments can control the training distribution and test what happens when one property changes. The restricted language keeps training practical, while the stepwise trace makes it possible to locate a failure at a particular instruction, variable, or generated token.

### Data generation: Tiny-alpha and Tiny-beta

These are proper subsets of Python: they use Python syntax and execution semantics, with a restricted set of constructs that can be generated under precise rules.

| Language | Program constructs | What it lets us study |
| --- | --- | --- |
| **Tiny-alpha** | Integer assignments, arithmetic expressions, and nested `if` statements | Arithmetic, branching, nesting, program length, and variable naming |
| **Tiny-beta** | Tiny-alpha constructs plus bounded `for` loops | Repeated execution, loop variables, and interactions between loops and branches |

Both languages use integer values, simple assignments, addition or subtraction, and `<` / `>` comparisons. Expressions contain at most one arithmetic operation; floating-point values, multiplication, division, and remainder are excluded. Tiny-beta adds bounded loops whose index variables are kept separate from other assignments.

Generation rules control statement counts, nesting depth, integer ranges, arithmetic operators, and variable name length and diversity. Test sets can follow the training rules or deliberately change them to measure generalization. These settings belong to each experiment rather than defining one fixed dataset.

The generator first builds a statement skeleton, then instantiates it with concrete variables, values, and operators. Python tracing hooks collect instruction positions and variable states during execution; runtime filters reject exceptions or values outside the configured range. Hash-based deduplication removes repeated examples before the generated corpus is split into training, validation, and test sets.

In CodeLab:

```python
from codelab.data import names, tinypy

programs = tinypy.generate("beta", n=1000, seed=1)                          # names a, b, c, ...
programs = tinypy.generate("alpha", n=1000, seed=1,
                           names=names.coverage(0.1, seed=0))               # names from 10% of all names
programs[0].code, programs[0].target                                        # the program and its trace
```

The original generator scripts of the papers are also included, and can be called from CodeLab without any change (`codelab.data.tinypy.legacy`).

The custom tokenizer encodes identifier letters and number digits individually, while keeping keywords, operators, indentation, and trace markers as fixed tokens. Tiny-beta extends this vocabulary with loop keywords and parentheses. Prepared token IDs are stored in binary files for training.

### Code tracing task

The task is **TinyTracing**: given a program and its current execution state, predict the next annotated state. Each step repeats the full program, marks the instruction position with `@`, and records variable values after `$`; `#STEP` separates successive states. The model generates the next step token by token, feeding its predictions back into the context. Starting from the program prompt, this produces the complete execution trace.

Branches determine which lines are reached, and loops revisit earlier lines. Explicit instruction and variable annotations let us check the predicted state transitions and identify the first point where a trace diverges.

<p align="center">
  <img src="https://github.com/user-attachments/assets/65751d06-3185-4f20-82a0-ed28deb85862" width="650" alt="Code tracing example showing a Python program, instruction positions, and variable values across two loop iterations" />
</p>

The main evaluation measure is **exact-match accuracy over the full trace**: every step, variable value, instruction marker, and structural delimiter must match the reference. A correct final state alone does not count as a correct trace. The baseline evaluator records full-trace matches as `hard-accuracy` and separately records final-line matches among the remaining predictions as `soft-accuracy`.

In CodeLab this is `evaluate.trace_exact_match(model, programs)`.

### Training, evaluation, and research experiments

`models.new("tinytracer-21m", vocab_size=52, seed=1)` creates a compact GPT2-style decoder-only transformer; `tinytracer-5.6m` and `tinytracer-84m` are the other sizes. The settings of a training run are in one printable object, a **recipe**. `train.TINYTRACER` is the recipe of our tiny models, and `train.TINYTRACER.but(lr=5e-4)` is the same recipe with one change.

The questions on tiny models are in two topics:

- [`questions/tracing/`](codelab/questions/tracing/): robustness to distribution shifts, including changes in program structure, with model and tokenizer comparisons.
- [`questions/renaming/`](codelab/questions/renaming/): robustness to variable renaming. It compares training sets with different name diversity, and studies the attention heads that copy variable names.

## Other Models

The same questions are asked on larger models trained on real code.

### Models

| Model | How to get it | Parameters |
| --- | --- | ---: |
| Small StarCoder | `models.new("gpt_bigcode-19m", vocab_size=49152)` | 19.1M |
| Small StarCoder, 20 layers | `models.new("gpt_bigcode-19m-20l", vocab_size=49152)` | 18.9M |
| Small Llama | `models.new("llama-19m", vocab_size=49152)` | 18.3M |
| Small GPT-NeoX | `models.new("gpt_neox-19m", vocab_size=49152)` | 18.3M |
| StarCoder, 158M | `models.new("gpt_bigcode-158m", vocab_size=49152)` | 158.6M |
| Pretrained models | `model, tokenizer = models.load("Qwen/Qwen2.5-Coder-0.5B")` | any size that fits on your GPU |

`models.new` gives a new model with random weights. `models.load` takes a Hugging Face name or a local folder.

### Training datasets

The models of the `names/` questions are trained on CodeSearchNet, The Vault, or CodeParrot. [`questions/names/models_19m`](codelab/questions/names/models_19m) downloads and prepares the data and trains the models. See [training datasets](release_2026/other_models/docs/datasets.md) for the download sizes and filters.

### Benchmarks and evaluation

Seven standard benchmark routes evaluate different aspects of code modeling:

| Benchmark | Task | Main metrics | Optional fine-tuning |
| --- | --- | --- | --- |
| CodeXGLUE PY150 | Python lexical token completion | Token accuracy | Yes |
| CodeXGLUE Cloze-all | Rank masked identifier candidates | Accuracy | No |
| CodeXGLUE Cloze-max/min | Choose a masked `max` or `min` | Accuracy | No |
| BIFI | Repair syntax errors | Repair accuracy, error groups | Yes |
| ManyTypes4Py | Rank type annotations | Exact match at 1/5/10, MRR at 10, parametric match | Yes |
| CRUXEval-I | Find inputs producing a given output | pass@1, pass@5 | No |
| CRUXEval-O | Predict a function call's output | pass@1, pass@5 | No |

They are run by [`questions/names/benchmarks_19m`](codelab/questions/names/benchmarks_19m). See the [benchmark guide](release_2026/other_models/docs/benchmarks.md) and the [metrics guide](release_2026/other_models/docs/metrics.md).

### Variable-renaming experiments

These experiments study why code models fail when local variables are renamed.

| Topic | Contents |
| --- | --- |
| [`questions/realcode/`](codelab/questions/realcode/) | 19M models trained on original code or on code with more varied variable names: retention of correct answers after renaming, and copy heads |
| [`questions/names/`](codelab/questions/names/) | Why the copy heads fail on renamed names, which name conditions matter, which weights have to change, and reference tokens in four languages |
| [`questions/largescale/`](codelab/questions/largescale/) | The 158M models and pretrained models |

The `names/` questions run the code of [`release_2026/other_models/`](release_2026/other_models/docs/README.md) from CodeLab.

## Interpretability

`codelab.interp` looks inside a model with three operations: record activations, edit them, and read out their effect on the prediction.

```python
from codelab import interp

pattern = interp.record(model, ids, ["L1.attn.head0.pattern"])                # 1. record
logits = interp.run(model, ids, edits=[interp.Zero("L1.attn.head0.output")])  # 2. remove a head
effects = interp.logit_attribution(model, ids, [5], correct=[answer_id])      # 3. read out
```

Ready-made analyses are in `codelab.interp.methods`: copy scores, head ablations with random controls, forced attention, activation patching, and attribution tables.

## Reference

### Options of every experiment

| Option | Effect |
| --- | --- |
| `--<setting> VALUE` | Run one cell. Every setting is needed, unless `--all` is also given |
| `--all` | Run every cell. With some settings given, run every cell that matches them |
| `--on cluster` | Run the cells as jobs, with an executor of your profile |
| `--smoke` | Tiny sizes, to check that the code runs |
| `--status` | Show the state of every cell |
| `--summarize` | Make the tables and figures |
| `--dry-run` | Show what would be run |
| `--again` | Also run the cells that are already finished |
| `--fresh` | Build the stored datasets and models again |

| Other command | Effect |
| --- | --- |
| `python -m codelab new topic/name` | Create a question |
| `python -m codelab runs topic/name --all` | List the runs of a question, including failed ones |
| `python -m codelab store ls` | List the stored datasets and models |
| `python -m codelab audit FILE --recheck` | Compare the numbers printed in a paper with your results |

### The profile: folders, cluster and data

A profile is a JSON file that describes your machine. Copy [`codelab/codelab/profiles/example.json`](codelab/codelab/profiles/example.json), edit it, and set `export CODELAB_PROFILE=/path/to/my_profile.json`.

| Key | Contents |
| --- | --- |
| `results`, `store` | The two folders of step 3 above |
| `executors` | How to submit jobs. Set the account, the partition and the GPU option of your Slurm cluster; `setup` is a list of shell commands run at the start of each job, for example to activate the environment |
| `paths` | Where existing data and checkpoints are, by name. A question that needs a missing one tells you its name. Remove the examples that you do not use |

### Library

| Module | Job |
| --- | --- |
| `codelab.data` | Generated and real-code datasets, tokenizers, variable renaming |
| `codelab.models` | Tiny decoders, small StarCoder-style models, Hugging Face models |
| `codelab.train` | One training loop and the named recipes |
| `codelab.evaluate` | Code-tracing accuracy, real-code tasks, benchmarks |
| `codelab.interp` | Copy scores, head removal, attention forcing, patching |
| `codelab.results`, `codelab.store` | Result files, and large outputs that are built once |
| `codelab.audit` | Comparison of printed numbers with results |

More details are in [`codelab/README.md`](codelab/README.md), and each module starts with a description and examples.

## Where the older experiments are now

| Earlier code | In CodeLab |
| --- | --- |
| [`release_2026/dry_framework/`](release_2026/dry_framework/README.md) | `codelab.data.tinypy`, `codelab.train`, `codelab.evaluate` |
| [`release_2026/research_question_1/`](release_2026/research_question_1/README.md) | [`questions/tracing/`](codelab/questions/tracing/) |
| [`release_2026/research_question_2/`](release_2026/research_question_2/README.md) | [`questions/renaming/`](codelab/questions/renaming/) |
| [`release_2026/other_models/`](release_2026/other_models/docs/README.md) | [`questions/names/`](codelab/questions/names/): [`codelab/new_experiments.txt`](codelab/new_experiments.txt) gives the place of each experiment |

The earlier code is still in the repository, and its own guides still apply.

## Repository layout

| Location | Contents |
| --- | --- |
| [`codelab/`](codelab/README.md) | CodeLab |
| [`codelab/questions/`](codelab/questions/) | The research questions |
| `codelab/codelab/` | The library |
| `codelab/tests/` | The tests |
| `codelab/papers/` | The numbers printed in our papers, for `codelab audit` |
| [`release_2026/`](release_2026/README.md) | The previous release: TinyTracer baseline, research questions 1 and 2, and Other Models |
| [`release_2025/`](release_2025/) | Earlier research projects and their shared datasets |
| [`code_tracing_demo/`](code_tracing_demo/) | Earlier code tracing demonstration pipeline |

Generated datasets, checkpoints, and evaluation outputs are created by the workflows and are not included in the repository.

## Contact

For any questions, please refer to the documentation or open an issue. The maintainers are:

- Zakaria Soualah Mohammed
- Ibrahim Aboud
- Younes Boukacem
- Hodhaifa Benouaklil
- Riyadh Baghdadi

## License

The earlier code of this repository (`release_2025/`, `release_2026/`, `code_tracing_demo/`) is licensed under the MIT License. See the [LICENSE](https://opensource.org/license/mit) website for details. No license has been chosen yet for `codelab/`.

# Acknowledgements

This work was supported in part through the NYU IT High Performance Computing resources, services, and staff expertise.
