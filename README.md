![Tiny Language Models Framework](.github/tinylmframework.png)

# TinyLM: Tiny Language Model Framework

A research framework designed as a free and accessible playground for formulating and testing hypotheses about transformer-based language models. Experiments start with small models trained on controlled synthetic programs, and the findings are then checked on models trained on real code and on larger pretrained models. The goal is to uncover fundamental properties and behaviors that may also arise in larger language models.

This version replaces the separate sets of scripts of the earlier releases with one library and one way of running every experiment.

- [In short](#in-short): what TinyLM is, and the five commands you need
- [Getting started](#getting-started): install it and run a first experiment, step by step
- [Add a new question](#add-a-new-question) and [reproduce an existing result](#reproduce-an-existing-result)
- [TinyTracer](#tinytracer): tiny models that trace generated programs
- [Other Models](#other-models): small models of real code, benchmarks, variable renaming
- [Interpretability](#interpretability)
- [Where the older experiments are now](#where-the-older-experiments-are-now)

**The complete guide is in one file: [`tinylm/DOCUMENTATION.md`](tinylm/DOCUMENTATION.md).** It explains the structure of the framework, every command and option, how to create an experiment, which models, datasets and benchmarks are supported, how to add others, and how to contribute.

## In short

**TinyLM is a framework for experiments on decoder-only transformer language models**, the architecture of GPT, Llama and StarCoder. It covers the whole experiment: generate or download the data, train a model or load a pretrained one, evaluate it, look inside it, and summarize the results in tables and figures. The models go from tiny ones, trained in a few hours on one GPU, to pretrained models with billions of parameters.

It has two main parts:

- **The library** (`tinylm/tinylm/`) has the common pieces: `data` (programs, real code, variable renaming), `models`, `train`, `evaluate` and `interp` (interpretability). It also runs the experiments, on your machine or on a cluster, and stores their results.
- **The questions** (`tinylm/questions/`) are the experiments. Each one studies one research question, and uses the library, so its code is short.

**One question, one folder.** Each research question is a folder `tinylm/questions/<topic>/<name>/` with two files:

| File | Contents |
| --- | --- |
| `README.md` | The question, the hypothesis, how the experiment works, how its results answer the question, how to run it, and the results |
| `experiment.py` | A short Python file: the settings at the top, `run(...)` for one cell of the experiment, and `summarize()` for the tables and figures |

A **cell** is one combination of settings, for example one model size and one training seed. The framework does the rest: it runs the cells here or on a cluster, skips the ones already finished, and saves every result as a CSV file in a separate results folder.

**Every question is run in the same way:**

```bash
cd tinylm
python questions/<topic>/<name>/experiment.py --smoke --all     # 1. tiny version, on a CPU, to check that it works
python questions/<topic>/<name>/experiment.py --<setting> VALUE # 2. one cell (give every setting)
python questions/<topic>/<name>/experiment.py --all             # 3. every cell
python questions/<topic>/<name>/experiment.py --status          # 4. what is done, failed or not run
python questions/<topic>/<name>/experiment.py --summarize       # 5. tables and figures
```

**To add a question**, run `python -m tinylm new mytopic/myquestion` and edit the two files it creates.

The existing questions are listed in [`tinylm/questions/`](tinylm/questions/), and `python -m tinylm list` prints them with the supported models, datasets and benchmarks. They cover tiny models trained on generated programs, 19M and 158M models trained on real code, and pretrained models.

## Getting started

### 1. Get the code

```bash
git clone https://github.com/Modern-Compilers-Lab/Tiny-Language-Models-Framework.git
cd Tiny-Language-Models-Framework
```

### 2. Install

Python 3.10 or later is needed. A GPU is needed for real training, but not for the tests and the smoke runs.

Use a new environment: TinyLM needs `torch` 2.6 to 2.10 and `transformers` 5.5. The model hooks depend on the internals of `transformers`, and tests fail with newer versions.

```bash
python -m venv ~/tinylm_env && source ~/tinylm_env/bin/activate      # or a conda environment
pip install -e "tinylm[all]"
```

### 3. Say where results and large files go

Both folders are outside the repository. Put them on a disk with space.

```bash
export TINYLM_RESULTS=~/tinylm_results     # CSV files, figures, logs
export TINYLM_STORE=~/tinylm_store         # generated datasets and trained models
export PYTHONHASHSEED=0                      # the same random choices in every run
```

This is enough to begin. To use a cluster, or data that you already have, write a [profile](tinylm/DOCUMENTATION.md#6-the-profile-folders-cluster-and-data) instead.

### 4. Check the installation

Run every TinyLM command from the `tinylm/` folder of the repository.

```bash
cd tinylm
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
~/tinylm_results/<topic>/<name>/
    2026-12-18_101500_programs-100000_seed-1/    one cell
        accuracy.csv                             its results
        config.json                              the settings, the code version, the machine
        log.txt                                  everything it printed
        README.md, experiment.py                 copies of the files that were run
    2026-12-18_120000_summary/                   tables and figures over all the cells
```

## Add a new question

1. **Create the folder**: `python -m tinylm new mytopic/myquestion`. It makes a `README.md` and an `experiment.py` to fill in.
2. **Write the README first**: the question, the hypothesis, the method, and how the results answer the question. Do this before running anything, so that the results cannot change the question.
3. **Write the experiment**: `run(...)` does one cell, `grid` gives the values of the settings, and `summarize()` makes the tables and figures.
4. **Test it** with `--smoke --all`, then run it with `--all` and `--summarize`.
5. **Write the results** in the README, with the number of seeds, and update its `Status:` line.

[Section 7 of the documentation](tinylm/DOCUMENTATION.md#7-creating-a-new-experiment) has a complete example: data, training, evaluation and summary in 45 lines.

## Reproduce an existing result

1. Find the question in [`tinylm/questions/`](tinylm/questions/) and read its README. It says what is run, what a cell costs, and what we found.
2. Run it with `--smoke --all`.
3. Run it with `--all` (add `--on cluster` for one Slurm job per cell), then `--summarize`.
4. Compare your summary with the Results section of the README.

The trained models and the test sets are not distributed. Some questions have a setting that chooses how the result is obtained: `native` and `retrain` cells build everything from scratch, while `stored`, `legacy` and similar cells need the original checkpoints and are skipped without them.

`python -m tinylm audit` compares your results with the numbers printed in our papers: see [section 18 of the documentation](tinylm/DOCUMENTATION.md#18-comparing-results-with-a-paper).

## TinyTracer

TinyTracer is a controlled testbed for studying how small decoder-only transformers learn program behavior. It pairs synthetic Python programs with execution traces produced by the Python interpreter, so experiments can control the training distribution and test what happens when one property changes. The restricted language keeps training practical, while the stepwise trace makes it possible to locate a failure at a particular instruction, variable, or generated token.

### Research pipeline

<p align="center">
  <img src=".github/research_pipeline.png" width="1000" alt="Research pipeline: question, language definition, data generation, model training, model evaluation, and results" />
</p>

| Step | In TinyLM |
| --- | --- |
| 1. **Define a research question.** For example, can a model trace programs longer than those seen during training? | `python -m tinylm new topic/name` |
| 2. **Define the language and distributions.** Choose the allowed statements and generation rules, and the difference between training and testing. A length experiment might train on 5 to 11 statements and test on 12 to 17. | `tinylm.data.tinypy`, `tinylm.data.names` |
| 3. **Generate the data.** Synthesize programs, execute them to obtain reference traces, and split them. | `tinypy.generate(...)`, `train.pack(...)` |
| 4. **Train a model** and save checkpoints throughout training. | `models.new(...)`, `train.train(...)` |
| 5. **Evaluate the checkpoints** on in-distribution and out-of-distribution test sets. | `evaluate.trace_exact_match(...)` |
| 6. **Analyze the results** across checkpoints, models, and controlled changes to the data. | `summarize()`, `tinylm.interp` |

### The languages: Tiny-alpha and Tiny-beta

These are proper subsets of Python, with constructs that can be generated under precise rules.

| Language | Program constructs | What it lets us study |
| --- | --- | --- |
| **Tiny-alpha** | Integer assignments, arithmetic expressions, and nested `if` statements | Arithmetic, branching, nesting, program length, and variable naming |
| **Tiny-beta** | Tiny-alpha constructs plus bounded `for` loops | Repeated execution, loop variables, and interactions between loops and branches |

Both use integer values, addition or subtraction, and `<` / `>` comparisons, with at most one arithmetic operation in an expression. Generation rules control statement counts, nesting depth, integer ranges, and variable name length and diversity. Test sets can follow the training rules or deliberately change them to measure generalization.

The generator first builds a statement skeleton, then fills it with variables, values, and operators. The program is executed to record its trace. Programs that raise an exception or leave the range of values are rejected, and duplicates are removed. The tokenizer encodes the letters of names and the digits of numbers one by one, and keeps keywords, operators, indentation, and trace markers as single tokens.

```python
from tinylm.data import names, tinypy

programs = tinypy.generate("alpha", n=1000, seed=1, names=names.coverage(0.1, seed=0))   # names from 10% of all names
programs[0].code, programs[0].target                                                     # a program and its trace
```

### The task: code tracing

Given a program and its current execution state, the model predicts the next annotated state. Each step repeats the full program, marks the instruction position with `@`, and records variable values after `$`; `#STEP` separates successive states. The model feeds its predictions back into the context, and so produces the complete execution trace.

<p align="center">
  <img src="https://github.com/user-attachments/assets/65751d06-3185-4f20-82a0-ed28deb85862" width="600" alt="Code tracing example showing a Python program, instruction positions, and variable values across two loop iterations" />
</p>

In this example, `r` becomes `57`, the condition is true, and the loop runs twice. The trace follows the assignments to `q` and `l` on each iteration and ends with the final variable state.

The main measure is **exact-match accuracy over the full trace**: every step, variable value, instruction marker, and delimiter must match the reference. A correct final state alone does not count. The original evaluator calls this `hard-accuracy`, and records final-line matches among the remaining predictions as `soft-accuracy`.

### The questions

| Topic | Question |
| --- | --- |
| [`questions/tracing/`](tinylm/questions/tracing/) | Robustness to distribution shifts: changes in program structure, with model and tokenizer comparisons (research question 1 of the 2026 release) |
| [`questions/renaming/`](tinylm/questions/renaming/) | Robustness to variable renaming: training sets with different name diversity, and the attention heads that copy names (research question 2) |

The original TinyTracer scripts are still available. [`archive/release_2026/dry_framework/`](archive/release_2026/dry_framework/README.md) is the baseline: it has [data generation](archive/release_2026/dry_framework/data_generation/), [training](archive/release_2026/dry_framework/training/optimus_train.py) and [evaluation](archive/release_2026/dry_framework/evaluation/eval.py), and its guide gives the order of execution. To read the whole pipeline in a few short scripts, see the [code tracing demo](tinylm/demos/code_tracing/README.md).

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

The models of the `names/` questions are trained on CodeSearchNet, The Vault, or CodeParrot. [`questions/names/models_19m`](tinylm/questions/names/models_19m) downloads and prepares the data and trains the models. See [training datasets](tinylm/originals/other_models/docs/datasets.md) for the download sizes and filters.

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

They are run by [`questions/names/benchmarks_19m`](tinylm/questions/names/benchmarks_19m). See the [benchmark guide](tinylm/originals/other_models/docs/benchmarks.md) and the [metrics guide](tinylm/originals/other_models/docs/metrics.md).

### Variable-renaming experiments

These experiments study why code models fail when local variables are renamed.

| Topic | Contents |
| --- | --- |
| [`questions/realcode/`](tinylm/questions/realcode/) | 19M models trained on original code or on code with more varied variable names: retention of correct answers after renaming, and copy heads |
| [`questions/names/`](tinylm/questions/names/) | Why the copy heads fail on renamed names, which name conditions matter, which weights have to change, and reference tokens in four languages |
| [`questions/largescale/`](tinylm/questions/largescale/) | The 158M models and pretrained models |
| [`questions/pretrained/`](tinylm/questions/pretrained/) | Continued training of pretrained models (0.5B and 3B) on renamed code: what it improves, what it costs, and which errors remain |

The `names/` questions run the code of [`tinylm/originals/other_models/`](tinylm/originals/other_models/docs/README.md), which is also in `archive/release_2026/`.

## Interpretability

`tinylm.interp` looks inside a model with three operations: record activations, edit them, and read out their effect on the prediction.

```python
from tinylm import interp

pattern = interp.record(model, ids, ["L1.attn.head0.pattern"])                # 1. record
logits = interp.run(model, ids, edits=[interp.Zero("L1.attn.head0.output")])  # 2. remove a head
effects = interp.logit_attribution(model, ids, [5], correct=[answer_id])      # 3. read out
```

Ready-made analyses are in `tinylm.interp.methods`: copy scores, head ablations with random controls, forced attention, activation patching, and attribution tables.

## Where the older experiments are now

| Earlier code | In TinyLM |
| --- | --- |
| [`archive/release_2026/dry_framework/`](archive/release_2026/dry_framework/README.md) | `tinylm.data.tinypy`, `tinylm.train`, `tinylm.evaluate` |
| [`archive/release_2026/research_question_1/`](archive/release_2026/research_question_1/README.md) | [`questions/tracing/`](tinylm/questions/tracing/) |
| [`archive/release_2026/research_question_2/`](archive/release_2026/research_question_2/README.md) | [`questions/renaming/`](tinylm/questions/renaming/) |
| [`archive/release_2026/other_models/`](archive/release_2026/other_models/docs/README.md) | [`questions/names/`](tinylm/questions/names/): [`tinylm/new_experiments.txt`](tinylm/new_experiments.txt) gives the place of each experiment |

The earlier code is in [`archive/`](archive/README.md). Its own guides still apply; run their commands from that folder.

## Repository layout

| Location | Contents |
| --- | --- |
| [`tinylm/`](tinylm/README.md) | TinyLM. It does not use anything outside this folder |
| [`tinylm/DOCUMENTATION.md`](tinylm/DOCUMENTATION.md) | The complete guide |
| [`tinylm/questions/`](tinylm/questions/) | The research questions |
| `tinylm/tinylm/` | The library |
| [`tinylm/originals/`](tinylm/originals/README.md) | The original scripts that TinyLM runs to reproduce earlier results |
| `tinylm/tests/` | The tests |
| `tinylm/papers/` | The numbers printed in our papers, for `tinylm audit` |
| [`tinylm/demos/code_tracing/`](tinylm/demos/code_tracing/README.md) | The whole TinyTracer pipeline in a few short scripts, for learning |
| [`archive/`](archive/README.md) | The earlier versions: the 2026 and 2025 releases |

Generated datasets, checkpoints, and evaluation outputs are created by the workflows and are not included in the repository.

## Contact

For any questions, please refer to the documentation or open an issue. The maintainers are:

- Zakaria Soualah Mohammed
- Ibrahim Aboud
- Younes Boukacem
- Hodhaifa Benouaklil
- Riyadh Baghdadi

## License

Everything in this repository is under the [MIT License](LICENSE).

# Acknowledgements

This work was supported in part through the NYU IT High Performance Computing resources, services, and staff expertise.
