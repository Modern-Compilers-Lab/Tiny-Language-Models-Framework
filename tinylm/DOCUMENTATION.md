# TinyLM documentation

This is the complete guide to TinyLM, the Tiny Language Model Framework. It explains how the framework is organised, how to run an experiment, how to create a new
one, which models, datasets and benchmarks are supported, how to add others, and how to contribute.

You do not need to read all of it. To run an existing experiment, read sections 1 to 6. To create one, read also section 7. Use the
rest when you need it.

1. [What TinyLM is](#1-what-tinylm-is)
2. [Installation](#2-installation)
3. [Structure of the framework](#3-structure-of-the-framework)
4. [Running an experiment](#4-running-an-experiment)
5. [Results](#5-results)
6. [The profile: folders, cluster and data](#6-the-profile-folders-cluster-and-data)
7. [Creating a new experiment](#7-creating-a-new-experiment)
8. [What is supported, and how to see it](#8-what-is-supported-and-how-to-see-it)
9. [Datasets](#9-datasets)
10. [Variable names and renaming](#10-variable-names-and-renaming)
11. [Models](#11-models)
12. [Training](#12-training)
13. [Evaluation and benchmarks](#13-evaluation-and-benchmarks)
14. [Interpretability](#14-interpretability)
15. [The store: build once, use again](#15-the-store-build-once-use-again)
16. [Original scripts](#16-original-scripts)
17. [The `names/` questions](#17-the-names-questions)
18. [Comparing results with a paper](#18-comparing-results-with-a-paper)
19. [Tests](#19-tests)
20. [Contributing](#20-contributing)
21. [All the commands](#21-all-the-commands)
22. [Problems and solutions](#22-problems-and-solutions)

## 1. What TinyLM is

TinyLM is a framework for experiments on language models of code. It covers tiny models trained on generated programs, small models
trained on real code, and pretrained models.

Four ideas are enough to understand it:

- **A question is a folder.** Each research question has its own folder, `questions/<topic>/<name>/`, with a `README.md` (the question,
  the method, the results) and an `experiment.py` (the code).
- **An experiment is a grid of cells.** A question has settings, for example `model` and `seed`. A *cell* is one combination of values,
  for example one model with one seed. Each cell is run separately, so cells can run in parallel and a failed cell can be run again alone.
- **A run is a folder of results.** Each time a cell is run, TinyLM creates one folder with the results (CSV files), the log, the
  settings and a copy of the code. You never create these folders yourself.
- **A summary reads the cells.** `--summarize` gathers the results of all the finished cells and writes the tables and figures.

```
 questions/<topic>/<name>/            run one cell                  results/<topic>/<name>/
   README.md      the question   ----------------------->             <date>_<settings>/    accuracy.csv, config.json, log.txt
   experiment.py  the code            --summarize
                                 ----------------------->             <date>_summary/       tables and figures
        |
        | uses
        v
 tinylm/   the library: data, models, training, evaluation, interpretability
```

## 2. Installation

You need Python 3.10 or later. A GPU is needed for real training and for most real measurements, but not for the tests and the small
trial runs.

```bash
git clone https://github.com/Modern-Compilers-Lab/Tiny-Language-Models-Framework.git TinyLM
cd TinyLM
python -m venv ~/tinylm_env && source ~/tinylm_env/bin/activate      # or a conda environment
pip install -e "tinylm[all]"
```

Use a **new** environment: TinyLM needs `torch` 2.6 to 2.10 and `transformers` 5.5. Interpretability uses internal parts of
`transformers`, so other versions can fail. The option `-e` means that Python uses the files of your clone: when you edit the library,
you do not install it again.

`all` installs everything. To install less, choose among these groups, for example `pip install -e "tinylm[models,test]"`:

| Group | What it is for |
| --- | --- |
| `models` | Models, training, evaluation, figures. Needed by almost every question |
| `code` | Datasets and benchmarks of real code, renaming in several languages. Needed by the `names/` questions |
| `subword` | Subword tokenizers for the tiny models |
| `test` | The tests |

All the versions are in [`pyproject.toml`](pyproject.toml). Everything that TinyLM needs is inside the `tinylm/` folder.

Then say where the results and the large files go, and go to the `tinylm/` folder. **Run every command of this guide from there.**

```bash
export TINYLM_RESULTS=~/tinylm_results     # CSV files, figures, logs
export TINYLM_STORE=~/tinylm_store         # datasets and models that TinyLM builds
export PYTHONHASHSEED=0                      # the same random choices in every run
cd tinylm
python -m tinylm list                       # check: prints what is supported
python -m pytest tests                       # check: all the tests, about 10 minutes on a CPU
```

Put both folders outside the repository, on a disk with space. To use a cluster, write a [profile](#6-the-profile-folders-cluster-and-data)
instead of the first two lines.

## 3. Structure of the framework

| Location | Contents |
| --- | --- |
| `questions/<topic>/<name>/` | The research questions. This is where you work most of the time |
| `tinylm/` | The library that the questions use |
| `originals/` | The original scripts behind some published results. TinyLM runs them without changing them ([section 16](#16-original-scripts)) |
| `demos/code_tracing/` | The tiny-model pipeline in a few short scripts that do not use the library, for learning ([guide](demos/code_tracing/README.md)) |
| `papers/` | The numbers printed in our papers, to compare with your results ([section 18](#18-comparing-results-with-a-paper)) |
| `tests/` | The tests |
| `new_experiments.txt` | Where each experiment of `originals/other_models` is in TinyLM |
| `pyproject.toml` | The packages to install |

The topics of the questions:

| Topic | What it studies |
| --- | --- |
| `questions/tracing/` | Tiny models that trace generated programs: program structure, positional encodings, amount of data |
| `questions/renaming/` | Tiny models when variables are renamed: name diversity in training, the attention heads that copy names |
| `questions/realcode/` | 19M models trained on real code, with and without more varied variable names |
| `questions/names/` | Why these models fail on renamed variables, which names matter, which weights have to change, standard benchmarks |
| `questions/largescale/` | 158M models and pretrained models |
| `questions/pretrained/` | Continued training of pretrained models (0.5B and 3B) on renamed code: benefit, cost, kinds of errors |

The library:

| Module | What it does |
| --- | --- |
| `tinylm.cli` | The command line of every experiment |
| `tinylm.runs`, `tinylm.results` | The run folders, and the CSV files in them |
| `tinylm.profile` | The settings of your machine |
| `tinylm.store` | Large outputs that are built once and used again |
| `tinylm.executors` | Where cells run: here, on a Slurm cluster, or on the GPUs of a machine without Slurm |
| `tinylm.data` | Generated programs, tokenizers, variable names, renaming |
| `tinylm.models` | Model sizes, loading of models, access to their internal activations |
| `tinylm.train` | One training loop, and the training settings (recipes) |
| `tinylm.evaluate` | Accuracy on traces and on real code, HumanEval, MBPP |
| `tinylm.interp` | Analyses of the inside of a model |
| `tinylm.legacy` | Runs an original script and records it |
| `tinylm.audit` | Compares the numbers printed in a paper with your results |
| `tinylm.catalog` | The lists printed by `python -m tinylm list` |

Each file of the library starts with a description and examples. `python -c "import tinylm.interp as m; help(m)"` prints one.

## 4. Running an experiment

### The usual order

```bash
Q=questions/renaming/diversity_sweep_iclr
python $Q/experiment.py --help                    # 1. the settings and their values
python $Q/experiment.py --all --dry-run           # 2. the list of cells; nothing is run
python $Q/experiment.py --all --smoke             # 3. a tiny version of every cell, on a CPU
python $Q/experiment.py --<setting> VALUE ...     # 4. one real cell (give every setting)
python $Q/experiment.py --all                     # 5. all the other cells
python $Q/experiment.py --status                  # 6. what is done, failed or not run
python $Q/experiment.py --summarize               # 7. tables and figures
```

Read the `README.md` of the question first. It says what is run, what it costs, what we found, and (in its `Status:` line) what has
not been run.

### The settings

Each question has its own settings, and they are different from one question to another. `--help` lists them with their values. For
example, `names/pointer` has two settings:

```bash
python questions/names/pointer/experiment.py --model starcoder-codeparrot-lr3e-4 --experiment pointer
```

- To run **one cell**, give a value to every setting.
- To run **every cell**, use `--all`.
- To run **some of the cells**, give the settings that you want to fix, and add `--all`. For example,
  `--model starcoder-codeparrot-lr3e-4 --all` runs every experiment on this one model.

### The options of every experiment

| Option | What it does | When to use it |
| --- | --- | --- |
| `--help` | Prints the settings, their values and these options | First |
| `--all` | Runs every cell, or every cell that agrees with the settings given. Cells that are already finished are skipped | To run a whole question, or to continue after an interruption |
| `--dry-run` | Prints the cells that would be run, and runs nothing | Before starting something long |
| `--smoke` | Uses tiny sizes, to check that the code runs. The numbers mean nothing, and are never mixed with the real results | Before every real run, and after every change |
| `--on NAME` | Sends the cells to an executor of your profile, for example `--on cluster`: one Slurm job per cell. The default is `local`: the cells run here, one after another | On a cluster |
| `--status` | Prints the state of every cell: `done`, `running`, `failed`, `skipped` or `not run`. The last line gives the totals | During and after a run |
| `--summarize` | Reads the finished cells and writes the tables and figures | After the cells are finished. It can be used at any time: it uses the cells that exist. If no cell is finished, it says so and writes nothing |
| `--again` | Also runs the cells that are already finished. The old results stay, and the newest are used | After changing the code of the experiment |
| `--fresh` | Builds the stored datasets and models again. The old ones are kept under another name | After changing the code that builds them |

### The state of a cell

| State | Meaning |
| --- | --- |
| `done` | Finished. It is not run again by `--all` |
| `failed` | The program stopped with an error. Read `log.txt` in the run folder, correct the error, and use `--all` again |
| `skipped` | The cell needs something that you do not have, such as a model or a GPU. The message gives its name. It is not an error |
| `running` | Being run. A run that was killed by the system also stays `running`. `--all` starts these cells again, so first check that no job is still working on them |
| `not run` | Never started |

### Where the cells run

`--on local` (the default) runs the cells here. With `--on cluster`, TinyLM writes one Slurm script per cell, checks it, and submits
it. The resources of a job (GPUs, hours, memory) are in the last lines of `experiment.py`; the account and the partition are in your
[profile](#6-the-profile-folders-cluster-and-data). Use `--status` to follow the jobs. Their output is in `_jobs/`, in the results
folder of the question.

With a setting that decides how the result is obtained, prefer the values that build everything from scratch (usually `native` or
`retrain`). The values `stored`, `legacy`, `reference` and `logs` read files that are not distributed (our trained models, test sets and
logs), and are skipped without them.

## 5. Results

Each run makes one folder. The folder of a question has the same name as in `questions/`:

```
<results>/names/pointer/
    2026-12-18_101500_model-starcoder-codeparrot-lr3e-4_experiment-pointer/      one cell
        pointer.csv                 its results
        config.json                 settings, state, command, code version, machine, inputs
        log.txt                     everything it printed
        README.md, experiment.py    copies of the files that were run
        uncommitted.diff            your changes that were not committed, if any
        legacy/                     the files written by an original script, if one was run
    2026-12-18_120000_summary/      written by --summarize
    _jobs/                          Slurm scripts and their output
```

The results are plain CSV files. Open them in a text editor, in a spreadsheet, or with pandas:

```python
from tinylm import results

table = results.read("accuracy.csv", question="tutorial/training_size")       # the latest finished run of each cell
table = results.read("accuracy.csv", question="tutorial/training_size", which="all")   # every finished run
```

The column `run` says from which folder each row comes. Do not edit a result file. To correct a result, run the cell again with
`--again`: the newest run is used, and the old one stays as a record.

`python -m tinylm runs names/pointer --all` lists the runs of a question, including the failed ones.

## 6. The profile: folders, cluster and data

A profile is one JSON file that describes your machine. The experiments contain no path and no cluster account: they ask the profile.
Without a profile, `TINYLM_RESULTS` and `TINYLM_STORE` are enough to run experiments here.

Copy [`tinylm/profiles/example.json`](tinylm/profiles/example.json) outside the repository, edit it, and name it in an environment variable:

```bash
export TINYLM_PROFILE=~/tinylm_profile.json
```

```json
{
  "results": "$HOME/tinylm_results",
  "store": "$HOME/tinylm_store",
  "executors": {
    "cluster": {"type": "slurm",
                "sbatch": ["-A", "ACCOUNT", "-p", "PARTITION"],
                "gpu_flag": "--gres=gpu:a100:{gpus}",
                "setup": ["source $HOME/tinylm_env/bin/activate", "export PYTHONHASHSEED=0"]}
  },
  "paths": {"other_models_work": "$HOME/other_models_work"}
}
```

| Key | Meaning |
| --- | --- |
| `results`, `store` | The two folders. `TINYLM_RESULTS` and `TINYLM_STORE`, when set, are used instead |
| `executors` | Where cells can run. Each entry has a name, and you use it with `--on <name>` |
| `paths` | Where existing data and models are, by name. A cell that needs a missing one is skipped, and the message gives the name to add here |

An executor of type `slurm` has these fields:

| Field | Meaning |
| --- | --- |
| `sbatch` | Options of `sbatch` for every job: account, partition, quality of service |
| `gpu_flag` | How your cluster asks for GPUs. `{gpus}` is replaced by the number |
| `setup` | Shell commands at the start of each job, for example to activate the environment |
| `python` | The Python to use, if it is not the one that you submit from |
| `refuse_if_preempts` | `true` by default: a job that would stop the job of somebody else is not submitted |

On a machine with several GPUs and no Slurm, use an executor of type `lanes`. `--on lanes` then puts the cells in a queue, and one
*worker* per GPU takes them one at a time:

```bash
#   "lanes": {"type": "lanes", "queue": "$HOME/tinylm_lanes"}        in "executors"
python -m tinylm lanes worker --queue ~/tinylm_lanes --gpus 0 --name lane0 &
python -m tinylm lanes worker --queue ~/tinylm_lanes --gpus 1 --name lane1 &
python questions/<topic>/<name>/experiment.py --all --on lanes
```

To support another type of cluster, add a class with a `submit` method to `tinylm/executors/` (copy `slurm.py`) and its name to
`TYPES` in `tinylm/executors/__init__.py`.

## 7. Creating a new experiment

This example asks: *how many training programs does a small tracing model need?*

### Step 1. Create the folder

```bash
python -m tinylm new tutorial/training_size
```

This creates `questions/tutorial/training_size/` with a `README.md` and an `experiment.py` to fill in. Use an existing topic when your
question belongs to one.

### Step 2. Write the README before the code

Fill in the question, the hypothesis, how the experiment works, and how its results answer the question. Do this before you run anything,
so that the results cannot change the question. Keep the section titles and the `Status:` line: a test checks that they are there.

### Step 3. Write `experiment.py`

This is the complete file:

```python
"""How many training programs does a small tracing model need? See README.md."""
from tinylm import cli, models, profile, results, train
from tinylm.data import names, tinypy
from tinylm.data.tokenizers import TinyPyTokenizer
from tinylm.evaluate import trace_exact_match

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

Every experiment has these parts:

| Part | What it does |
| --- | --- |
| `run(...)` | Does **one cell**. Its arguments are the settings |
| `grid` | The values of each setting. The cells are all the combinations: here 2 x 2 = 4 |
| `summarize()` | Reads the finished cells, and saves and prints the tables. It can also draw figures, in `results.folder()` |
| `resources` | What one cell needs as a cluster job: `gpus`, `hours`, `cpus`, `memory`. Not used when the cell runs here |
| `results.add(file, **row)` | Adds one row to a CSV file of this run |
| `results.save(file, table)` | Writes a whole table: a pandas DataFrame or a list of dictionaries |
| `results.read(file)` | Reads the file from every finished cell, as one table |
| `results.folder()` | The folder of this run, for files that are not tables |
| `profile.smoke()` | True with `--smoke`. Use tiny sizes there, so that all the code can be tested on a CPU in seconds |
| `profile.path("name")` | A file or folder named in the profile. If the profile does not name it, the cell is skipped |

### Step 4. Try it, then run it

```bash
python questions/tutorial/training_size/experiment.py --smoke --all
python questions/tutorial/training_size/experiment.py --smoke --summarize
python questions/tutorial/training_size/experiment.py --programs 10000 --seed 1     # one cell
python questions/tutorial/training_size/experiment.py --all                         # the others
python questions/tutorial/training_size/experiment.py --summarize
```

### Step 5. Write the results in the README

Give the numbers, say whether they support the hypothesis, what they do not show, and how many seeds were used. Update the `Status:` line.

### Advice

- **To add a value**, add it to the list in `grid`. The finished cells stay finished, and only the new cells are run.
- **To rename a setting**, use `cli(..., renamed={"old_name": "new_name"})`. The runs made under the old name still count.
- **To add a setting**, remember that the old runs do not have it, so they no longer count as finished cells. It is often better to create
  a new question.
- **Use several seeds**, and make the seed a setting.
- **To share code between the questions of a topic**, put it in a file in the folder of the topic, as `questions/names/runner.py`.
  When several topics need it, move it to the library.
- **Start from a similar question.** Copying its `experiment.py` is the fastest way to begin.

## 8. What is supported, and how to see it

```bash
python -m tinylm list                 # everything
python -m tinylm list questions       # the questions, with their status
python -m tinylm list models          # model sizes to train, and types of pretrained models
python -m tinylm list datasets        # kinds of generated programs, and collections of real code
python -m tinylm list benchmarks
python -m tinylm list recipes         # training settings
python -m tinylm list names           # ways to choose variable names
```

The lists are read from the code: what you add appears there.

| To add | Do this | Section |
| --- | --- | --- |
| A question | `python -m tinylm new topic/name` | [7](#7-creating-a-new-experiment) |
| A kind of generated program | One entry in `LANGUAGES`, in `tinylm/data/tinypy/grammar.py` | [9](#9-datasets) |
| A dataset of real code | One function in your question | [9](#9-datasets) |
| A way to choose names | One class in `tinylm/data/names.py` | [10](#10-variable-names-and-renaming) |
| A model size | One entry in `PRESETS`, in `tinylm/models/presets.py` | [11](#11-models) |
| A type of pretrained model | Nothing to train or evaluate it; one adapter for interpretability | [11](#11-models) |
| Training settings | `train.TINYTRACER.but(...)`, or one recipe in `tinylm/train/recipe.py` | [12](#12-training) |
| A test or a benchmark | One function that returns `Scores` | [13](#13-evaluation-and-benchmarks) |
| An analysis of the inside of a model | One file in `tinylm/interp/methods/` | [14](#14-interpretability) |

When something is used by one question only, keep it in the folder of that question. Move it to the library when a second one needs it.

## 9. Datasets

A dataset is a list of **records**. A record has the code (`record.code`), sometimes the text that the model must produce after it
(`record.target`), and the positions of the variables in both (`record.spans`).

### Generated programs (TinyPy)

```python
from tinylm.data import names, tinypy

programs = tinypy.generate("alpha", n=100, seed=1)                                  # variables called a, b, c, ...
programs = tinypy.generate("alpha", n=100, seed=1, names=names.coverage(0.1, seed=0))   # names from 10% of all names
print(programs[0].code)                        # the program
print(programs[0].target)                      # its execution trace
training, test = tinypy.split_by_skeleton(programs, [0.9, 0.1])     # no program structure is in both parts
texts = tinypy.to_texts(training, "trace")     # what a model is trained on: "trace", "code" or "output"
```

The kind of program is a `GrammarSpec`: the statements allowed, the depth, the number of lines, the range of the numbers. `alpha` has
assignments and `if`; `beta` also has `for`. `python -m tinylm list datasets` prints the others. For another kind:

```python
from dataclasses import replace
from tinylm.data import tinypy

longer = replace(tinypy.ALPHA, name="longer", max_lines=20, keep_min_lines=11)      # programs of 11 to 20 lines
programs = tinypy.generate(longer, n=100, seed=1)
```

To share it, add it to `LANGUAGES` in [`tinylm/data/tinypy/grammar.py`](tinylm/data/tinypy/grammar.py). The fields are explained in the same
file. `grammar.py` builds the structure of a program, `generator.py` executes it and chooses the names, and `text.py` writes and reads the
text. A new kind of statement needs a change in `grammar.py`, and in the tokenizer if it uses new words.

### Real code

Three collections can be prepared and are used to train the 19M models: CodeSearchNet, The Vault and CodeParrot.

```bash
python questions/names/models_19m/experiment.py --job data-codeparrot        # or data-codesearchnet, data-thevault
```

This needs the profile path `other_models_work` ([section 17](#17-the-names-questions)), the network, and a lot of disk space.
[datasets.md](originals/other_models/docs/datasets.md) gives the sizes and the filters.

**To use another dataset**, write a function that turns it into a *token stream*: the tokens of all the documents, one after another, in
one file. Any list of texts works. This example takes one from Hugging Face, and keeps it in the store:

```python
from tinylm import train
from tinylm.data import tokenizers
from tinylm.store import stored


@stored("tokens", load=train.TokenStream)
def hub_dataset(name, column, n, tokenizer, *, out):
    from datasets import load_dataset
    rows = load_dataset(name, split="train", streaming=True).take(n)
    train.pack((row[column] for row in rows), tokenizers.hf(tokenizer), out)


# stream = hub_dataset("codeparrot/codeparrot-clean-valid", "content", 1000, "bigcode/tiny_starcoder_py")
```

For a **test set** of Python code, make records. The variables are then found for you:

```python
from tinylm.data import records, transforms

code = "def area(width, height):\n    result = width * height\n    return result\n"
functions = records.Dataset([transforms.python_record(code)])
print([(s.name, s.occurrence) for s in functions[0].spans])
```

To add a collection to `models_19m`, with its download and its filters, see [development.md](originals/other_models/docs/development.md),
then add its name to `DATA_JOBS` in `questions/names/models_19m/experiment.py` and to `CORPORA` in `tinylm/catalog.py`.

### Tokenizers

`TinyPyTokenizer()` is for the generated programs: 52 tokens, one for each letter and each digit. `tokenizers.hf("name")` loads a tokenizer
from Hugging Face. For another one, give `train.pack` any object that has `encode(text)`.

## 10. Variable names and renaming

A **name policy** decides which name a variable gets. The same policies are used to generate programs and to rename existing code.

| Policy | Names |
| --- | --- |
| `names.coverage(0.1, seed=0)` | A fixed 10% of all the names of 2 to 5 letters. Used for training |
| `names.unseen(of=training_policy, seed=0)` | Names that the training policy never gives. Used for testing |
| `names.window(...)`, `names.reserved(...)` | The training and test names of the original experiments |
| `names.fresh(...)` | Random names, never given twice |
| `names.exchange(...)` | The names of the other variables of the same program |
| `names.familiar(pool)` | Frequent names of real code, chosen at random |
| `names.natural(...)`, `names.pool(n)`, `names.from_list(...)` | Realistic names; a small fixed set; your own list |

```python
from tinylm.data import names, transforms

record = transforms.python_record("def area(width, height):\n    result = width * height\n    return result\n")
renamed = transforms.rename(record, names.from_list(["alpha", "beta", "gamma"], seed=0))
print(renamed.code)                      # the same function with other names; the spans follow
```

`transforms.rename(record, policy, which=[0])` renames only variable number 0. `transforms.rename_all(dataset, policy)` renames a whole dataset.

**To add a policy**, write a class with a `choose` method. `context["used"]` has the names that are not allowed, and `context["old_name"]`
the present name:

```python
from tinylm.data import names, transforms


class Numbered(names.NamePolicy):
    """Names v0, v1, v2, ..."""
    def choose(self, variable_id, context):
        k = variable_id
        while f"v{k}" in context["used"]:
            k += 1
        return f"v{k}"


record = transforms.python_record("def double(value):\n    return value * 2\n")
print(transforms.rename(record, Numbered()).code)
```

## 11. Models

```python
from tinylm import models

model = models.new("tinytracer-5.6m", vocab_size=52, seed=1)                 # random weights, to train
# model, tokenizer = models.load("Qwen/Qwen2.5-Coder-0.5B", device="cuda")   # a pretrained model
# model, tokenizer = models.load("/path/to/a/folder", dtype="bfloat16")      # a saved model
```

`models.new` takes the name of a *preset*: a family and its sizes. `models.load` takes any causal language model of Hugging Face, or a local
folder in the same format. `python -m tinylm list models` prints the presets.

To change a size for one experiment, give it: `models.new("tinytracer-5.6m", vocab_size=52, n_layer=4)`. **To add a preset**, add one entry
to `PRESETS` in [`tinylm/models/presets.py`](tinylm/models/presets.py):

```
"llama-50m": dict(family="llama", hidden_size=384, num_hidden_layers=16, num_attention_heads=6, num_key_value_heads=6,
                  intermediate_size=1536, max_position_embeddings=1024, tie_word_embeddings=True),
```

**To add a family**, for example a type of model that is not yet in `presets.config`:

1. To train it from random weights, add its Hugging Face configuration class at the end of `presets.config`.
2. To analyse it, tell the interpretability code where its parts are. In [`tinylm/models/hooks.py`](tinylm/models/hooks.py), add its
   `model_type` to `FAMILY_OF`. If it is built like Llama (`q_proj`, `k_proj`, `v_proj`, `o_proj`), write `"its_type": "llama"`. Otherwise,
   write an attention function and an `Adapter`; the one of GPT-NeoX is a short example.
3. Add the family to the tests in `tests/test_models.py`. They check that the analysed model gives the same predictions as the original one.

Training and evaluation of a pretrained model need none of this.

## 12. Training

```python
from tinylm import train

print(train.TINYTRACER)                                           # every setting
recipe = train.TINYTRACER.but(lr=5e-4, seed=3)                    # the same, with two changes
```

A **recipe** has all the settings of a training run: optimizer, learning rate, schedule, batch, length of the run, precision, seed. Each
field is explained in [`tinylm/train/recipe.py`](tinylm/train/recipe.py). The learning rate is always a field of the recipe. To study it,
make it a setting of your question: `grid=dict(lr=[1e-4, 3e-4])`, then `recipe.but(lr=lr)` in `run`.

There are two ways to train:

| Function | What it does |
| --- | --- |
| `train.train(model, recipe, {"main": stream}, folder)` | Trains `model` and writes to `folder`. If the run is stopped, the same call continues it |
| `train.from_scratch("tinytracer-21m", stream, recipe, seed=1)`, `train.continue_training("Qwen/Qwen2.5-Coder-0.5B", stream, recipe)` | The same, but the model is kept in the store. The next call with the same arguments returns it without training |

What you can change in a recipe:

- **Length**: `total_steps`, `total_tokens` or `epochs` (give one, and set the others to `None`).
- **Batch**: `batch_sequences` is the real batch. `micro_batch` is how many sequences go through the GPU at once: make it smaller if the
  memory is not enough. The result is the same, except for rounding.
- **Continued training**: `replay_share` mixes a second stream (`{"main": ..., "replay": ...}`), `kl_to_base` and `l2sp` keep the model close to
  the original, `lora=train.LoRA(rank=16)` trains small adapters only.
- **Several GPUs**: with `distributed="ddp"`, all the visible GPUs are used. Ask for them with `resources=dict(gpus=4)`.

`train.pack(texts, tokenizer, folder)` writes the token stream. A document can also be a dictionary `{"ids": [...], "mask": [...]}`, where
the mask says which tokens count in the loss.

**To share a recipe**, add it at the end of `recipe.py` and to `RECIPES`. Do not edit an existing recipe: it describes models that are
already trained.

## 13. Evaluation and benchmarks

Every evaluation returns `Scores`: one row per item in `scores.per_item`, and `scores.accuracy`, `scores.n`, `scores.metrics`.

| Test | Function |
| --- | --- |
| Complete execution traces | `evaluate.trace_exact_match(model, programs)` |
| First error of a trace, end of a name | `evaluate.first_divergence`, `evaluate.name_endings` |
| Write a variable that appeared before | `evaluate.idrep` |
| Find or detect a wrong variable | `evaluate.misuse_localization`, `evaluate.misuse_detection` |
| Choose a masked word | `evaluate.cloze` |
| HumanEval and MBPP | `evaluate.humaneval(model, tokenizer, file)`, `evaluate.mbpp(model, tokenizer, file)`. They execute the programs that the model writes: use a machine where this is acceptable |
| The same items before and after a change | `evaluate.retention(before, after, on=[...])` |

Seven standard benchmarks are run by `questions/names/benchmarks_19m` (`--model`, `--benchmark`): CodeXGLUE PY150, Cloze-all and
Cloze-max/min, BIFI, ManyTypes4Py, CRUXEval input and output. The question downloads and prepares the data. The
[benchmark guide](originals/other_models/docs/benchmarks.md) and the [metrics guide](originals/other_models/docs/metrics.md) describe them.

**To add a test**, write a function that returns `Scores`. Most tests are one of three kinds, and each kind has a function that does the
work:

| Kind | Function |
| --- | --- |
| The model writes a text, and you check it | `evaluate.kinds.generate_and_check` |
| The model predicts chosen tokens of a text | `evaluate.kinds.predict_at_positions` |
| The model chooses among several texts | `evaluate.kinds.rank_candidates` |

This complete example measures whether a model prefers a correct line to a wrong one:

```python
from tinylm import models
from tinylm.data.records import Dataset, Record
from tinylm.data.tokenizers import TinyPyTokenizer
from tinylm.evaluate.kinds import Candidate, rank_candidates


def prefers_correct(model, tokenizer, dataset):
    texts = lambda r: [Candidate(r.code), Candidate(r.meta["wrong"])]
    return rank_candidates(model, tokenizer, dataset, texts, "mean_logprob", gold_fn=lambda r, candidates: 0)


items = Dataset([Record(code="a=1\nb=a\n", meta={"wrong": "a=1\nb=c\n"})])
model = models.new("tinytracer-5.6m", vocab_size=52, seed=1, n_layer=2)
print(prefers_correct(model, TinyPyTokenizer(), items).accuracy)
```

Keep the function in your question. When others need it, move it to `tinylm/evaluate/`, with a test. To add a benchmark to the seven, with
its download and its preparation, follow [development.md](originals/other_models/docs/development.md), then add its name to `BENCHMARKS` in
`questions/names/benchmarks_19m/experiment.py` and in `tinylm/catalog.py`.

**Always state the protocol next to the number**: the context length, the number of items, and any reduction of the test set. Two numbers
obtained with different protocols cannot be compared.

## 14. Interpretability

`tinylm.interp` does three things: it **records** what happens inside a model, **edits** it, and **reads** the effect on the prediction.

```python
import torch
from tinylm import interp, models

model = models.new("tinytracer-5.6m", vocab_size=52, seed=1, n_layer=2).eval()
ids = torch.tensor([[1, 2, 3, 4]])
pattern = interp.record(model, ids, ["L1.attn.head0.pattern"])["L1.attn.head0.pattern"]     # where head 0 of layer 1 looks
logits = interp.run(model, ids, edits=[interp.Zero("L1.attn.head0.output")])                # the prediction without this head
effects = interp.logit_attribution(model, ids, [3], correct=[5])                            # what each part adds to token 5
```

The places have the same names in every model: `embed`, `L{l}.resid_pre`, `L{l}.attn.head{h}.query|key|value|pattern|output`, `L{l}.attn.out`,
`L{l}.mlp.out`, `L{l}.resid_post`, `final`, `logits`. `models.points(model)` lists those of a model.

| Edit | Effect |
| --- | --- |
| `Zero`, `Scale`, `KeepOnly` | Remove a part, change its size, or keep it at some positions only |
| `Mean`, `Resample` | Replace a part by its average, or by its value on another input |
| `Patch` | Replace a part by its value in another run, or in another model |
| `SetPattern` | Decide where a head looks |
| `Add` | Add a vector |

Every edit accepts `positions=` to act at some tokens only. The evaluation functions accept `edits=[...]`, so "the accuracy without these
heads" needs no new code.

The complete analyses are in `tinylm/interp/methods/`:

| File | Question that it answers |
| --- | --- |
| `copy_score.py` | Which heads look at the earlier occurrences of a name? |
| `ablation.py` | Does removing these heads hurt more than removing random heads? |
| `forced_attention.py` | Does the model become right when the heads look at the right place? |
| `patching.py` | Which part carries the difference between two inputs or two models? |
| `attribution.py` | Which parts push the prediction towards the right answer? |
| `trace_interventions.py` | What happens to a complete trace under these changes? |

**To add an analysis**, add a file there. Start it with the idea in words, then write one function that returns a pandas DataFrame. Compare
with a control, such as random heads, and choose the heads on other items than those used to measure the effect.

## 15. The store: build once, use again

Large datasets and models are used by several cells. Put the function that builds one under `@stored`. The first call builds it, and the
next call with the same arguments returns it:

```python
from tinylm.data import tinypy
from tinylm.data.records import Dataset
from tinylm.store import stored


@stored("datasets", load=lambda folder: Dataset.open(folder / "programs.jsonl.gz"))
def programs(language, n, seed, *, out):                    # `out` is the folder to write to
    tinypy.generate(language, n=n, seed=seed).save(out / "programs.jsonl.gz")


data = programs("alpha", 50, seed=1)       # computed
data = programs("alpha", 50, seed=1)       # read again from the store
```

- The arguments identify the item, so give everything that changes the output as an argument.
- If you change the code of the function, increase the version: `@stored("datasets", version=2)`. Or use `--fresh` once.
- When two jobs need the same item, one builds it and the other waits.
- `python -m tinylm store ls` lists the items. `config.json` of each run lists the items that it used.
- Nothing is deleted for you. Delete old items yourself when you need space.

## 16. Original scripts

Some published results were produced by scripts that are older than TinyLM. They are in [`originals/`](originals/README.md), and TinyLM runs
them **without changing them**, so that the result can be obtained as it was the first time:

```
from tinylm import legacy
out = legacy.run("originals/<folder>/<script>.py", args=["--option", value], outputs=["results.json"])
```

The script runs in its own folder inside the folder of the run (`legacy/<name>/`). What it prints goes to `log.txt`. `config.json` records
the command and a checksum of the script. `outputs` are copied to the folder of the run.

Use the library for new work. Use an original script to reproduce an old result, or to check that a new version gives the same numbers.

## 17. The `names/` questions

These questions run Zakaria's code for small models trained on real code (`originals/other_models`). If you know the original scripts,
[`new_experiments.txt`](new_experiments.txt) says where each one is.

**Settings.** `--model` is the name of a **trained model**, not a list of training settings. For example,
`starcoder-codeparrot-lr3e-4-halfvar-s2` is:

| Part | Meaning |
| --- | --- |
| `starcoder` | The architecture. Also `llama`, `gpt_neox`, `starcoder-mha` (one key and value per head), `starcoder-w320` (width 320) |
| `codeparrot` | The training dataset |
| `lr3e-4` | The learning rate used to train it: 0.0003 |
| `halfvar` | The change made to the variable names of the training data. Nothing means the original code. Also `names-random`, `names-exchange`, `names-familiar`, `names-plain`, `slots`, `slotsall` |
| `s2` | The training seed. The baseline without a seed in its name uses seed 2 |

To train a model with another learning rate, copy a file of `originals/other_models/configs/`, change `lr`, and add a line to `MODELS` in
`questions/names/runner.py`.

`--experiment` is the name of the analysis, for example `pointer` or `conflict`. `--help` lists them, and the README of the question
explains them.

**The working folder.** The trained models and the prepared data are in one folder, which the profile calls `other_models_work`:

```
models/<model name>/model                               the trained models
experiments/starcoder-codeparrot-lr3e-4/corpus          the functions used to evaluate
experiments/starcoder-codeparrot-lr3e-4/lexicon         the names and their frequencies in the training data
datasets/<dataset>/{data,packed}                        training data, needed only to train
datasets/multilang/{train,test}                         functions in four languages, for names/reference_tokens
benchmarks/                                             prepared benchmarks
```

`names/models_19m` builds all of it, one step at a time (`--job`). A step whose result exists is skipped.

**Trying it without models.** Smoke runs use small random models, made by one command:

```bash
python questions/names/smoke_fixtures.py ~/tinylm_smoke          # downloads one tokenizer
export TINYLM_PROFILE=~/tinylm_smoke/profile.json
python questions/names/pointer/experiment.py --smoke --model starcoder-codeparrot-lr3e-4 --experiment pointer
```

Set `TINYLM_PROFILE` back to your own profile afterwards.

**Results.** The summary folder has `headline.csv`, with the main numbers, and `all_numbers.csv`, with every number, one per line. The
column `metric` has the name of the number in the JSON file of the original script.

**To add one of your scripts as an experiment**: put it in `originals/other_models/experiments/robustness_to_variable_renaming/`, register it
in `run.py` there like the others, then add its name to `EXPERIMENTS` in the `experiment.py` of the question.

## 18. Comparing results with a paper

`papers/<paper>/numbers*.csv` lists the numbers printed in a paper. (`papers/tinylm/` and "TinyLM paper" mean the paper that presents
this framework.) For each one, it says which question, which file and which column gives it.

```bash
cp papers/tinylm/numbers_tinypy.csv my_check.csv
python -m tinylm audit my_check.csv --recheck --write
```

The command compares each printed number with your newest run, and fills the columns `status`, `compared_against` and `audit_value`:

| Status | Meaning |
| --- | --- |
| `MATCHING EXACTLY` | Equal at the printed precision |
| `MATCHING WITH ROUNDING` | Different by one unit of the last printed digit |
| `WITHIN TOLERANCE` | A model trained again, close to the printed value |
| `MISMATCH` | Different |
| `NOT RUN` | You have not run the question that gives this number |
| `NOT CHECKED` | Cannot be checked automatically; the reason is given |

`--recheck` looks at every row again. Without it, the rows that already match keep the status of **our** runs. `--write` saves the file.

## 19. Tests

```bash
python -m pytest tests                              # everything, about 10 minutes on a CPU
python -m pytest tests/test_questions.py            # every question: README, settings, summary
python -m pytest tests -k "pointer"                 # the tests with this word in their name
```

Tests that need a model or a file that you do not have are skipped. For every question, the tests check that the README has its sections,
that `--help`, `--status` and `--dry-run` work, and that a summary without results is not an error. A new question is included
automatically. The tests of `originals/other_models` are separate: `python -m pytest originals/other_models/tests`.

## 20. Contributing

1. Make a branch from `main`: `git checkout -b my-question`.
2. Make your change. Keep it to one subject.
3. Check it: `--smoke --all` and `--smoke --summarize` for a question, and `python -m pytest tests`.
4. Update the README of every question whose description or results change.
5. Commit, push your branch, and open a pull request to `main`.

Some rules keep the results trustworthy:

- **No results, models or datasets in the repository.** They go to the results folder and to the store.
- **No path, account or user name in the code.** They go to the profile, which is not committed.
- **Do not change a setting only to obtain an expected number.** Find out first why the numbers differ, and write it in the README.
- **Report what failed and what was not run**, with the number of seeds.
- **Do not edit a script of `originals/` to change an experiment.** Write a new question.
- **When you change the library**, add a test, and describe the function at its beginning, with an example.
- **The license is MIT.** Contribute only code that can be under it.
- **Keep TinyLM self-contained.** Nothing in `tinylm/` may use a file outside it. A test checks it. New packages go to `pyproject.toml`.
- **Update this guide** when you add an option, a command or a way to extend the framework.

## 21. All the commands

| Command | What it does |
| --- | --- |
| `python questions/<topic>/<name>/experiment.py ...` | Runs an experiment ([options](#the-options-of-every-experiment)) |
| `python -m tinylm list [what]` | Prints what is supported: `questions`, `models`, `datasets`, `benchmarks`, `recipes`, `names` |
| `python -m tinylm new topic/name` | Creates a question |
| `python -m tinylm runs topic/name [--all]` | Lists the finished runs of a question; with `--all`, also the others |
| `python -m tinylm store ls [kind]` | Lists the stored items, for example `models` |
| `python -m tinylm audit [files] [--recheck] [--write]` | Compares the numbers of a paper with your results |
| `python -m tinylm lanes worker --queue Q --gpus 0 --name N` | Runs queued cells on a machine without Slurm |
| `python questions/names/smoke_fixtures.py OUT` | Makes the small random models for the smoke runs of `names/` |
| `python -m pytest tests` | Runs the tests |

| Environment variable | Meaning |
| --- | --- |
| `TINYLM_PROFILE` | Your profile |
| `TINYLM_RESULTS`, `TINYLM_STORE` | The two folders, without a profile or instead of those of the profile |
| `PYTHONHASHSEED=0` | Needed to obtain the same random choices in every run |
| `TINYLM_ORIGINALS` | Another folder to use in place of `originals/` for the TinyPy scripts. Rarely needed |

## 22. Problems and solutions

| Message or problem | What to do |
| --- | --- |
| `No 'results' folder is configured` | Set `TINYLM_PROFILE`, or `TINYLM_RESULTS` and `TINYLM_STORE` |
| `The profile has no path '...'` | The cell needs a file or a model that your profile does not name. Add it under `paths`, or choose a cell that builds it |
| `.../model is missing: train it first` | Train the model with the command in the message, or put it in `other_models_work` |
| `smoke runs need the fixtures` | Run `python questions/names/smoke_fixtures.py OUT`, and set `TINYLM_PROFILE=OUT/profile.json` |
| `give --model --experiment, or --all` | A setting has no value. Give one to each, or add `--all` |
| `No finished run of '...' has a file '...'` | Run the cells before `--summarize` |
| `--all` runs nothing | Every cell is finished. Use `--again` to run them again |
| A cell stays `running` but nothing runs | The job was killed. Start the same command again |
| My change of the code has no effect | The result is a finished cell (use `--again`) or a stored item (use `--fresh`) |
| The GPU memory is not enough | Make `micro_batch` smaller in the recipe |
| `No executor 'cluster' in the profile` | Add it to `executors` in your profile |
| `Slurm says this job would preempt others` | The job would stop the job of somebody else. Choose another partition |
| An error inside `transformers` | Check the version: `pip show transformers` must say 5.5 |
| Two runs give slightly different numbers | Set `PYTHONHASHSEED=0`. Another GPU or another version of `torch` also changes the last digits |

If this does not help, open an issue with the command, the last lines of `log.txt`, and `config.json` of the run.
