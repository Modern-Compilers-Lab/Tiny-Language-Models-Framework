# Variable-renaming experiment

Decoder-only code models often fail when the local variables of a program are
renamed, even though the program means the same thing. This experiment measures
that brittleness on the framework's models and looks for its mechanism inside the
model: which attention heads copy an earlier variable name, what happens when
they are removed, and whether redirecting them repairs a failure. It reproduces
the protocols of *Understanding Brittleness to Variable Renaming in Decoder-Only
Code Models* (Sections 4.5, Appendices D.5 and E.2) on any checkpoint trained by
`train`.

The implementation is in
[`experiments/robustness_to_variable_renaming/`](../experiments/robustness_to_variable_renaming/).
Every action runs from the repository root through `run.py experiment`. See
[setup](environment.md) for the Python environment and the
[command reference](commands.md#experiment-commands) for the action list.

## Models

The experiment accepts the three model families of
[models and training](models-training.md): Small StarCoder (`gpt_bigcode`,
multi-query attention), Small Llama (`llama`, also with grouped-query attention)
and Small GPT-NeoX (`gpt_neox`). `--model` takes either a training run directory
(the experiment reads its `model/` folder) or a Hugging Face model directory.
Checkpoints load through `models.HFModel` in float32 with eager attention, because
the analyses read attention weights. The tokenizer must be a fast tokenizer with
character offsets, as the framework's default `bigcode/tiny_starcoder_py` is.

Head counts are read from each model config. With the small presets (20 layers,
3 heads) a model has 60 heads, enough for the paper's budgets of up to 15 ablated
heads and 12 forced heads, each with a disjoint random control set.

## Folder layout

| File | Contents |
| --- | --- |
| `prepare_corpus.py` | Builds the evaluation corpus and the ClozeTest cache |
| `lexicon.py` | Records the names and tokens of the training data, which OOD names are checked against |
| `transform.py` | Creates the `plain`, `halfvar` and `highdiv` training sets |
| `exp_*.py` | One entry point per paper result (table below) |
| `run.py` | The four mechanistic protocols in one process; `--suite paper` runs every entry point |
| `copyscore.py`, `meanablate.py`, `force.py`, `firsterror.py` | Mechanistic scoring functions |
| `qkov.py`, `upstream.py`, `idswap.py`, `qkfail.py`, `circuits.py` | The A3, A4, ID-to-ID and QK experiments, and what they share |
| `tasks.py`, `pilot.py` | Behavioural tasks and the D.5 pilot measures |
| `adapter.py` | Checkpoint loading and per-head access for the three architectures |
| `env.py` | Process checks and access to `lib/` |
| `score.py`, `report.py` | Per-run summary metrics and the multi-seed report |
| `toy.py`, `tests/`, `fixtures/` | Random-model end-to-end check, unit tests and a 40-function corpus |
| `lib/` | The original scoring library that produced the paper's numbers |
| `paper.json` | The paper's budgets, usable with `--config` |

## 1. Record the training names

The library renames a variable to a random lowercase name that does not occur in
the same function. It never looks at the training data, so many of these names are
not out of distribution. On the first 20,000 CodeParrot documents, all names of one
or two letters and almost half of those of three letters already occur.

`lexicon` records what training contained, and every action that renames then
checks its names against it:

```powershell
python tinylm/originals/other_models/run.py experiment lexicon --input PLAIN.jsonl HALFVAR.jsonl HIGHDIV.jsonl --output LEXICON_PLAIN --tokenizer CHECKPOINT --audit-corpus CORPUS
```

List the training JSONL of every condition, so that all models are scored on the
same names. A name counts as seen if it is a run of lowercase letters anywhere in
those files, in code, comments or strings: `total_count` makes both `total` and
`count` seen. Rejected names are drawn again with the same seed, so all models see
identical views. Every run stores the check in its result under `names`.

There is no unseen name of one letter, and usually none of two, so those variables
get the shortest unseen length instead (`lengthened_from` counts these draws). The same-length
rule therefore holds only from about three letters. The tokens of an OOD name are
still ordinary tokens: the check covers whole names, not their pieces.

The first `--input` also sets `variables.json`, the names of the
[ID-to-ID experiment](#7-further-experiments), and with `--tokenizer`
`token_counts.npy`, the training frequencies of A3. `--packed PACKED` reads these
counts from the tokens written by `pack` for the first `--input`, which is much
faster on a full corpus. Both depend on the training
condition, so build one lexicon folder per condition, listing its JSONL first. The
seen names are the same in each, because the list of files is. `--audit-corpus` writes
`audit.json`, the share of names of the unchecked renaming that occur in training. It
reads a corpus, while the ClozeTest cache needs a lexicon, so on a new setup run
`prepare` without `--cloze`, then `lexicon`, then `prepare` again with `--cloze`.

`--lexicon LEXICON` is required by every action below, with one exception: to
reproduce the paper's numbers, pass `--allow-seen-names` instead, which keeps its
original renaming.

## 2. Prepare the evaluation corpus

All experiments read one folder passed as `--corpus`:

```powershell
python tinylm/originals/other_models/run.py experiment prepare --out CORPUS --n 2000 --cloze 3000 --lexicon LEXICON_PLAIN
```

`real6_corpus.json` holds CodeSearchNet Python TEST functions that pass the
paper's filters: 120 to 2,000 characters, parseable, at least three local
variables and one integer literal, names of at most 20 characters. They are kept
in source order and the first `--n` are written. The source is the first complete
local CodeSearchNet download found under `other_models/runs/` with a
`python/test-*.parquet` file, or `--source DIR`; otherwise only the test split is
downloaded. CodeSearchNet TEST functions are already excluded from the training
corpora (see [datasets](datasets.md)).

`--cloze N` also writes `cloze_all_items_n<N>.json`, needed by the bench group of
the tasks. It is described under [shared benchmark data](#shared-benchmark-data).
Its renamed views are stored in that file, so it needs `--lexicon` too, and the tasks
stop if the file was prepared with another lexicon.

Pass the experiments an `--n` no larger than the corpus. The library serves the
first `--n` functions of a larger corpus and stops with "cached real6 corpus does
not match the design" when the corpus is too small. `fixtures/real6_corpus.json`
has 40 functions and is meant for tests (`--n 40`).

## 3. Training conditions

The paper compares models trained on the same documents with different variable
names. `transform` applies the paper's treatment (`lib/corpus.py`) to a prepared
training JSONL:

| Mode | Treatment |
| --- | --- |
| `plain` | Original code |
| `halfvar` | About half of the eligible local bindings of each document get fresh names |
| `highdiv` | Every eligible local binding gets a fresh name |

```powershell
python tinylm/originals/other_models/run.py experiment transform --input tinylm/originals/other_models/runs/datasets/data/codesearchnet.jsonl --output tinylm/originals/other_models/runs/halfvar-s2/train.jsonl --mode halfvar --seed 2
python tinylm/originals/other_models/run.py train --arch llama --data tinylm/originals/other_models/runs/halfvar-s2/train.jsonl --seed 2 --run tinylm/originals/other_models/runs/halfvar-s2/model-run
```

Fresh names are unique across the corpus, so the treatment raises name diversity.
Only identifier spans change; comments, strings, attributes and imports are kept,
as are row order, IDs and other fields. The manifest written next to the output
records changed rows, renamed bindings, hashes and the number of distinct variable
names before and after (over the first 2,000 rows). Train every condition with the
same recipe and seeds, and label each analysis with `--arm` and `--training-seed`.

## 4. Behavioural robustness

| Paper item | Action | Output in `RUN/results/` |
| --- | --- | --- |
| Figure 6, Table 4 (identifier reproduction) | `tasks --group idrep` | `tasks_idrep.json` |
| Figure 6, Table 4 (misuse localization, ClozeTest) | `tasks --group bench` | `tasks_bench.json` |
| Appendix D.5 non-identifier accuracy | `nonidentifier` | `pilot_comp.json` |
| Appendix D.5 misuse detection | `misuse-detection` | `pilot_vm.json` |

```powershell
python tinylm/originals/other_models/run.py experiment tasks --group idrep --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_IDREP --device cuda
python tinylm/originals/other_models/run.py experiment tasks --group bench --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_BENCH --device cuda --n-sample 3000
```

Each test function is scored as written (N = 0) and after renaming N = 1, 2, 4
and 8 of its variables. Every renamed variable gets a random lowercase name of
the same length that does not occur in the function or in the training data, with
a seed fixed per function and N, so all models see identical views. Every renaming is verified by
applying its inverse.

- **Identifier reproduction.** Teacher-forced. At every repeated use of a variable,
  the model's most likely next tokens must reproduce every token of the name.
- **Variable-misuse localization** (after CuBERT). One use of a variable is
  replaced by another variable in scope. Every candidate edit is scored by the
  length-normalised log-likelihood of the whole edited function; the best edit must
  be the modified position. Ties count as wrong. At most 150 candidates per item
  and `--n-items` items (1,600 in the paper).
- **ClozeTest-all.** Only items whose answer is not a renamable variable are kept.
  The model ranks the single-token candidates given the code before the mask.
- **D.5 non-identifier accuracy.** Teacher-forced next-token accuracy at tokens
  that do not overlap a variable name, before and after renaming every variable.
- **D.5 misuse detection.** A two-way choice between the correct function and a
  copy with one misused variable (chance 0.5). It is a different task from the
  localization above, so the two accuracies are not comparable.

Two numbers are kept per task and rename level: **accuracy** over all items, and
**retention**, the fraction of the items correct at N = 0 that are still correct
at N, stored as `{k, n, rate}`. Undefined values are `null`, for example a
retention with no correct baseline item. The misuse-detection scorer also reports
`null` retention when fewer than 30 items were correct at N = 0.

## 5. Mechanistic analyses

These analyses share one item definition. An **item** is a use of a local
variable whose name already appeared earlier in the same function. Each item is
scored twice with teacher forcing: in the original function (ID) and after every
local variable is renamed to a random same-length name that is absent from the
training data (OOD). The **decision** is
the most likely token at the position just before the name, compared with the
name's first token. Functions are split at random into halves A and B: heads are
ranked on half A of the renamed functions and every intervention is measured on
half B, so selection and measurement never share data.

| Paper item | Action | Output in `RUN/results/` |
| --- | --- | --- |
| Figure 7A copy score | `copy-score` | `copyscore.json` |
| Section 4.5 zero ablation | `zero-ablation --kmax 15` | `copyscore.json` with the ablation curve |
| Figure 7B mean ablation | `mean-ablation --kmax 15` | `meanablate.json` |
| Table 6, Appendix E.2 forced attention | `forced-attention --ks 3,12` | `force.json` |
| Appendix E.2 paired first error | `first-error` | `firsterror.json` |

```powershell
python tinylm/originals/other_models/run.py experiment copy-score --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_HALFVAR --run RUN_COPY --device cuda --arm halfvar --training-seed 2
```

- **Copy score.** For each head, the attention mass that the decision position
  puts on the first tokens of earlier occurrences of the same variable, averaged
  over items. Figure 7A reports the largest half-B score among the five heads
  ranked highest on half A. This maximum is biased upwards by selection.
- **Zero ablation.** The k = 1..kmax highest-ranked heads are removed by zeroing
  their slice of the attention output projection input, against 10 random sets of
  k other heads (50 at k = 3). Reported: first-token accuracy on half B.
- **Mean ablation.** As above, but each removed head's output is replaced by its
  mean over the half-A tokens of the same view. This removes what the head reads
  from the context while keeping its average output, so the rest of the model is
  not pushed off its usual input range.
- **Forced attention.** On failures (correct in the original, wrong after
  renaming), the attention row of the k top heads at the decision is replaced by
  equal weights on the earlier occurrences of the same variable, and the head
  outputs are recomputed from the model's own value vectors. A **repair** is a
  failure that becomes correct. Controls: k random heads from the same layers with
  the same targets, and the same heads pointed at the other variables of the
  function. A self-check confirms that giving every head its own attention row
  reproduces the model (difference at most 5e-5, no prediction changed).
- **Paired first error.** For names correct in the original and wrong after
  renaming, the position of the first wrong token in the renamed name: its first
  token, a later token, or the end (the next prediction would continue the
  identifier). Reported overall and by the number of tokens of the name.

`--layers` and `--heads` restrict the heads that can be ranked, which changes the
protocol. A budget that leaves too few heads for disjoint random controls fails
with an explicit message. `mechanistic` runs all four protocols in one process and
also writes `metrics.json`, recomputed from the result files; `--resume` skips
completed protocols after checking that the configuration and hashes match. That
check covers every option, `--experiments` included, and every source file, so a job
submitted for one experiment needs its own `--run` folder. `--n` must equal the value
given to `prepare`. A result is written when its protocol ends, so a job killed midway
loses only the protocol it was running.

## 6. Full suite and reports

`suite` runs all nine entry points, each in its own process and subdirectory
(`fig7a`, `zero`, `mean`, `force`, `firsterror`, `idrep`, `bench`, `comp`, `vm`).
`--entries` runs only some of them, for example one per cluster job:

```powershell
python tinylm/originals/other_models/run.py experiment suite --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_ROOT --device cuda --config tinylm/originals/other_models/experiments/robustness_to_variable_renaming/paper.json
python tinylm/originals/other_models/run.py experiment mechanistic --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_PLAIN_S2 --device cuda --arm plain --training-seed 2
python tinylm/originals/other_models/run.py experiment report --runs RUN_PLAIN_S2 RUN_PLAIN_S3 RUN_HALFVAR_S2 RUN_HALFVAR_S3 --out REPORT
```

`paper.json` holds the paper's budgets: 2,000 functions, context 320, k = 1..15,
10 random controls (50 at k = 3) and forced attention at k = 3 and 12. Command-line
options override it. `report` takes `mechanistic` runs (all four protocols in one
directory, one run per trained model), groups them by `--arm` and writes
`summary.json`, `summary.csv` and `curves.csv` with the mean and sample standard
deviation over training seeds. It rejects two runs with the same arm and seed.

Every run writes `config.json` with the options and the SHA-256 of the corpus,
checkpoint files and experiment sources, `logs/run.log` and its result JSON. The
mechanistic runs also write `environment.json`.

## 7. Further experiments

These go beyond the paper. They need `--lexicon` and are not part of `suite`, and
`report` does not read them. Each writes one JSON to `RUN/results/`.

| Question | Action | Output |
| --- | --- | --- |
| Is a seen name as damaging as an OOD name? | `id-to-id` | `idswap.json` |
| Do copy heads fail to find the name, or to write it? (A3) | `qk-ov` | `qkov.json` |
| Which earlier components tell a copy head where to look? (A4) | `upstream` | `upstream.json` |
| Why does a copy head look in the wrong place? (QK1, QK2, QK3, QK5) | `qk-failure` | `qkfail.json` |
| Do the copy heads fail to retrieve a name, or do they hedge among variables? | `pointer` | `pointer.json`, `pointer_items.npz` |
| Could a head of this model point at the right variable? | `pointer-probe` | `pointerprobe.json` |
| Is the loss caused by unseen names, or by names that do not fit? Which wins when the name and the structure disagree? | `conflict` | `conflict.json`, `conflict_items.npz` |
| Do the queries and keys handle renamed variables once a token of the name is written? | `continuation` | `continuation.json` |

`conflict` scores the same items under four namings of the local variables: the original
names, other frequent names of the training data (familiar tokens that do not fit), unseen
names, and the names of the function exchanged among its variables. With exchanged names the
name that the context expects sits on another variable, its twin; the summary gives, for the
whole model, for the names alone (every variable hidden) and for the copy heads, how often the
first choice is the correct variable, the twin or another one.

`continuation` takes the uses of a variable whose name has at least two tokens and measures two
neighbouring positions: the token before the name, where the first token has to be chosen among
the variables, and the first token of the name, where the second token can be found by
matching. For each it gives the copy score of the best head, the first choice of the three best
heads and the accuracy of the model, with original, familiar and unseen names.

`pointer`, `pointer-probe`, `conflict` and `continuation` also run on published models of the supported
architectures (GPT-BigCode, Llama, GPT-NeoX and Qwen2, which is read as Llama). Pass `--bos`
for models trained with a BOS token at the start of every text (DeepSeek-Coder, CodeLlama),
and `--limit N` to score the first N functions only.

```powershell
python tinylm/originals/other_models/run.py experiment pointer --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_POINTER --device cuda
python tinylm/originals/other_models/run.py experiment pointer-probe --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_PROBE --device cuda
python tinylm/originals/other_models/run.py experiment conflict --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_CONFLICT --device cuda
python tinylm/originals/other_models/run.py experiment continuation --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_CONTINUATION --device cuda
python tinylm/originals/other_models/run.py experiment id-to-id --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_SWAP --device cuda
python tinylm/originals/other_models/run.py experiment qk-ov --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_QKOV --device cuda
python tinylm/originals/other_models/run.py experiment upstream --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_UP --device cuda
python tinylm/originals/other_models/run.py experiment qk-failure --model CHECKPOINT --corpus CORPUS --lexicon LEXICON_PLAIN --run RUN_QK --device cuda
```

**Pointer.** At the first token of a name nothing can be matched, so the copy heads are
read as a pointer over the variables already written in the function (the candidates).
For every item of half B and every candidate, `pointer_items.npz` holds the attention
of every head on the candidate, the logit this attention writes directly to the
candidate's first token, and the candidate's logit with and without every variable
hidden. The attention of the `--ks` highest-ranked heads is then edited at the
decision: raised to a power, restricted to variables, placed on the heads' own first
choice (no answer used), or moved by 25 to 100% onto the correct variable. The same
edits without the answer run at `--pointer-controls` positions per function where no
variable follows. `pointer.json` gives the summary; `pointer_analysis.py FILE.npz`
recomputes it without a model. Hidden positions use an attention mask, so the
experiment runs on GPT-BigCode, Llama and GPT-NeoX. Self-checks: an empty mask and a
head forced onto its own attention reproduce the logits, and attention times values
rebuilds the head outputs.

**Pointer probe.** One query map and one key map of rank `--probe-rank` (64) are trained
on the frozen stream that the heads of a layer read (`--probe-layers`), on half A, to
give the correct variable the highest score among the candidates. It is trained with
OOD names, with the original names, or both, and tested on half B in both views, next
to every real head scored the same way.

**ID to ID.** The evidence for studying OOD names only holds if a model copes with
other names it knows. Each function is scored as written, with every local renamed
to a frequent training name of the same length (`--id-pool`, 3,000 names by default)
that is not already a word of the function, and in the OOD view. `retention_gap` is OOD minus ID-to-ID retention on the same
items, with a 95% interval that resamples functions. OOD names have more tokens than
real ones, so `matched_tokens` repeats the comparison on items whose new names have
equal token counts, and `matched_length` drops the OOD names that had to be lengthened.
Low ID-to-ID retention means that a seen name is not enough, and that the problem
is not only unfamiliarity. Rates with fewer than 30 items are `null`.

**A3.** A failure is split by what the top heads do. A head *finds* the name if the
best earlier occurrence is its most attended position. It *writes* the name if, with
its attention set to the occurrences, the correct token is among the `--ov-rank`
(10) highest logits of its direct contribution, read through the final norm.
`failure_table` crosses the two with the forced-attention repair rate.
`failure_table_same_token` and `by_frequency_same_token` leave out items whose correct
token is not the token at the earlier occurrences, because the name splits differently
there, as a head cannot copy a token that is not in the context. Such tokens tend to be
rare, so read any frequency effect on these tables. `by_frequency`
gives failure and repair rates by training frequency of the correct token, which tests
whether unrepaired failures are the rare tokens. `weights` scores the heads without
any function, from the weight matrices and from isolated tokens. `decisions` holds
one record per failure, so other thresholds need no new run. Frequencies are those
of the token, not of the name: an unseen name can start with a common token.

**A4.** Each local is renamed twice: to a frequent name and to an unseen one with the
same token count. Functions whose tokens then differ outside the names are dropped,
so that all positions line up. Almost no unseen name is a single token, so A4 only
uses frequent names of a token count with at least 50 unseen names, which leaves out
most one-token names; `familiar_token_counts` records what is left. For items right with the familiar name and wrong with
the unfamiliar one, the change in one component's output between the runs is added
to the input of a copy head's key or query, only at the decision. The `all` sender
patches the whole stream, on the key, on the query, and on both together
(`both_sides_all`). A one-sided patch compares a familiar key with an unfamiliar query
or the reverse, and if both carry the name they stop matching, so attention on the
answers can fall; read each side against the patch of both. `senders` then ranks every
earlier head and MLP by what it recovers. Controls are the same patch on random heads,
and forcing attention onto the answers as a ceiling. `candidates` lists induction and previous-token heads. Each sender costs two
forward passes per side and batch, so `--senders top-level` is much cheaper and
`--max-items` (400) caps the pairs. `--item-filter wrong` keeps every item that is wrong
with the unfamiliar name, for a model too untrained to have failures.

**QK.** The `--qk-heads` (3) copy heads are ranked on split A as in A3. Items are on
split B: a failure is right with the original names and wrong after renaming, a
retained item is right in both. Each head is reported separately in `heads`.

- **QK1** splits the score margin of the best earlier occurrence over the most
  attended other position. The residual stream entering the head is a sum of parts:
  token embedding, position embedding, every earlier head and MLP, and biases. With
  the norm's scale taken from the real run, query and key are linear in these parts,
  so the margin is exactly the sum of a query-part by key-part matrix. `qk1` gives
  this matrix by group for renamed failures, the same items with the original names,
  and retained items. `largest_drops` lists the parts whose contribution falls most
  under renaming, on the key side and on the query side. `by_distractor` splits the
  failures by what the wrong position is. QK1 needs learned absolute positions, so it
  runs on GPT-BigCode only (`qk1_supported`).
- **QK2** describes the keys: attention on the earlier occurrences, the margin over
  the best other variable, the norm of the correct key and of other variables' keys,
  their largest cosine, the mean cosine between the keys of different variables, and
  the embedding norm of the correct token. Keys share a large common part, so the
  cosines are taken after subtracting the mean key of the context. `by_frequency`
  bins these by training frequency of the correct token. Keys are taken before any
  rotation.
- **QK3** sorts each head's most attended position into the correct occurrence,
  another piece of it, another variable or a piece of one, the first position, a
  token of the correct name elsewhere, a delimiter, another identifier, or other.
  `failure_detail` adds distances, whether a wrong variable is the most recent one,
  and whether the wrong token is more frequent in training than the correct one.
  `knockout` removes each head's top position when it is not a correct one,
  renormalises, and records the repair rate by the class of the lead head's position.
- **QK5** fits a frequency direction per layer on split A: the mean residual stream at
  frequent name tokens minus that at rare ones (top and bottom thirds by training
  count). `validation_r` correlates the projection on it with log frequency on split
  B. At the earlier occurrences only, and only on the key side of the copy heads, it
  adds `--steer-alphas` (0.5, 1, 2) times this direction, the same amount along
  random directions (averaged over three), or rescales the token embedding to the mean norm of frequent
  tokens (`embedding_norm`). It reports the change in attention on the occurrences,
  how often a correct occurrence becomes the top position, the repair rate on
  failures and the damage on retained items. `--qk-items` (400) caps each group.

The QK run stops if the parts do not rebuild each checked margin (the log ratio of
the two attention weights) within 1e-2, or if an empty key edit moves anything.

Each run stops with an error if its checks fail: the residual stream must sum to the
model's logits, forcing a head's own attention must not change a prediction, a patch
with no change must not move anything, patching both sides from the familiar run must
give that run's attention, and no OOD name may be in the lexicon.

## 8. Reference tokens: a remedy and its evaluation in several languages

The analyses above explain the failure. This part tests a remedy that needs no retraining
from scratch and no particular architecture. A wrapper replaces a local variable by a
*reference token* before the model reads the code and puts the name back in what the model
writes; the model is adapted so that it knows these tokens.

`slots.py` adds three kinds of tokens to any tokenizer: `VREF0` ... `VREF255`, the same after
a space (`" VREF0"`, as a word of a byte-level vocabulary carries its space), and two brackets
for the spelling of a variable where it first appears: `VREF3⟦user_count⟧` declares that
`VREF3` is called `user_count`, and every later use is `VREF3` alone. `slots.restore` turns a
text with reference tokens back into names.

`languages.py` finds the local variables of a function with tree-sitter. A language is four
small tables (where a name is declared, which nodes group declared names, where an identifier
is not a variable, which uses make a name unsafe to rename); Python, JavaScript, Java and Go
are described. `functions` exports functions and builds the training files:

```powershell
python tinylm/originals/other_models/run.py experiment functions export --split train --languages python,javascript,java --limit 80000 --out DATA/train
python tinylm/originals/other_models/run.py experiment functions export --split test --limit 6000 --out DATA/test
python tinylm/originals/other_models/run.py experiment functions build --input DATA/train --languages python,javascript,java --arm handles --out DATA/handles.jsonl
python tinylm/originals/other_models/run.py experiment functions build --input DATA/train --languages python,javascript,java --arm random --out DATA/random.jsonl
```

`handles` replaces half of the local variables of each function by reference tokens with
declared spellings (a quarter of the spellings are random letters); `random` gives the same
variables random names, which is high-diversity training at the same cost; `mixed` takes
one function in two from each of these, for one adapter that knows both; `plain` keeps the
functions as they are. The files hold the same functions in the same order. `bare` replaces a
share of the local variables by reference tokens with no declared spelling, and `matched`
takes, one function in two, every local variable with a random name or every one behind a bare
reference token: the two ways the wrapper presents unfamiliar code. `matched3` adds a third
treatment in turn, every local variable behind a reference token declared with its spelling,
so that the declared reading is trained as well; it is the adapter that the improved solution
uses (`hpc/9_adapt.sbatch` arms `matched3` and `matched3py`).

`adapt` adapts a trained or published model of any architecture: a low-rank adapter on every
linear layer of the blocks, and trainable rows of the embedding and of the output layer for
the new tokens only. The result is merged and saved as an ordinary checkpoint:

```powershell
python tinylm/originals/other_models/run.py experiment adapt --model MODEL --data DATA/handles.jsonl --slots --out RUN --docs 70000 --steps 2000
python tinylm/originals/other_models/run.py experiment adapt --model MODEL --data DATA/random.jsonl --out RUN_RANDOM --docs 70000 --steps 2000
```

`--slots` adds the tokens; `--bos` starts every block with the BOS token, for models trained
that way; `--checkpointing` and `--micro-batch` fit a 7B model on one 80 GB GPU.

`crosslang` measures a model on the uses of local variables in the exported test functions,
under several namings: the original names, random letters (`unseen`), the original names
after an unseen prefix (`prefixed`: new strings that keep their meaning), names exchanged
between the variables (`swapped`: familiar names that mislead), and, for a model with the
tokens, reference tokens declared with each of these namings (`h_original`, `h_unseen`,
`h_prefixed`, `h_swapped`) or with none (`slots`).

```powershell
python tinylm/originals/other_models/run.py experiment crosslang --model RUN/model --data-dir DATA/test --out RUN/crosslang
```

It reports, per language and naming, how often the first choice of the model is the first
token of the name (`accuracy`), the whole name (`whole`), the right variable among those seen
(`among`), and how often the rest of the line written by the model, with the names put back,
is the line of the source (`line`). Which functions and items are used depends on the texts
with ordinary names only, so that models with and without the tokens are measured on the
same items; `crosslang_items.json` keeps one mark per item for paired comparisons.

An item is measured only if, in every text with ordinary names, the first token of the name
carries the same white space: nothing or one space. Byte-level vocabularies make one token of
a tab and the word after it (`"\tcount"`), while a reference token after a tab follows a tab
alone; a lone tab before a word never occurs otherwise, so it would tell the model that a
reference token comes. The same holds for a space that a rare name does not take. These
items are counted (`items_after_a_merged_prefix`) but not measured; the rule removes items,
not functions. Runs measured before the rule are brought to it without the model:

```powershell
python tinylm/originals/other_models/experiments/robustness_to_variable_renaming/crossfilter.py --run RUN/crosslang --model MODEL --data-dir DATA/test --out RUN/crosslang-clean
```

`crossfilter.py` replays the choice of functions and items with the tokenizer of the model,
refuses to continue if it does not find exactly the items that were measured, and writes the
results of the kept items, with `kept_items_with_different_leads` as a check (it must be 0).

`crosslang --renamings 7` also reads every function under seven more random renamings
(`unseen1` ... `unseen7`, drawn apart from the other namings, so that they and the items are
unchanged) and scores votes over readings (`ENSEMBLES` in `crosslang.py`): at the place of an
item, the probability of each variable (of the first token of its name in that reading) and of
every other token is averaged over the readings, and the vote is right when the right variable
has the highest average. `ens_unseen8` votes over the eight random renamings and is open to any
model; `ens_meaningless` votes over every reading without meaningful names (eight renamings,
letters, bare and declared reference tokens). A reading that does not place the name of an item
as the original names do is left out of that item's vote.

The earlier form of the remedy is kept: `transform --mode slots|slotsall` writes CodeParrot
files with bare reference tokens for training from scratch, and `alias` measures, on the
Python benchmark of this experiment, a wrapper that renames variables to letters, generic
names, role names or reference tokens without any training.

## 9. Small-scale check

Before a long run, check the installation and the code paths:

```powershell
$env:PYTHONHASHSEED = '0'
python -m pytest tinylm/originals/other_models/experiments/robustness_to_variable_renaming/tests -q
python tinylm/originals/other_models/run.py experiment toy --run tinylm/originals/other_models/experiments/robustness_to_variable_renaming/runs/toy
```

The tests check, for the five attention layouts (GPT-BigCode multi-query and
multi-head, Llama multi-head and grouped-query, GPT-NeoX), that per-head outputs
rebuilt from the attention weights and value vectors equal the model's own. They
also cover head selection, rates, the library checksums, and `--help` for every
entry point. `toy` builds a lexicon from the fixture corpus and runs the four mechanistic
protocols, A3, A4, the ID-to-ID and the QK experiments on random two-layer models of each
family. Its numbers only test the code.

A reduced suite on a trained checkpoint takes about ten minutes on a CPU:

```powershell
python tinylm/originals/other_models/run.py experiment prepare --out tinylm/originals/other_models/experiments/robustness_to_variable_renaming/runs/smoke/corpus --n 60 --cloze 40 --lexicon LEXICON
python tinylm/originals/other_models/run.py experiment suite --model tinylm/originals/other_models/runs/llama --corpus tinylm/originals/other_models/experiments/robustness_to_variable_renaming/runs/smoke/corpus --lexicon LEXICON --run tinylm/originals/other_models/experiments/robustness_to_variable_renaming/runs/smoke/llama --n 60 --limit 30 --kmax 3 --ks 3 --n-random 2 --n-random-k3 2 --n-items 20 --n-sample 40 --batch 8
```

With so few items and a briefly trained model, most rates are close to zero or
undefined; the run only shows that every protocol completes.

## Scoring library

`lib/` contains the evaluation code used for the paper (only comments and help texts were since edited);
`lib/SHA256SUMS` lists it and the tests check it (line endings are normalised, so
a Windows checkout passes). Its modules import each other by bare name, so `env.py`
adds `lib/` to `sys.path`, and on Windows it provides the `fcntl` locking the
library imports. Wrappers outside `lib/` replace the library's model loader with the framework's,
remove its progress prints and, with `--lexicon`, replace its two name generators
at run time. The files themselves stay unchanged.

| File | Role |
| --- | --- |
| `decmech.py` | Evaluation items (`real6_occs`, `token_layout`), identifier reproduction, misuse localization, ClozeTest and non-identifier accuracy |
| `whyscale.py` | The corpus filters and the renamed views |
| `varmisuse.py` | Misuse items and the two-way detection test |
| `corpus.py` | The training treatments (`FreshNames`, `rename_document_halfvar`) |
| `poolfix.py`, `perturb/` | Helpers and the tree-sitter variable extractor |
| `prep.py`, `train.py` | The original data preparation and trainer, kept for reference; the framework's trainer is used instead |

Two library properties shape the commands:

- Renamed views are seeded with string hashes, so Python must start with
  `PYTHONHASHSEED=0`. `run.py experiment` sets it for every child process; set it
  yourself when calling a script directly.
- Importing `varmisuse.py` sets `WHYSCALE_BLOCK=319` for the whole process. That
  is why identifier reproduction, the bench group and the two D.5 measures run in
  separate processes, as they did for the paper.

`misuse-detection` builds its items from the first 2,000 corpus functions. With a
smaller corpus it uses all of them; otherwise the library would download
CodeSearchNet again and overwrite the prepared corpus.

## Shared benchmark data

The ClozeTest cache reuses the framework's CodeXGLUE preparation
(`benchmark_suite.workflow.ensure_data` for `codexglue_cloze_all`), including its
gold labels recovered from CodeSearchNet, and applies the library's renaming rule
and seeds, checked against `--lexicon`, to its TEST rows. Downloads go to `--benchmark-run` (default
`other_models/runs/benchmarks`); `--benchmark-data` selects an existing prepared
folder. Rows must keep their token boundaries (`pl_tokens`), which current
preparations do; an older preparation without them needs its raw source or a new
`--benchmark-run`.

The paper sampled 3,000 ClozeTest rows with a stride over the whole set. The
shared preparation takes the first `--cloze` rows instead, so the items differ
from the paper's; the scoring is the same.
