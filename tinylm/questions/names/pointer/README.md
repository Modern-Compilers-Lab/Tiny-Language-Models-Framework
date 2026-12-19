# Do the copy heads point at the wrong variable? (pointer, probe, conflict, continuation, alias, routes)

Status: run on the five baseline models (17 Dec 2026, 30 cells) and the three halfvar models (18 Dec 2026, 18 cells). Papers: none yet (Zakaria's pointer line). Compute: 6 analyses x 8 models, about 15-90 A100
minutes each (6_model_experiments asks 1:30 h for pointer), about 40 A100-hours on the cluster.

## Question

At the first token of a renamed name nothing can be matched, so the copy heads act as a pointer
over the variables already written. Do they fail to retrieve a name, or do they hedge among
variables? Could some head point at the right variable (probe)? When the name and the code
structure disagree, which wins (conflict)? Once one token of the name is written, do the queries
and keys recover (continuation)? Does a renaming wrapper help without training (alias)? Which
terms (route, structure, name) decide the chosen variable (routes)?

## Hypothesis

The heads point at the wrong variable rather than spreading attention; a low-rank probe on the
same stream can find the correct variable (the information is present); with exchanged names
the model follows the name over the structure; at the second token, matching works again.

## How the experiment works

- Models: baseline lr 3e-4 StarCoder seeds 2 and 3, halfvar seeds 2 and 3, Llama plain and
  halfvar, StarCoder MHA and width 320 (names/models_19m).
- Inputs: corpus and lexicon of the baseline (their 6_model_experiments uses them for every model:
  same functions, same tokenizer); `paper.json` budgets.
- Analyses, their `run.py experiment mechanistic --experiments <module>` (6_model_experiments tasks
  0, 6-10):
  - `pointer`: per half-B item and candidate variable, every head's attention, its direct logit,
    and the logit with every variable hidden; then the attention of the `--ks` top heads edited
    (power, restricted to variables, own first choice, 25-100% onto the correct variable), with the
    same edits at `--pointer-controls` positions where no variable follows; self-checks.
  - `pointerprobe`: rank-64 query and key maps trained on half A of the stream a layer reads, to
    rank the correct variable first; trained on OOD, original or both, tested on half B.
  - `conflict`: original, familiar (frequent training names), unseen and exchanged namings; how
    often the first choice is the correct variable, its twin or another.
  - `continuation`: the token before a multi-token name and its first token: best-head copy score,
    first choice of the three best heads, model accuracy, with original, familiar, unseen names.
  - `alias`: the wrapper that renames variables to letters, generic names, role names or
    reference tokens before reading, without training.
  - `routes`: the route, structure and name terms of the choice of a variable.

## How the results answer the question

- Confirmed if, on unseen names, the top heads' first choice is a wrong variable in most failed
  items (pointer), the probe's half-B top-1 is well above the best real head, and with exchanged
  names the twin is chosen more often than the correct variable (conflict).
- Refuted if failed items show diffuse attention (no wrong-variable peak) or the probe does no
  better than the heads.
- Match: Zakaria's runs are the reference; `all_numbers.csv` (every scalar by analysis and model).

## How to run it

On the cluster (A100), after names/models_19m:

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU, tiny fixture model, toy budgets; pointer about 45 s, alias about 2 min):
`python experiment.py --smoke --model starcoder-codeparrot-lr3e-4 --experiment pointer`.

## Results

Run folders: `names/pointer/2026-12-17_*`, summary `2026-12-18_004317_summary`. Five models trained
on the original names (one run each; StarCoder has two seeds). 13,574 uses of a variable in half B,
5.97 candidate variables on average, so a random choice is right .217 of the time.

**Partly confirmed.** The heads choose a wrong variable in most failures, as expected. But they do
so while spreading their attention, and the name does not win against the structure.

| unseen names | StarCoder | StarCoder s3 | MHA | width 320 | Llama |
|---|---|---|---|---|---|
| accuracy, original names | .569 | .573 | .568 | .646 | .626 |
| accuracy, unseen names | .359 | .367 | .373 | .429 | .420 |
| first choice of the top heads is right, when the model is wrong | .289 | .279 | .293 | .303 | .313 |
| mean largest share of one variable, of the attention on variables | .436 | .413 | .405 | .396 | .426 |
| accuracy, heads forced onto their own first choice | .407 | .410 | .383 | .401 | .425 |
| accuracy, 25% of the attention moved to the right variable | .730 | .757 | .726 | .538 | .607 |
| accuracy, all the attention on the right variable | .855 | .861 | .838 | .745 | .782 |
| best single head: right variable first | .407 | .417 | .434 | .421 | .533 |
| best probe: right variable first | .514 | .519 | .515 | .566 | .575 |

("Top heads" are the three best copy heads. The best head and the best probe layer are the best of
those tested on the same items, so both are slightly optimistic.)

1. **Wrong variable or spread attention: both.** When the model is wrong, the first choice of the
   heads is a wrong variable about 70% of the time, so their first choice is little better than a
   random one (.28-.31 against .217). The attention is also spread: the largest share is about .4,
   and it exceeds one half for only 21-30% of the uses. Concentrating the attention on the heads' own
   first choice changes accuracy by -.03 to +.05, so sharper attention alone does not repair the choice.
2. **The output follows the heads.** Moving a quarter of their attention to the right variable gives
   .54-.76, more than the same models reach on the original names in three of the five cases.
3. **Part of the information is present.** A rank-64 probe finds the right variable more often than
   the best head in all five models, by .08-.15 in four of them and by .04 in Llama.
4. **Structure weighs more than the name.** When the names of two variables are exchanged, the models
   still prefer the right variable to the one that now carries its name (.51-.56 against .16-.17
   among the variables). This refutes the part of the hypothesis that says the model follows the
   name. In logits, the structure term is 3.1-3.6 and the name term 1.3-1.5 (routes). The name still
   matters: without any variable to read, the exchanged name is preferred (.28-.30 against .18-.19).
5. **The second token is easy.** Once the first token of an unseen name is written, accuracy is
   .92-.93. The failure is in choosing the variable, not in writing its name.
6. **A wrapper helps without training.** Renaming the variables to single letters before reading
   raises accuracy on unseen names from .359-.429 to .459-.549, about half of the loss.

Zakaria's own numbers for these analyses are not available here, so there is no comparison with them.

**Models trained on 50% renamed code (runs of 18 December 2026), summary `2026-12-18_111737_summary`.** Halfvar
StarCoder seeds 2 and 3 and halfvar Llama seed 2, all six analyses, one run each. "Best probe" here is the best of the
probed layers for every model, so the plain StarCoder values differ slightly from the table above.

| unseen names | StarCoder s2 | StarCoder s3 | halfvar s2 | halfvar s3 | Llama | Llama halfvar |
|---|---|---|---|---|---|---|
| accuracy, original names | .569 | .573 | .565 | .565 | .626 | .619 |
| accuracy, unseen names | .359 | .367 | .456 | .454 | .420 | .509 |
| first choice of the top heads is right, when the model is wrong | .289 | .279 | .300 | .314 | .313 | .348 |
| accuracy, heads forced onto their own first choice | .407 | .410 | .446 | .459 | .425 | .539 |
| accuracy, 25% of the attention moved to the right variable | .730 | .757 | .796 | .763 | .607 | .811 |
| accuracy, all the attention on the right variable | .855 | .861 | .885 | .898 | .782 | .898 |
| best single head: right variable first | .407 | .417 | .460 | .490 | .533 | .596 |
| best probe: right variable first | .516 | .516 | .556 | .566 | .593 | .629 |
| second token of an unseen name, accuracy | .921 | .929 | .966 | .966 | .934 | .976 |
| renaming wrapper to letters, accuracy | .459 | .479 | .488 | .494 | .534 | .544 |

In both architectures, halfvar training raises accuracy on unseen names by about .09 without changing it on original
names. The best head and the probe both improve. When the model is still wrong, the heads' first choice improves only a
little (.30-.31 against .28-.29 for StarCoder, .348 against .313 for Llama). So more name diversity makes the model wrong
less often, but when it fails the variable choice is still close to chance (.217). The probe stays ahead of the best head
(by .08-.10 for StarCoder, .03 for Llama halfvar). Limits: two halfvar seeds for StarCoder, one for Llama, one run each.

## Notes

- 2026-12-11: native port pending; their code runs unchanged. In their 6_model_experiments the
  analysis outputs sit under `<experiments>/<model>/<entry>`; here each cell is its own run folder.
