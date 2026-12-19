# Name conditions: unseen names, or names that do not fit? (plain, random, exchange, familiar)

Status: done (19 Dec 2026): four conditions, each trained twice (two complete trainings with the same seed); the baseline is in names/paper_suite and names/pointer. Papers: none yet (Zakaria's 13_name_conditions line).
Compute: training of the four condition models is in names/models_19m
(400,000 documents each); analyses 11 entries x 5 models, about 15-60 A100 minutes each, about 30
A100-hours on the cluster.

## Question

Is the renaming loss caused by names the model has never seen, or by names that do not fit their
variable? Four models are trained on the same documents with half of the locals of every
function renamed (the same locals in every condition), only the new names differing.

## Hypothesis

Random (unseen) names in training teach the model to stop relying on the name; exchanged names
(the function's own names on the wrong variables) teach it that names can mislead; familiar
names (frequent training names) change little. On renamed test code, random >= exchange >
familiar ~ plain.

## How the experiment works

- Data (their 13_name_conditions, via names/models_19m): `augment.py --input <codeparrot jsonl>
  --mode {plain,random,exchange,familiar} --rows 400000 --seed 2 --lexicon <baseline lexicon>`,
  then `pack`.
- Models: `starcoder-codeparrot-lr3e-4-names-<mode>-s2` (5_train_variant ARM=names-<mode>, the
  baseline recipe, seed 2), next to the baseline.
- Analyses: every entry of their 6_model_experiments: mechanistic `pointer`, `pointerprobe`,
  `conflict`, `continuation`, `alias`, `routes`, and suite entries `fig7a`, `mean`, `force`,
  `firsterror`, `idrep`.

## How the results answer the question

- Confirmed if idrep retention at N = 8 and conflict's correct-variable rate on unseen names
  order as random >= exchange > familiar, plain (seed 2; one seed per condition, so the verdict
  needs differences above 0.03).
- Refuted if the four conditions are within 0.03 of each other on both.
- Match: Zakaria's runs are the reference; `all_numbers.csv` (R2 rule, single runs: within 0.03).

## How to run it

On the cluster (A100), after names/models_19m (jobs data-names-*, train:*-names-*):

    python experiment.py --all --on cluster
    python experiment.py --summarize

Smoke test (CPU, tiny fixture model): `python experiment.py --smoke --model
starcoder-codeparrot-lr3e-4-names-random-s2 --experiment conflict`.

## Results

First training of the four models (seed 2), 15-16 Dec 2026; the baseline row gives two seeds of the
standard model from `names/paper_suite` and `names/pointer` (17 Dec).

| Trained on half of the locals renamed to | retention, 8 renames | unseen names | frequent names that do not fit | names exchanged | original names |
|---|---|---|---|---|---|
| (baseline, all the data, seeds 2 / 3) | .565 / .572 | .360 | .373 | .419 | .569 |
| plain: nothing renamed | .568 | .364 | .370 | .416 | .564 |
| familiar: frequent training names | .593 | .388 | **.475** | .464 | .572 |
| exchange: the function's own names | .602 | .389 | .397 | .465 | .558 |
| random: unseen names | **.687** | **.445** | .390 | .445 | .560 |

Retention is identifier reproduction (`idrep`); the other columns are first-token accuracy on the same
13,574 uses of a variable (`conflict`).

**Answer.** Most of the loss comes from names that do not fit, not from names that are new. In the model trained on
unchanged code, frequent but ill-fitting names cost almost as much (.564 to .370) as unseen names (.364).
Training on renamed code helps mainly on the kind of renaming that the model was trained on: random names on
unseen names (+.08), frequent names on frequent names (+.10). Only random names raise retention strongly
(+.12 at eight renames). No condition costs more than .01 of accuracy on the original names.

**Verdict on the hypothesis: partly confirmed.** Random names help most, as expected. Exchange is above plain
by .034, just over the .03 threshold, but it is not above familiar (.602 and .593), which the hypothesis
required. With one seed per condition, differences of about .03 are not established; the .12 of random names is
far above the .007 between the two baseline seeds.

**Second training (18-19 Dec 2026).** The four training sets were built again and the four models trained again on another
cluster, with the same seed. All the analyses were repeated:

| Trained on half of the locals renamed to | retention, 8 renames | unseen names | frequent names that do not fit | names exchanged | original names |
|---|---|---|---|---|---|
| plain: nothing renamed | .569 | .364 | .372 | .424 | .564 |
| familiar: frequent training names | .591 | .381 | **.461** | .453 | .561 |
| exchange: the function's own names | .607 | .390 | .404 | .465 | .554 |
| random: unseen names | **.680** | **.439** | .371 | .427 | .552 |

Retention agrees within .007 and the other columns within .02, and the conclusions are the same. Two details change. The small advantage
of random names on frequent names that do not fit (.390 against .370 for plain) disappears (.371 and .372). Random names now cost
.012 on the original names, so "no condition costs more than .01" holds only for the first training.

The analyses that depend on which heads are selected are less stable: some controls of `pointer` with three heads differ by up to
.3 between the two trainings, so do not read them from a single model.

**Limits.** One seed per condition (the second training repeats it and does not replace other seeds). Frequent names have fewer tokens than unseen names; with token counts
matched, unseen names cost more (retention .540 against .604; `names/copy_head_failure`, analysis `idswap`).

## Notes

- 2026-12-11: native port pending; their code runs unchanged.
