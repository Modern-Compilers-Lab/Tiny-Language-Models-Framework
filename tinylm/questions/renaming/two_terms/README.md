# The two terms: why renaming breaks the choice of a variable, and why larger and high-diversity models are more robust

Status: done (24 Dec 2026). Analyses of stored results, plus one model run (the recency test). The
numbers are in the fourth and fifth summaries of the renaming project (answers2 and answers3) and in
the paper's mechanism figure. Results are not committed: the scripts write their JSON next to themselves.

## Question

At the first token of a variable, what decides which variable the model writes, and why does
renaming change that decision less in larger models and in models trained on diverse names?

## Hypothesis

The logit of each candidate variable v is z(v) = α(v) + δ(n(v)) + c:

- α, the **name-agnostic term**, follows the variable through the skeleton (the code with every
  variable replaced by its index);
- δ, the **name-dependent term**, follows the string.

Exchanging the names of the right variable a and another candidate b leaves α the same and swaps the
two δ. With p the preference z(a) − z(b) before the exchange and p′ after it:

- the **lead** is A = (p + p′)/2;
- the **names' term** is D = (p − p′)/2.

Renaming keeps the lead and replaces D by the new strings' term, which is noise of spread σ. A pair
therefore survives renaming with probability Φ(A′/σ).

## How the experiment works

| folder | what it does |
|---|---|
| `answers2/answers2_analysis.py` | Computes the terms and their tests from the stored exchange records (`routes_items.npz`, `pointer_items.npz`): transfer of the names' term, the cues in α, A1–A3 and D1, the robustness law. Writes `answers2_numbers.json`. |
| `answers2/answers2_extra.py`, `name_term_checks.py`, `transfer_variants.py`, `inspect_a2.py` | Extra checks of the names' term and its transfer. `inspect_a2.py` prints one run's records. |
| `answers2/make_answers2.py` | Draws the fourth summary's figures and writes its table rows. |
| `recency/recency_move.py`, `recency.sbatch` | The recency test, the one model run. It moves the line of a's last use and the line of b's last use next to each other, in both orders, and measures the change in A and D. This runs on the GPU, for the 13 trained models and the published ones. `recency.sbatch` is submitted from the repository root. `recency_analysis.py` turns the results into numbers. |
| `lead_curve/lead_curve.py`, `lead_curve.sbatch` | Analyses the stored pairs one by one, with no model: where the leads sit in units of σ, the share kept within groups of the same A′/σ against Φ(A′/σ), and a probit fit. `diag_group.py` and `diag_probit.py` are diagnostics. |
| `lead_curve/make_answers3.py` | Draws the fifth summary's figures (ceiling and gap, the curve by lead, the term's content) and writes its table rows. |
| `paper_fig/make_paper_fig.py` | Draws the paper's mechanism figure: forced attention, the predicted against the measured share once renamed, and ceiling and gap. |

### Inputs

- **Stored exchange runs and models.** The scripts read them under `/scratch/$USER/om_runs/` and the
  tracer results under `/scratch/$USER/tt_runs/results`. These are the outputs of the
  `robustness_to_variable_renaming` experiments in `tinylm/originals/other_models`. The helper modules
  `routes_analysis`, `pointer_analysis`, `pointer` and `adapter` are imported from there.
- **Earlier results.** `paper_fig/` also needs `numbers_summary_v3_forcing_suite.json` and
  `numbers_summary_v3_decision_forcing_second_seen_unseen_suite.json`, the third summary's numbers,
  copied next to it. The figure scripts need matplotlib.

### Running

Run the analyses on a login node, in this order:

```
python answers2/answers2_analysis.py
python lead_curve/lead_curve.py
python lead_curve/make_answers3.py
```

The jobs (`*.sbatch`) need `CONDA_ACTIVATE`, the cluster's conda activate script, and a `logs/`
folder in the folder you submit from.

## How the results answer the question

- **Four tests support the two terms in every model.**
  - A1: renamed to random strings, a pair keeps its lead almost as closely as two sets of random
    strings agree with each other.
  - A2: spreading the copy heads' attention removes the lead.
  - A3: moving a line so that a is used last raises the lead by 0.16–0.39 logits and moves D by at
    most 0.10.
  - D1: D follows what the code expects of each string.
- **The law holds on average.** Φ(A′/σ), averaged over the pairs, predicts the share kept once every
  variable is renamed within 1.9 points in 25 models and trainings.
- **Ceiling and gap.** The share kept is the ceiling (the pairs with A > 0) minus the gap (what the
  new strings cost).
  - Larger models raise the ceiling, from 83–88% to 93–97%, and shrink the gap, from 10 points to
    1–6. Their mean lead doubles and the noise falls to a third.
  - High diversity halves the gap and leaves the ceiling.
- **Pending.**
  - Size is compared across models that differ in more than size. The one controlled comparison is
    StarCoder 37.4M against 17.5M, with one seed.
  - Why the noise narrows with size is not established.
