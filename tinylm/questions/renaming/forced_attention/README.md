# Forced attention: redirecting three copy heads repairs name-ending failures

Status: done (14-15 Dec 2026): reference, legacy and native, 6 models each; answer
confirmed; Tables 5 and 5b reproduced (random column: new draw).
Papers: the ICLR paper, Sec. 4.4 text, App. E.1 Table 5 (tab:force-tracing), Table 5b
(tab:overlap-tracing) and the attention-before-intervention paragraph after it;
inventory ids ICLR-6, ICLR-7 (Aziz's follow-up task T1). Compute: legacy or native,
about 15 GPU-minutes per model, 6 models (2 diversities x 3 seeds) = 1.5 A100-hours each;
reference, seconds on CPU.

## Question

If renamed programs fail because the copy heads do not find the earlier occurrence of an unseen
name, does handing those heads the right attention repair the failure? Does it matter that they
are pointed at the same name rather than at any earlier name?

## Hypothesis

Forcing the top-3 copy heads onto the delimiters after the earlier occurrences of the same name
repairs a sizeable share of the name-ending failures (more at 1% than at 0.5% diversity), far
more than forcing 3 random heads of the same layers. Forcing them onto another name's delimiters
repairs fewer: part of the repair is a generic end-of-name cue, part needs the matching name.

## How the experiment works

- Data and probes: as `renaming/copy_heads` (Aziz's 5,120 paired evaluation programs; probe
  sets of 2,048 name-ending probes built from the failures of each 0.5% model, seeds 2345,
  97346, 4089576; heads ranked on half A, measured on half B, 1,024 probes). Every model is
  evaluated on all three probe sets; counts are pooled over them.
- Models: Aziz's TinyTracers at 0.5% and 1% diversity, 3 seeds, final checkpoint (asset
  `aziz_checkpoints`).
- Intervention (`SetPattern`): at the probe's query only, the selected heads' attention row is
  replaced by equal weights on the target positions and their output is recomputed from the
  model's own values; later layers are recomputed. Self-check: the heads' own rows leave the
  logits unchanged (paper: within 3e-5).
- Conditions (k = 3): matching (top-3 heads -> delimiters after the same name), different
  (top-3 heads -> delimiters after the other names; only probes where another name occurs
  earlier, 98-99%), random (3 heads from the selected heads' layers, same targets, 5 draws).
- Measurements: repairs = failures whose top prediction becomes the delimiter; repair rate =
  repairs / failures; per probe: which conditions repair it (Table 5b) and the selected heads'
  attention before the intervention on the matching name's delimiters and on the other names'
  delimiters (mean over the 3 heads).
- Implementations: `reference` reads Aziz's outputs: Table 5 from
  `tinylm/originals/dry_framework_new/reference_results/force_all.csv`, Table 5b and the attention
  groups from their per-probe T1 CSVs `followup_T1/t1_pct*_seed*_probes.csv` (asset `aziz_t1t2`;
  on the original machine .../paper/XAI/paper). `legacy` re-runs `05_xai/force_heads.py` and Aziz's
  `followup_t1_probe_overlap.py` unchanged. `native` uses
  `tinylm.interp.methods.forced_attention.forced_attention` and `copy_score.copy_scores`.

## How the results answer the question

- Confirmed if, at both diversities, the matching repair rate (mean over seeds) is at least 5
  times the random rate, and the different-name rate is below the matching rate; Table 5b then
  says which part of the repairs needs the matching name.
- Refuted if the matching rate is within 2x the random rate.
- Reproduction:
  - `reference` and `legacy` (R0): every count of Table 5 and Table 5b equal to the printed
    integer, every rate equal at the printed precision (3 decimals; the text's 22%/37%,
    15%/25%, 1%/2%, 87%/88%, 58%/59%, 42%/41% at whole percent). The attention ranges
    (.31-.45 matching, .02-.04 other names; not-repaired .31 and .40) at 2 decimals.
  - `native` (gate G-I1): same top-3 heads (up to the H14/15 alternation), failures within 5%
    of Aziz's, every rate within 0.02 absolute. Its probes are built differently (see
    renaming/copy_heads Notes), so exact counts are not expected.
- Printed numbers: `papers/iclr2027/numbers_tinypy.csv`, rows tagged
  `renaming/forced_attention`.

## How to run it

    python experiment.py --all --implementation reference            # anywhere, CPU
    python experiment.py --all --implementation legacy --on lanes    # original machine
    python experiment.py --all --implementation native --on lanes    # original machine
    python experiment.py --summarize

`--summarize` writes `table5_forced_attention.csv` (one row per model, pooled over the probe
sets), `table5_mean_over_seeds.csv`, `table5b_overlap.csv` (per model and pooled "all"),
`attention_groups.csv` (pooled over seeds) and `attention_per_model.csv` (repaired minus not
repaired, per model: "higher in three models, lower in three").

Smoke test (CPU, < 2 min): `python experiment.py --smoke --pct 0.5 --seed 2345 --implementation native`.

## Results

Runs (14 Dec 2026): 2 diversities x 3 seeds (2345, 97346, 4089576), stored final
checkpoints (no retraining), each model on the three probe sets (pooled), three
implementations. Summary: `results/renaming/forced_attention/2026-12-15_170813_summary/`
(`table5_forced_attention.csv`, `table5_mean_over_seeds.csv`, `table5b_overlap.csv`,
`attention_groups.csv`, `attention_per_model.csv`). Repair rates, mean over the 3 models:

| pct | impl. | matching | different name | random heads (same layers) | matching / random |
|---:|---|---:|---:|---:|---:|
| 0.5 | reference | 0.2189 | 0.1456 | 0.0103 | 21x |
| 0.5 | legacy | 0.2189 | 0.1456 | 0.0109 | 20x |
| 0.5 | native | 0.3731 | 0.2907 | 0.0336 | 11x |
| 1 | reference | 0.3700 | 0.2479 | 0.0226 | 16x |
| 1 | legacy | 0.3700 | 0.2479 | 0.0197 | 19x |
| 1 | native | 0.5067 | 0.3971 | 0.0563 | 9x |

Table 5b (legacy = reference, pooled over seeds): probes repaired by both conditions / by the
different-name condition = 0.871 (0.5%) and 0.876 (1%); both / matching = 0.579 and 0.592.

Answer: **confirmed**, by the rule in "How the results answer the question": at both
diversities the matching rate is at least 5 times the random rate (16-21x in reference and
legacy; 9-11x in native) and the different-name rate is below the matching rate; matching is
higher at 1% than at 0.5%. Table 5b: almost every probe the different-name forcing repairs is
also repaired by the matching forcing (87-88%), while about 41-42% of the matching repairs need
the matching name. Attention before the intervention does not predict repair: repaired minus
not repaired is positive in 3 models and negative in 3 (legacy = reference; native: 4 and 2).

Reproduction:
- `legacy` vs `reference` (R0): heads, failures, matching and different counts and rates,
  Table 5b and the attention groups identical. The random column is a new draw (Notes): per
  model the random rate differs by 0.0001-0.0147; the expected ±0.01 holds in 5 of 6 models
  (1% seed 4089576: 0.0283 vs 0.0430). Seed means 0.0109 / 0.0197 still round to the text's 1% /
  2%.
- `native` (gate G-I1): **fails** on counts and rates. Heads agree up to swaps among L9H12-H15,
  but failures differ from Aziz's by -39% to +8% per model (outside 5% in 4 of 6; e.g. 802 vs
  1,308 at 1% seed 4089576) and the rates by more than 0.02 (matching 0.3731 vs 0.2189 at
  0.5%). Expected from its different probe builder (renaming/copy_heads Notes); the verdict is
  the same.
- Paper (`numbers_tinypy.csv`, audited against `reference`): every Sec. 4.4 rate, every Table 5
  and Table 5b cell (heads, counts, rates), the text after Table 5b and the attention ranges:
  MATCHING EXACTLY. For `legacy`, the same except Table 5's six random counts and rates
  (e.g. 104 vs printed 98 at 0.5% seed 2345): MISMATCH by construction (new draw).

Limits: 3 seeds per level; stored checkpoints; probe sets built from the 0.5% models' failures
only; the self-check "logits within 3e-5" is not recorded (Notes); native "other names"
attention uses a different target set (0.005-0.016 vs legacy 0.019-0.043).

## Notes

- Seeds: the paper's seeds 1, 2, 3 are 2345, 97346, 4089576.
- Aziz's random draws in force_heads.py were seeded with Python's salted `hash()` and cannot be
  replayed; T1 redrew them with a CRC32 seed (0.8-3.4% vs the paper's 0.7-4.3%; earlier notes,
  §3 item 7). Table 5's random column is therefore R0 only through `reference`; `legacy`
  re-running force_heads.py gives a new draw (expect agreement within ±0.01).
- Native "other" attention uses the probe's `other_keys` (the different-name targets: '=' or
  '?' after other names); Aziz's `att_other_all` is the token after every earlier occurrence of
  any other name. The two can differ slightly.
- Pooled smoke summaries can double-count: `results.read(which="smoke")` returns every smoke run,
  so a cell run twice in smoke is pooled twice (not an issue for `latest`).
- The paper's self-check "logits within 3e-5" (the heads' own attention rows leave the output
  unchanged) is not written to any table here (unmapped).
- The T1 -> Table 5b mapping is inferred from Aziz's report (no file says "5b"); the shipped
  `t1_overlap.csv` reproduces every 5b cell.
