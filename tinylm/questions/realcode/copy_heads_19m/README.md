# 19.1M StarCoder: are the copy heads necessary, and do they carry the renaming advantage?

Status: done, original checkpoints scored again. Papers: the ICLR paper,
App. E.3 (Appendix/30-additional-analyses.tex:40 19M DiD, :98 first-error position).
Inventory ids ICLR-25 (19M row), ICLR-29; 19M analogues of ICLR-23,
-24, -26, -27, -28 (printed for 158M only). Compute: legacy only, 3 cells (one per
seed, both arms), about 35 A100 minutes each (E2 + E5 in the archived timings), so about 2
A100-hours on the cluster.

## Question

In the 19.1M models, are the heads that copy a variable's first token needed to write a renamed
name (do they matter more than random heads of the same layers)? Does the halfvar model's
advantage on renamed code shrink when they are removed? Where in a name do renaming errors start?

## Hypothesis

Mean-ablating the top-12 copy heads leaves much lower first-token accuracy on renamed code than
ablating 12 layer-matched random heads. The halfvar - plain gap shrinks more under copy-head
ablation than under the control (negative difference-in-differences). As at 158M, nearly all
renaming errors start at the first token.

## How the experiment works

- Models: stored `{plain,halfvar}-s{1337,1338,1339}/snap100` (see `retention_19m`).
- Items: every repeated local in the 1,998 evaluation functions; heads ranked on half A (978
  functions), measured on half B (980 functions, 13,349 items per seed); views `identity`
  (original names) and `samelen` (renamed to unseen names of the same token length).
- Harness: `starcoder_paper_experiments/ablation_engine.py` (our earlier analysis code), unchanged, via
  `tinylm.legacy.run`, with a registry JSON written into the run folder for this machine's paths:
  - E2: mean ablation of the top-k copy heads (k = 1..15) vs unmatched, layer-matched and
    same-layer-range random heads (10 draws); gate: equals the archived fig7b outputs to 1e-12;
  - E3: halfvar - plain gap without ablation, under copy-head ablation, under layer-matched
    ablation; DiD at k = 3 and 12, t interval over seeds;
  - E4: attention before intervention vs correctness (AUROC), item bootstrap;
  - E5: forced attention onto the correct variable (oracle) and controls; whole identifier;
  - E6: first-token error taxonomy (from the E5 predictions, no extra forward pass).
  Then `ablation_score.py` reduces all seeds (`full-metrics.json`, `full-long.csv`).
- ICLR-29 (no script was saved): computed here from `base_identity` / `base_samelen` [item,
  (first token, whole name)]: among items whose whole name is right in the original and wrong
  after renaming, the share whose first token is wrong.

## How the results answer the question

- Confirmed if copy k = 12 samelen first-token accuracy is below every layer-matched random
  draw in every seed and arm, and the E3 DiD is negative in all three seeds.
- Refuted if the copy-head removal is within the random draws' spread.
- Reproduction R0: `check_against_archive.csv` compares every scalar with the archived
  `runs/extra19M/full-long.csv` (expect 0 difference: same code, checkpoints and items; the
  engine's own E2/E5 gates check the head rankings and rescues).
- Printed numbers (`papers/iclr2027/numbers_realcode19m.csv`): 9.3% / 6.6% (copy k = 12,
  plain / halfvar) vs layer-matched 34.4% / 39.3% (also unmatched 24.3 / 29.0, baselines
  40.5 / 47.8, same-layer 37.7 / 41.6); 19M DiD −.0753 [−.1553, +.0046] (k = 3) and −.0755
  [−.1744, +.0235] (k = 12), negative in three seeds; 97.4% (plain) / 98.3% (halfvar) first-token
  share; 13,349 half-B items per seed.

## How to run it

**What a fresh clone cannot run.** The stored evaluation set, the stored models and the original scoring scripts are not published, so without them the cells are
skipped and the numbers below cannot be recomputed. To run the same measurements on your own models, use
`names/paper_suite`: its code is in this repository and `names/models_19m` builds its evaluation set and its models.

On the cluster (A100, about 48 GB host memory), profile with `starcoder19m_runs`,
`starcoder19m_eval_corpus`, `starcoder_paper_experiments` and `extra19m_results`:

    python experiment.py --all --on cluster
    python experiment.py --summarize    # seed_means.csv, paired.csv, e3_did.csv, first_error_summary.csv

Smoke test (CPU, about 15 s): `python experiment.py --smoke --seed 1337`. The engine itself needs
a GPU allocation; its own `--smoke` takes about 10 CPU minutes, so the smoke cell copies the
archived predictions of that seed and runs only the scorer and the ICLR-29 count (wiring check).

## Results

Three seeds per arm, 13,349 names per seed. All 3,960 values equal the archived ones. First-token accuracy on code whose
variables are all renamed:

| 12 heads removed | plain | halfvar |
|---|---|---|
| none | .405 | .478 |
| the copy heads | .093 | .066 |
| random heads of the same layers | .344 | .393 |

- In every seed and both arms, removing the copy heads (.061 to .100) is far below the random control (.285 to .407).
- The advantage of halfvar shrinks more when the copy heads are removed than in the control: -.075 [-.155, .005] for
  3 heads and -.075 [-.174, .023] for 12. It is negative in all three seeds, but the intervals include zero.
- 97.4% (plain) and 98.3% (halfvar) of the renaming errors start at the first token of the name.

**Answer: confirmed by the rule above, with one caution.** The copy heads are necessary to write a renamed name. That
they carry the advantage of halfvar is only suggested: three seeds are too few to exclude no effect.

## Notes

- 2026-12-11: ICLR-29 was computed ad hoc; per seed .972/.976/.974 (plain) and
  .981/.983/.986 (halfvar). `first_error.csv` is the first saved producer.
- The engine refuses to overwrite predictions without `--resume`; each cell writes into its own
  run folder, so reruns are new folders.
