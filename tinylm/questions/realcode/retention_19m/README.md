# 19.1M StarCoder on real Python: retention under renaming (plain, halfvar, highdiv)

Status: done, original checkpoints scored again. Papers: TinyLM paper, Sec. small-scale validation
(fig:retention_scores-small-scale), App. absacc (fig:absacc), App. renameall (0.564→0.484,
0.694→0.586, 0.309→0.298); the ICLR paper, App. D.5 second paragraph
(13-appendix.tex:390). Inventory ids TL-S1, TL-S2, TL-S3, ICLR-16b.
Compute: legacy only, 18 cells (3 arms x 3 seeds x 2 task groups), about 10-25 A100
minutes each, so about 6 A100-hours on the cluster.

## Question

Does training a 19.1M code model on Python whose local variables were partly renamed to fresh
names (higher name diversity) make it keep its answers when the variables of the test code are
renamed? What does it cost on unmodified code, and what changes if every variable is renamed
instead of half?

## Hypothesis

Half-variable renaming (halfvar) raises retention at N = 1..8 renamed variables on identifier
reproduction and variable-misuse localization, with a small cost on unmodified code; cloze
barely moves (its blanks are mostly not local variables). Renaming every variable (highdiv)
buys a little more retention at a clearly larger cost on unmodified code.

## How the experiment works

- Models: the stored October runs `runs/starcoder/{plain,halfvar,highdiv}-s{1337,1338,1339}/snap100`
  (asset `starcoder19m_runs`): GPT-BigCode, 24 layers, width 192, 3 heads, FFN 768, context
  1024, tiny_starcoder_py tokenizer, 19.1M parameters; Muon + AdamW, lr 6e-4, 4,000 steps of
  262,144 tokens (1.05B tokens) on codeparrot-clean. plain = documents as written; halfvar =
  in every function half of the renameable locals replaced by fresh names (p = 0.5); highdiv =
  every local replaced. Same documents, same order in all arms (`SR/renaming/lib/prep.py`).
  `realcode/train_19m` retrains them with TinyLM (set `CHECKPOINTS = "retrained"`).
- Evaluation data (asset `starcoder19m_eval_corpus`, the extracted `eval_corpus.tar.zst`):
  `real6_corpus.json`, 2,000 held-out CodeSearchNet Python functions filtered to 1,998, the
  cached renamed views, and the 3,000-item ClozeTest cache (App. evaldetails).
- Measurement: the original evaluator `paper_evaluate.py` → `renaming/experiments/tasks.py` →
  `lib/decmech.py`, called unchanged through `tinylm.legacy.run`, one process per (model, group):
  - group `idrep`: identifier reproduction (teacher-forced whole-name accuracy at every repeated
    local), N = 0, 1, 2, 4, 8 variables renamed to unseen names;
  - group `bench`: variable-misuse localization (<= 1,600 items, <= 150 candidate edits) and
    ClozeTest-all (3,000 items), same N.
  - retention(N) = fraction of the items right at N = 0 that are still right after N renames.
- Settings: as the paper (320-token window, vmloc batch 128, batch 16, bf16 on GPU).

`legacy19m.py` (topic folder) holds the asset paths, the call to the original scripts and the
seed statistics; `retention_19m`, `d5_controls_19m` and `copy_heads_19m` share it.

## How the results answer the question

- Confirmed if: halfvar - plain retention at N = 8 is positive in all three seeds for identifier
  reproduction and misuse localization; the N = 0 accuracy cost is below 0.03; highdiv - halfvar
  N = 0 accuracy is negative for identifier reproduction and misuse localization.
- Refuted if the halfvar retention gain at N = 8 has an interval that includes zero for both
  identifier tasks.
- Reproduction rule R0 (stored checkpoints re-scored): `summary.csv` must equal the
  `starcoder_summary.csv` behind the printed figures (`check_against_paper.csv`, |diff| <= 5e-4
  on every seed mean); the printed numbers to three decimals. With retrained models (R1): seed
  means within 2 SE or 0.02, signs and verdicts unchanged.
- Printed numbers (see `papers/tinylm/numbers_realcode19m.csv` and
  `papers/iclr2027/numbers_realcode19m.csv`): halfvar → highdiv N = 0 accuracy 0.564 → 0.484
  (identifier), 0.694 → 0.586 (misuse), 0.309 → 0.298 (cloze); "standard deviations across seeds
  at most 0.03"; ICLR highdiv - halfvar: N = 0 accuracy −.080 [−.097, −.063], −.108 [−.153, −.064],
  −.011 [−.033, +.011]; retention at N = 8 +.060 [+.053, +.067], +.040 [+.004, +.075],
  +.017 [−.006, +.040]; accuracy at N = 8 +.006, +.005, +.001.

## How to run it

**What a fresh clone cannot run.** The stored evaluation set, the stored models and the original scoring scripts are not published, so without them the cells are
skipped and the numbers below cannot be recomputed. To run the same measurements on your own models, use
`names/paper_suite`: its code is in this repository and `names/models_19m` builds its evaluation set and its models.

On the cluster (A100), with a profile naming `starcoder19m_runs`, `starcoder19m_eval_corpus` and
`starcoder19m_code` (and `starcoder19m_paper_results` for the R0 check):

    python experiment.py --all --on cluster
    python experiment.py --summarize     # summary.csv, paired.csv, check_against_paper.csv, 3 PDFs

Smoke test (CPU, stored checkpoint, 8 functions, 4 misuse items, 10 cloze items; idrep about
30 s, bench about 2 min): `python experiment.py --smoke --arm plain --seed 1337 --group idrep`.

## Results

Three seeds per arm. Every one of the 45 seed means equals the value behind the printed figures.

| task | accuracy, unmodified code: plain / halfvar / highdiv | retention at 8 renames: plain / halfvar / highdiv |
|---|---|---|
| identifier reproduction | .579 / .564 / .484 | .600 / .712 / .771 |
| misuse localization | .718 / .694 / .586 | .420 / .531 / .571 |
| cloze | .320 / .309 / .298 | .822 / .838 / .855 |

Retention gain of halfvar over plain at 8 renames (95% interval over seeds): +.112 [.097, .126] for identifiers,
+.111 [.094, .128] for misuse localization, +.016 [-.027, .058] for cloze.

**Answer: confirmed.** Renaming half of the variables in training raises retention by 11 points on both identifier
tasks, in all three seeds, and costs 1.5 and 2.4 points on unmodified code. Renaming all of them adds 4 to 6 points of
retention but costs a further 8 and 11 points on unmodified code. Cloze shows no clear change.

## Notes

- 2026-12-11: the ICLR contrasts (ICLR-16b) come from `analysis_work/small19M_paired_all_N.csv`,
  for which no producer script was found; `paired.csv` here is the replacement (seed-paired
  differences, t interval with 2 d.f., t = 4.303). Further halfvar - plain contrasts
  (−0.015, −0.024, −0.011 at N = 0; +0.112, +0.111, +0.016 retention at N = 8) are in the
  same CSV; they are not in the paper.
- `paper_evaluate.py` imports the October TinyLM core from its own folder; it runs from its
  folder with PYTHONPATH set to it, so the current library is not involved.
- The 18.9M pilot of App. D.5 first paragraph (ICLR-16a) is a different model; its output is lost
  (see `d5_controls_19m`).
