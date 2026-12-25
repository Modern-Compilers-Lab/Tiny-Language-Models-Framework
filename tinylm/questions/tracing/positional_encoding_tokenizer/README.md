# Positional encoding and tokenizer: do they change OOD tracing?

Status: done (25 Dec 2026). Logs done (17 Dec). Retrain, one seed per variant: all six alpha
cells (17-19 Dec) and all six beta cells (APE/CL, RoPE/CL 20 Dec; ALiBi/CL 22 Dec; RPB/CL 23 Dec;
ALiBi/BBPE 24 Dec; ALiBi/SP 25 Dec) done.
No stored source (no checkpoints).
Papers: TinyLM paper, Sec. "Ablation", tab:combined-ablation (alpha) and App.
ap:ablation_extended tab:combined-ablation-extended (beta); the ICLR paper, App.
C.3 / Table 3 (the alpha ID and UV columns). Inventory ids TL-O6, TL-O7, ICLR-10.
Compute: retrain, 12 models (6 variants x alpha/beta) of 20M programs, 1h30 (alpha) to 4h30
(beta) on 4 A100 each, about 140 A100-hours with scoring, on the cluster; logs, seconds on the original machine.

## Question

Is the OOD failure pattern of the base model (good on denser control flow and longer snippets,
failing on deeper nesting, mixed operators and unseen names) a property of ALiBi or of the
character-level tokenizer, or does it hold for every positional encoding and tokenizer?

## Hypothesis

No variant fixes DN, MO or UV (all near 0-5%); the variants differ mostly on LS and DCF.

## How the experiment works

- Data: as `tracing/ood_variants` (Ibrahim's RQ1 alpha/beta generators, 20M training programs,
  ID test and the five OOD sets).
- Variants (`VARIANTS`): ALiBi, APE (learned absolute), RoPE, RPB (learned relative bias) with the
  character tokenizer (CL: 52 / 57 tokens), and ALiBi with byte-level BPE (`bpe_tokenizer.json`,
  512 entries) or SentencePiece unigram (`sp_unigram_newest.model`), both from
  `research_question_1/data_generation/{alpha,beta}_0.X/`. Every variant uses 12L/16H/384d (the
  code; see Notes). Seed 1, except beta RoPE (base_seed 2 in exp4_beta_RoPE).
- Measurement: hard match of the greedy trace on the first 1,024 programs of each set. CL:
  `definition="rq2"` on token strings. BBPE/SP: the same rule on decoded text (`score_text` in
  `../tinylm_tracers.py`), since subword token strings cannot be compared the CL way.
- Sources: `logs` reads `3Evaluations/experiment_reboot/exp4_{alpha,beta}/{APE_CL,ROPE_CL,RPB_CL,
  ALIBI_BPE,ALIBI_SP}/results` and, for ALiBi CL (the base model), `exp1_{alpha,beta}/results`
  (asset `ibrahim_logs`); test names map to the paper keys by `tinylm_tracers.LOG_TESTS`. The same
  cells also save `the_great_ablation/{alpha,beta}/{folder}/eval_checkpoints{N}_*` as source
  `logs_ablation{N}` (five runs on the older alpha_0_OOD test files) and beta ROPE_CL `results1`
  as `logs_results1`, and convert `model_accuracies.xlsx` to CSV. There are no checkpoints, so
  no stored re-scoring. `retrain` trains each variant with `tinylm.train` (10 snapshots, last used).

## How the results answer the question

- Confirmed if every variant has DN and MO below 2% and UV below 10% (alpha and beta).
- Refuted if some variant reaches UV or DN above 20%.
- Reproduction: `logs` (R0) must give the printed tables at 2 decimals, alpha (ID LS DN MO DCF
  UV): ALiBi 99.71 63.48 0 0 93.16 4.59; APE 99.32 51.95 0 0.68 98.93 2.05; RoPE 99.61 48.34 0
  0.20 95.31 3.32; RPB 99.71 48.54 0 0.10 97.85 2.44; CL 99.71 63.48 0 0.78 93.16 4.59; BBPE 99.71
  43.46 0 0.20 83.59 1.27; SP 99.80 57.91 0 0 87.70 5.57; beta: ALiBi/CL 99.22 69.53 0 0 81.35
  1.27; APE 96.88 73.34 0 0.39 97.36 4.98; RoPE 99.41 52.73 0 0 91.41 3.42; RPB 97.46 63.87 0 0
  93.75 5.08; BBPE 98.93 55.66 0 0 72.36 2.05; SP 99.12 45.80 0 0 72.85 2.15. `retrain` (R2, one
  run each): ±0.03 absolute per cell; the verdict (which sets fail) must agree.
- Printed numbers: `papers/tinylm/numbers_tinypy.csv` and `papers/iclr2027/numbers_tinypy.csv`,
  rows tagged `tracing/positional_encoding_tokenizer`.

## How to run it

    python experiment.py --all --source logs                     # original machine, CPU
    python experiment.py --all --source retrain --on cluster     # 4 GPUs per cell
    python experiment.py --summarize        # table_combined_ablation.csv (hard, %)

Smoke test (CPU, < 40 s): `python experiment.py --smoke --variant alibi_bbpe --language alpha --source retrain`.

## Results

Source `logs` only (their `experiment_reboot/exp4_{alpha,beta}` evals, exp1 for ALiBi/CL): one
model per row (seed 1; beta RoPE base_seed 2), 1,024 programs per set, hard match in %. File:
`results/tracing/positional_encoding_tokenizer/2026-12-17_161430_summary/table_combined_ablation.csv`.

| language | variant | ID | LS | DN | MO | DCF | UV |
|---|---|---|---|---|---|---|---|
| alpha | ALiBi/CL | 99.90 | 54.79 | 0.00 | 0.78 | 92.58 | 3.52 |
| alpha | APE/CL | 98.93 | 57.91 | 0.00 | **15.43** | 98.54 | 1.95 |
| alpha | RoPE/CL | 99.90 | 52.15 | 0.00 | 0.00 | 93.65 | **12.40** |
| alpha | RPB/CL | 99.71 | 48.54 | 0.00 | 0.10 | 97.85 | 2.44 |
| alpha | ALiBi/BBPE | 99.71 | 43.46 | 0.00 | 0.20 | 83.59 | 1.27 |
| alpha | ALiBi/SP | 99.80 | 57.91 | 0.00 | 0.00 | 87.70 | 5.57 |
| beta | ALiBi/CL | 99.22 | no value | no value | no value | 81.35 | 1.27 |
| beta | APE/CL | 96.88 | 73.34 | 0.00 | 0.39 | 97.36 | 4.98 |
| beta | RoPE/CL | 99.41 | 52.73 | 0.00 | 0.00 | 91.41 | 3.42 |
| beta | RPB/CL | 97.46 | 63.87 | 0.00 | 0.00 | 93.75 | 5.08 |
| beta | ALiBi/BBPE | 98.93 | 55.66 | 0.00 | 0.00 | 72.36 | 2.05 |
| beta | ALiBi/SP | 99.12 | 45.80 | 0.00 | 0.00 | 72.85 | 2.15 |

The beta ALiBi/CL LS/DN/MO evals stopped before printing an accuracy; the same model re-scored in
`tracing/ood_variants` (stored) gives LS 69.53, DN 0.00, MO 0.00.

**Answer: partly.** This README's rule: "Confirmed if every variant has DN and MO below 2% and UV
below 10% (alpha and beta). Refuted if some variant reaches UV or DN above 20%."
- Beta: every logged variant meets the confirm condition (DN 0.00, MO at most 0.39, UV at most 5.08).
- Alpha: DN is 0.00 for every variant, but alpha APE has MO 15.43 and alpha RoPE has UV 12.40 in
  their source logs, so the confirm condition fails; no variant has UV or DN above 20%, so it is
  not refuted. The printed table (APE MO 0.68, RoPE UV 3.32) would confirm it, but no source log
  holds those two rows (below).
- No variant fixes the failures: DN, MO and UV stay far below DCF and LS everywhere. The variants
  differ most on LS (43.46-57.91 alpha, 45.80-73.34 beta) and DCF (83.59-98.54 alpha,
  72.36-97.36 beta), as hypothesized.
- Retrain (all 12 cells, one seed each; "Retrain" below) gives the same answer, partly, for a
  different reason. Alpha: all six variants meet the confirm condition (DN 0.00, MO at most 1.07,
  UV at most 4.10). Beta: DN is 0.00 and UV at most 8.98 for all six, but MO is 2.25 for APE/CL
  and 20.21 for RPB/CL, above the 2% bound; the other four have MO at most 0.49. No cell reaches
  UV or DN above 20%, so it is not refuted. The variants again differ most on LS (48.73-57.42
  alpha, 43.16-68.65 beta) and DCF (81.64-98.63 alpha, 59.08-96.78 beta). With one seed, the beta
  RPB/CL MO value is not resolved.

Paper comparison (audit: `papers/tinylm/numbers_tinypy.csv`, 84 rows tagged
`tracing/positional_encoding_tokenizer`; `papers/iclr2027/numbers_tinypy.csv`, 14 rows, Table 3):
- MATCHING EXACTLY: 59 of 84 TinyLM rows (every beta row except ALiBi/CL LS/DN/MO; alpha RPB,
  BBPE, SP; the DN zeros); ICLR Table 3 RPB, BBPE, SP ID and UV (6 of 14).
- MATCHING WITH ROUNDING: 1 (alpha ALiBi MO printed 0 vs 0.78; the CL row of the same model
  prints 0.78, so the table is inconsistent with itself).
- MISMATCH: 24 TinyLM rows. 18 are alpha ALiBi, CL, APE, RoPE (no source log has the printed
  values; e.g. APE printed MO 0.68 vs 15.43, RoPE printed UV 3.32 vs 12.40, ALiBi/CL LS 63.48 vs
  54.79; APE printed DCF 98.93 equals the log's ID, which suggests a column slip when the table
  was assembled). 6 are beta ALiBi/CL LS/DN/MO, where the logs have no value (stored values above
  equal the printed ones). ICLR Table 3: 8 MISMATCH (ALiBi, CL, APE, RoPE ID and UV).
- retrain: see "Retrain" below (12 of 12 cells scored).

Retrain (source `retrain`: TinyLM regenerates the 20M programs with their generator scripts and
trains each variant once, seed 1 (beta RoPE seed 2, as its log); same 1,024 test programs per set;
hard match in %):

| language | variant | ID | LS | DN | MO | DCF | UV | run folder |
|---|---|---|---|---|---|---|---|---|
| alpha | ALiBi/CL | 99.71 | 56.35 | 0.00 | 0.00 | 93.07 | 1.56 | `2026-12-17_182522_variant-alibi_cl_language-alpha_source-retrain` |
| alpha | APE/CL | 99.32 | 51.66 | 0.00 | 0.68 | 98.63 | 2.73 | `2026-12-18_011255_variant-ape_cl_language-alpha_source-retrain` |
| alpha | RoPE/CL | 99.51 | 48.73 | 0.00 | 0.00 | 97.85 | 3.42 | `2026-12-18_130153_variant-rope_cl_language-alpha_source-retrain` |
| alpha | ALiBi/BBPE | 99.61 | 53.71 | 0.00 | 0.00 | 81.64 | 2.25 | `2026-12-18_122559_variant-alibi_bbpe_language-alpha_source-retrain` |
| alpha | ALiBi/SP | 99.51 | 50.78 | 0.00 | 0.00 | 86.91 | 4.10 | `2026-12-18_130646_variant-alibi_sp_language-alpha_source-retrain` |
| alpha | RPB/CL | 99.41 | 57.42 | 0.00 | 1.07 | 96.48 | 1.95 | `2026-12-19_130732_variant-rpb_cl_language-alpha_source-retrain` |
| beta | APE/CL | 98.83 | 64.36 | 0.00 | 2.25 | 96.78 | 8.98 | `2026-12-19_005424_variant-ape_cl_language-beta_source-retrain` |
| beta | RoPE/CL | 99.02 | 58.50 | 0.00 | 0.00 | 93.55 | 2.73 | `2026-12-19_024300_variant-rope_cl_language-beta_source-retrain` |
| beta | ALiBi/CL | 99.22 | 68.65 | 0.00 | 0.00 | 77.05 | 2.73 | `2026-12-18_203431_variant-alibi_cl_language-beta_source-retrain` |
| beta | RPB/CL | 98.93 | 54.30 | 0.00 | 20.21 | 94.63 | 1.56 | `2026-12-23_001110_variant-rpb_cl_language-beta_source-retrain` |
| beta | ALiBi/BBPE | 99.41 | 60.55 | 0.00 | 0.10 | 82.81 | 1.86 | `2026-12-23_001110_variant-alibi_bbpe_language-beta_source-retrain` |
| beta | ALiBi/SP | 99.41 | 43.16 | 0.00 | 0.49 | 59.08 | 5.27 | `2026-12-23_001110_variant-alibi_sp_language-beta_source-retrain` |

- Against the printed alpha rows: ID within 0.10 for all four. APE reproduces the printed row
  (ID 99.32 and MO 0.68 exactly, LS -0.29, DCF -0.30, UV +0.68), which no source log does (the log
  has MO 15.43). RoPE is within 0.4 of the printed ID, LS, MO and UV (UV 3.42 vs printed 3.32;
  the log has 12.40), DCF +2.54. ALiBi/CL and ALiBi/BBPE are within 2 points on ID, DN, MO, DCF
  and UV; their LS is the test that does not reproduce: ALiBi/CL 56.35 vs printed 63.48 (log
  54.79; `tracing/ood_variants` retrain of the same configuration 58.59), ALiBi/BBPE 53.71 vs
  printed 43.46 (= log). ALiBi/SP is within 1.5 points of the printed row (= log) on ID, DN, MO,
  DCF and UV, and LS 50.78 vs 57.91. With one seed per variant, LS differences of this size are
  not resolved.
- RPB/CL against its printed row (= log, matching exactly): ID -0.30, DN equal, MO +0.97, DCF
  -1.37, UV -0.49; LS 57.42 vs 48.54 (+8.88). One seed, so not resolved.
- On the six retrained alpha variants the confirm condition holds: DN 0.00, MO at most 1.07, UV at
  most 4.10.
- RoPE must be decoded as the original evaluation does: with a 512-token window, re-read every
  step (see Notes). The first scoring of the same RoPE model with a KV cache past position 511
  (`2026-12-18_013155_...` and `2026-12-18_122808_...`) gave ID 83.01, LS 15.04, DCF 60.55: do not use
  those two folders. RPB likewise: its first scoring with the KV cache
  (`2026-12-18_053613_...`) gave ID 91.02, LS 17.48, DCF 68.85; the window re-scoring of the same
  model is the row above. Do not use the first folder.
- Beta APE/CL against its printed row (= log): ID +1.95, DN equal, MO +1.86, DCF -0.58, UV
  +4.00; LS 64.36 vs 73.34 (-8.98). One seed, so not resolved. Its MO, 2.25, is above the 2% bound
  of the confirm condition; DN 0.00 and UV 8.98 stay inside it, and no refute bound (UV or DN above
  20%) is reached. This cell was scored with the 512-token window (no KV cache), as in Notes.
- Beta RoPE/CL against its printed row (= log): ID -0.39, DN and MO equal (0.00), DCF +2.14, UV
  -0.69; LS 58.50 vs 52.73 (+5.77). One seed, so not resolved. DN, MO and UV are inside the
  confirm bounds. Scored with the 512-token window (no KV cache), as in Notes.
- Beta ALiBi/CL against its printed row (ID, DCF, UV = log; LS, DN, MO = the stored re-scoring in
  `tracing/ood_variants`): ID, DN and MO equal (99.22, 0.00, 0.00), LS -0.88, UV +1.46; DCF 77.05
  vs 81.35 (-4.30) does not reproduce within ±0.03. Another retrain of the same configuration, in
  `tracing/ood_variants` (`2026-12-21_064927`), gives LS 60.94 and DCF 80.66 on the same test files:
  two runs differ by 7.71 on LS and 3.61 on DCF. DN, MO and UV are inside the confirm bounds. Some
  sets did not fit on the GPU at batch 64 and were scored at batch 32 or 16 (greedy decoding:
  same programs, same rule).
- Beta RPB/CL against its printed row (= log): ID +1.47, DN equal (0.00), DCF +0.88, UV -3.52;
  LS 54.30 vs 63.87 (-9.57); MO 20.21 vs 0.00. MO is far above the 2% bound of the confirm
  condition (207 of 1,024 programs); DN 0.00 and UV 1.56 stay inside it, and no refute bound (UV
  or DN above 20%) is reached. One seed, so the MO value is not resolved; an older run of the same
  variant (`logs_ablation2`, Limits) also reached MO 72.95. Scored with the 512-token window (no
  KV cache), as in Notes; training was stopped by a machine reboot at step 89,118 of 99,023 and
  resumed from its saved state (same schedule and data order).
- Beta ALiBi/BBPE against its printed row (= log): ID +0.48, DN equal (0.00), MO +0.10, UV
  -0.19; LS 60.55 vs 55.66 (+4.89); DCF 82.81 vs 72.36 (+10.45). One seed, so not resolved. DN,
  MO and UV are inside the confirm bounds. Scored on decoded text (`score_text`), generating each
  batch up to its longest reference (before the blank-line stop of `score_text`, which does not
  change scores); batches that did not fit on the GPU were split (greedy decoding: same programs,
  same rule).
- Beta ALiBi/SP against its printed row (= log): ID +0.29, DN equal (0.00), MO +0.49, UV +3.12;
  LS 43.16 vs 45.80 (-2.64); DCF 59.08 vs 72.85 (-13.77). One seed, so not resolved. DN, MO and UV
  are inside the confirm bounds. Scored as beta ALiBi/BBPE (decoded text, batches split when they
  did not fit on the GPU).

Limits:
- One run per variant, no seeds or intervals; the only model-level check is the log reading.
- Retrains: one seed per variant, so differences of a few points (LS above all) cannot be told
  from seed variation. The folder `2026-12-15_081008_..._alibi_cl_..._retrain` has no output; it is
  an abandoned start, not a result.
- No stored source: their PE checkpoints are not available, so only their logs are read.
- The older `the_great_ablation` runs (sources `logs_ablation1..5`, older alpha_0_OOD test files)
  match no printed row and score UV 0.00 everywhere; they reach MO up to 72.95 (beta RPB, run 2)
  and DN up to 6.15 (alpha RPB, run 3). They are not used for the answer.
- BBPE/SP log folders on the original machine are named `ropeBPE` / `ropeUNIGRAM` (Notes): which positional
  encoding those two rows used is still to confirm.

## Notes

- Paper inconsistency: the ALiBi row and the CL row of tab:combined-ablation are the same model,
  yet MO is 0.00 in one and 0.78 in the other. The logs decide which is right.
- Which logs are the printed tables (17 Dec, every log value compared with the printed rows):
  experiment_reboot exp4 gives every beta row except ALiBi exactly (APE, RoPE, RPB, BBPE, SP), and
  alpha RPB, BBPE, SP exactly; exp1_beta gives beta ALiBi ID/DCF/UV (its LS, MO and DN evals
  stopped before printing an accuracy). No log anywhere in 3Evaluations holds alpha APE LS 51.95,
  alpha ALiBi LS 63.48 (no hard-accuracy line of any model-eval.log), nor the alpha RoPE row
  (its LS 48.34 appears only in an exp2_alpha 300M checkpoint log); exp1_alpha reads ID 99.90, LS 54.79, MO 0.78, DCF
  92.58, UV 3.52 (the CL row's MO 0.78 equals it). None of the 5 the_great_ablation runs matches
  any printed row (their UV, ood_oov, is 0 everywhere).
- The log folders found on the original machine are named `ropeBPE` and `ropeUNIGRAM`, while the paper and
  the training scripts (`exp4_alpha_Alibi_BPE`, `exp4_alpha_Alibi_SP`) say ALiBi. Confirm which
  positional encoding the BBPE/SP rows used before reading them (`LOG_FOLDERS`).
- The paper says APE/RoPE/RPB were size-matched by changing only the embedding width; every
  training and eval script uses n_embd = 384, 12 layers, 16 heads. TinyLM follows the code.
- Ibrahim's BBPE tokenizer script trains on `data/test.txt` (its `__main__`); the shipped
  `bpe_tokenizer.json` is used as is.
- Generation past 512 tokens: for APE, RoPE and RPB, scoring (`evaluate.greedy_generate`) and
  `TinyTracer.generate_greedy` do what the original `optimus_eval.py` of APE_CL, ROPE_CL and RPB_CL
  does: no KV cache, re-read the last 512 tokens with positions 0..511 each step
  (tests/test_models.py::test_ape_generation_left_padding_and_sliding_window). APE positions also
  skip left padding, as the original's right-padded windows. ALiBi keeps the KV cache. SP needs the
  `sentencepiece` package (installed in the original machine's py310_env, not in mybase).
