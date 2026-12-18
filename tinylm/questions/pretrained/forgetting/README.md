# Forgetting and the renaming cost: recipes at 0.5B, cost at 3B [rebuilt from stored outputs]

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only; nothing re-scored).

## Question

Continued pretraining lowers HumanEval/MBPP pass@1 against the base model. Which recipe keeps the base model within
the pre-set tolerance at 0.5B, does the renaming benefit survive every recipe, and why does halfvar cost MBPP at 3B
(and does masking first mentions, a lower renaming rate, a tag, or interpolation remove that cost)?

## Hypothesis

(as pre-set in the protocol amendments)

0.5B: interpolation a=.75 passes the tolerance; halfvar - plain > 0 in every recipe. 3B: a=.75 passes (not met);
masking keeps the benefit and removes the MBPP cost ((b) not met); quartervar keeps at least half of the benefit and
has an MBPP interval including 0 (met); quartervar + a=.75 passes in 3/3 runs (not met, 2/3).

## How the experiment works

`../r3_stored.py` runs each original script as `__main__` (its own command line), writes redirected into the run
folder, R3M_OUT pointed at the run folder (so the *_extra scripts read the json just rebuilt). Cells:

| cell | scripts | stored analysis reproduced |
|---|---|---|
| phase2_final | r3f_analyze2.py phase2_final (23 recipes, seed 1337) | results/R3/forgetting/phase2_final.json |
| final3_a75 | r3f_final3.py (0.5B a=.75, 3 seeds, + natvar) | forgetting/final3_interp_a75.json |
| sc2lr2_a50 | r3s_analyze_a50.py (3B a=.5; its 'int' / 'a=.75' labels mean a=.5) | cpt_v2/analysis/sc2lr2_a50.json |
| d6_mask | r3m_analyze3.py, r3m_extra.py sc2_3seed (masking; stubs, new locals) | forgetting/D6/D6_sc2_3seed{,_extra}.json |
| d5 | r3s_d5.py, r3s_d5b.py (anatomy of the 3B MBPP cost) | forgetting/D5/D5.json, D5b.json |
| d7_quarter | r3q_analyze3.py, r3q_extra3.py sc2_3seed (quartervar) | forgetting/D7/D7_sc2_quarter_3seed{,_extra}.json |
| d7_tag | r3q_analyze.py (seed 1337, incl. halfvar-tag) | forgetting/D7/D7_sc2.json |
| d8_quarter_a75 | r3q_analyze_a75.py (quartervar + a=.75) | forgetting/D8/D8_sc2_quarter_a75.json |

Raw inputs (stored, read only): results/R3/forgetting/idrep6{,_all}/*.npz, results/R3/cpt_v2/idrep6/*.npz,
results/R4/idrep6/*.npz, results/R3/eval/*.npz (per occurrence); results/R3/bench/scored/*.jsonl and
results/R3/bench/sets (per task, with completions for the behaviour measures); results/R3/forgetting/loss/*.json
and D5/canon_*.json (per-token losses); D5/corpus_vocab.json.

## Outputs

- `check_against_stored.csv`, `check_by_section.csv`: phase2_final 1760/1760, final3_a75 2246/2246, d5 787/787,
  d6_mask_extra, d7_quarter_extra 113/113 each, d7_tag 1009/1009 bit for bit; sc2lr2_a50, d6_mask, d7_quarter,
  d8_quarter_a75 equal up to 1.1e-16 (summation order). d5b: 272/272 equal; the rebuilt file has 4 more leaves
  (canonical losses of q05_halfvarmask_s1337, whose canon file was written after the stored D5b.json).
- `values_<analysis>.csv`; summary `paper_values.csv`, `check_summary.csv`.
- CSV label bug noted in the inventory (results.csv rows of R3_sc2lr2_a50_exploratory labelled "interp a=.75"):
  this folder does not read results.csv; the a=.5 numbers come from the rebuilt sc2lr2_a50 json.

## How the results answer the question

Rules from runs/work/protocols/R3_forgetting.md (the amendment named for each part), set before the models of that
part were built or scored, not from these results. "Tolerance" = the protocol's PASS rule (Decision rule, kept by
Amendment 2): HumanEval and MBPP full-prompt pass@1 each within .05 of base and idrep orig N0 within .02 of base.

| part of the hypothesis | rule (source) |
|---|---|
| 0.5B: interpolation a=.75 passes the tolerance | Amendment 2: PASS rule above; final recipe = lowest held-out loss among passing recipes (renaming effect never used to choose); if interpolation wins, the 3-seed final = interpolating the 3-seed LR-2e-5 runs. Met if all plain and halfvar a=.75 runs pass. |
| 0.5B: halfvar - plain > 0 in every recipe | No pre-set rule in R3_forgetting.md (Amendment 2: the renaming effect is never used to choose; Amendment 3: Phase 2 post hoc). Descriptive: 95% interval excludes 0 in each recipe (one seed each). For the 3-seed a=.75 final, the wording of R3_cpt_scale.md Amendment 1 "decisive test" (d > 0 in all 3 seeds AND pooled interval excludes 0). |
| 3B: a=.75 passes | Amendment 4: a=.75 applied unchanged (not re-tuned); tolerance per run; "a failure of the tolerance is reported as such". Met iff all 6 runs pass. |
| 3B: a=.5 | Amendment 5: EXPLORATORY, post hoc sensitivity analysis, no decision rule (descriptive). |
| 3B: masking keeps the benefit and removes the MBPP cost | Amendment 6 (3-seed addition): (a) d_mask (R4 rand N8) interval > 0 AND >= 0.5 x d_half; (b) (mask - plain) MBPP full upper 95% bound >= 0. "Works" iff (a) and (b). |
| 3B: anatomy of the MBPP cost (D5, D5b) | No rule; diagnosis that motivated Amendment 6 (descriptive). |
| 3B: quartervar keeps at least half of the benefit, MBPP interval includes 0 | Amendment 7 (3-seed pooled verdict, addition of 29 Nov): same (a) and (b) as Amendment 6 with X = quartervar. |
| 3B: tag | Amendment 7 arm (iii): same (a)/(b), one seed, provisional. |
| 3B: quartervar + a=.75 passes in 3/3 runs | Amendment 8: "meets the tolerance" iff all 3 quartervar a=.75 runs are within .05 of base on HumanEval and MBPP full and within .02 on R4 orig N0. |

Confirmed if every part with a rule is met; refuted if none is; otherwise partly.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --all              # 8 cells (analysis = phase2_final ... d8_quarter_a75; source stored), CPU, about 10 minutes in all
    $PY experiment.py --summarize        # paper_values.csv, check_summary.csv
    $PY experiment.py --experiment d6_mask --source stored    # one cell

## Rebuilt vs re-scored

Not done: re-scoring the stored checkpoints. From the stored logs, per model: 0.5B benchmarks about 1.45 GPU-h,
3B about 1.8 GPU-h (logs/r3b/*.log); identifier R4 views 4.3 min (0.5B) / 8.5 min (3B); paper eval 22 / 38 min
(logs/r3/*.eval.log). Models behind Section 7: 0.5B 23 recipes x 2 arms (46, about 67 GPU-h) + a=.75 x 9 (about
13 GPU-h); 3B a=.75 x 9, a=.5 x 6, mask x 3, tag x 1 (19 models, about 34 GPU-h benchmarks + 3 h views) on top of
the a=1 models in largescale/sc2_3b_benchmarks. Canonical and held-out losses would also have to be recomputed.

## Results

[rebuilt from stored outputs] Printed values and audit outcome (rows of
question pretrained/forgetting; all 37 are PASS R0 = MATCHING EXACTLY); per-seed values and intervals not printed in the
paper from the summary run 2026-12-17_171641_summary `paper_values.csv`.

| part | quantity | printed | rule outcome | audit |
|---|---|---|---|---|
| 0.5B a=.75 | plain and halfvar runs within the tolerance | 6 / 6 | met | MATCHING EXACTLY |
| 0.5B a=.75 | halfvar - plain, random strings (3 seeds) | +.035 [.031, .040]; per seed +.03440 / +.03564 / +.03525 | benefit survives | MATCHING EXACTLY |
| 0.5B a=.75 | halfvar - plain, natural names | +.015 [.013, .018] | | MATCHING EXACTLY |
| 0.5B recipes | number of recipes; KL lambda=1 passes | 23; 1 | | MATCHING EXACTLY |
| 0.5B recipes | halfvar - plain over the 23 recipes, random / natural | +.015 to +.058 / +.004 to +.020 | | MATCHING EXACTLY |
| 0.5B recipes | recipes whose interval excludes 0, random / natural | 23 / 23 | every recipe > 0 (descriptive) | MATCHING EXACTLY |
| 3B a=.75 | runs passing the tolerance (in ../renamed_accuracy_seeds) | 2 of 6 | not met | MATCHING EXACTLY |
| 3B a=.5 | runs within the tolerance | 5 of 6 | descriptive | MATCHING EXACTLY |
| 3B a=.5 | halfvar - plain random / natural / MBPP full | +.019 / +.004 / -.018 [-.029, -.008] | descriptive | MATCHING EXACTLY |
| 3B mask | (a) mask - plain, random (R4 view) | +.031; [.028, .035] | met (halfvar - plain +.031) | MATCHING EXACTLY |
| 3B mask | (b) mask - plain, MBPP full | -.037 [-.051, -.023] | not met: does not work | MATCHING EXACTLY |
| 3B D5 | MBPP completions binding no new local, halfvar / plain; stubs halfvar / plain | 66% / 59%; 21% / 14% | descriptive | MATCHING EXACTLY |
| 3B D5b | halfvar - plain MBPP full, reference binds a new local / none | -.056 / -.013 | descriptive | MATCHING EXACTLY |
| 3B quartervar | (a) quartervar - plain, random (R4 view) | +.025 [.022, .028] | met (>= half of +.031) | MATCHING EXACTLY |
| 3B quartervar | (b) quartervar - plain, MBPP full | -.006 [-.021, +.009] | met: works | MATCHING EXACTLY |
| 3B quartervar | loss vs base MBPP full, quartervar / plain | .063 [.040, .086] / .057 | descriptive | MATCHING EXACTLY |
| 3B tag (seed 1337) | benefit / MBPP cost | +.035 / -.083 [-.108, -.058] | (a) met, (b) not met: does not work (provisional) | MATCHING EXACTLY |
| 3B quartervar + a=.75 | runs passing; the failure: HumanEval vs base, s1337 | 2; -.055 | not met (2 of 3) | MATCHING EXACTLY |
| 3B quartervar + a=.75 | MBPP full vs plain; random benefit | +.004 [-.008, +.017]; +.023 | descriptive | MATCHING EXACTLY |

Three wording rows of this section are NOT CHECKED in numbers_pretrained.csv (no question set): "Masking removes about
a fifth of the cost" and "keeps about 80% of the benefit" (printed in words / rounded wording), and the renamed name
occurrences 14.8M / 22.5M (training-stream counts, not an output of these analyses).

Answer: partly. At 0.5B both parts are met (a=.75 brings all 6 runs within the tolerance; the benefit is positive with
an interval excluding 0 in all 23 recipes and in all 3 seeds of the final). At 3B, quartervar meets the Amendment-7 rule,
but a=.75 does not meet the tolerance (2 of 6), masking does not remove the MBPP cost (Amendment 6 (b)), the tag arm
does not work (one seed), and quartervar + a=.75 passes in 2 of 3 runs, not 3.

Limits: 0.5B recipes and the tag arm are one seed each (Phase 1/2 single-run point estimates; Amendment 3 recipes post
hoc); the 3-seed parts have 3 seeds per arm; Amendments 5-8 are labelled exploratory / post hoc in the protocol;
intervals cover function or task sampling only; nothing re-scored (stored per-occurrence, per-task and per-token
outputs only).
