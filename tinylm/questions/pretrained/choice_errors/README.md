# Error classes of pretrained code models under renaming (choice / copy / other)

Status: done, REBUILT FROM STORED OUTPUTS (17 Dec 2026; CPU only, no model run).

## Question

When a pretrained code model fails to reproduce a variable after all variables of the function are renamed, what does it
predict instead: another name already visible in the function (choice), a broken or unseen name (copy), or something else?
And does renaming during continued pretraining (halfvar, natvar, and three other methods) change which errors it makes?

## Hypothesis

Most induced errors of pretrained models are choices among visible names; halfvar continued pretraining lowers choice
errors under random-string renaming at 0.5B and 3B; placeholder training, CodeFort-style single-name renaming and
translation pairs lower them much less.

## How the experiment works

- Models (scored earlier, not re-run here): Qwen2.5-Coder-0.5B continued pretraining at LR 2e-5, 900M tokens, arms
  plain / halfvar / natvar / c2anon (placeholders) / c3top1 (CodeFort-style) / c4pair (translation pairs) x seeds
  1337-1339, plus the base model; StarCoder2-3B LR 2e-5 plain / halfvar x 3 seeds plus base.
- Test: R4 views at N=8 (random strings `rand`, natural token-matched `nat_tm`), 2,000 corpus functions cut at 320 tokens,
  every later use of each variable, float32. Induced error = whole name right on the original, wrong after renaming.
  Classes from the first-token decoder of code/r1r2_lib.py: choice = CHOICE+REVERT; copy = LATER+OUTSIDE+TGT_ALT;
  other = LEAVE; `fine_*` = each explanation class alone (`fine_later` = first token right, later token wrong).
- Shared set: occurrences scored in orig / rand / nat_tm by every model of the family (0.5B: 20,124 in 1,971 functions,
  19 models; 3B: 28,104 in 1,987 functions, 7 models). Rates per 1,000 shared occurrences; seed mean of 3; 95% bootstrap
  over functions (2,000 resamples, rng 0, as r1r2_lib.boot_stat).
- `run(family, source="stored")` loads the stored files with `r1r2_lib.load` (imported in place from `pretrained_code`) and
  ports the arithmetic of code/r1r3_choice_by_arm.py, r1r7_choice_baselines.py (0.5B) and r1r6_sc2_choice.py (3B).
  Outputs per family: `rates_<family>.csv` (per model and seed mean), `contrasts_<family>.csv` (X - plain, natvar -
  halfvar, baselines - halfvar; pooled, per seed, relative %, verdict; `reduction` = -diff for "N fewer" sentences).
- `summarize()` checks every per-model rate and both interval bounds against the stored tables
  (results/R1/tables/r3C_cpt2.json, r7C_cpt2.json, r6_sc2.json) and writes combined `rates.csv`, `contrasts.csv`.

## Data

- Asset `work` (added to the machine profile on 17 Dec for this question): `r1r3/raw/v_cpt2_*` (0.5B arms; `v_qwen05`
  links to pretrained_results/R1/raw2), `r1r6/raw/v_sc2lr2_*`, `v_sc2_3b`.
- Asset `pretrained_code`: r1r2_lib.py. Asset `pretrained_results`: stored tables used only for the check.

## How the results answer the question

Rules set before scoring (runs/work/protocols), not from these results; one per part of the hypothesis:

1. "Most induced errors are choices" (base models): no pre-set rule for this question's base-model share
   (choice / all induced errors). The nearest pre-set threshold, protocols/R1_ab_error_classes.md "Reading rule (fixed
   now)": a class is DOMINANT if its share is >= 50 % in every seed, was written for the 158M arms on IND1(8) with a finer
   class map. Here it is used only as a reference: the part counts as met if choices are more than half of all induced
   errors (descriptive; base models have no seeds).
2. "halfvar lowers choice errors under random strings at 0.5B and 3B": protocols/R1r3_choice_by_arm.md, "Reading rule
   (fixed now)": with D = rate(halfvar) - rate(plain), seeds paired, "reduces" iff D < 0 in all 3 seed pairs AND the
   pooled 95 % interval has upper bound < 0; "increases" symmetrically; otherwise "no clear difference". At 3B the same
   wording is applied by protocols/R1r6_sc2_choice.md ("Reading (no new decision rule)", descriptive).
3. "placeholders, CodeFort-style and translation pairs lower them much less": protocols/R1r7_choice_baselines.md applies
   the same "reduces" rule per arm X in {c2anon, c3top1, c4pair}, but states "No claim is pre-registered"; "much less"
   than halfvar has no pre-set threshold (descriptive, reported with X - halfvar).
4. Also pre-set in R1r3_choice_by_arm.md (not part of this README's hypothesis, reported because the protocol fixes it):
   the clause "natvar reduces choice errors while halfvar mainly reduces copy/unfamiliar errors" is SUPPORTED only if
   (a) natvar reduces choice under nat_tm and (b) halfvar's copy/unfamiliar reduction under rand is larger than its
   choice reduction and meets the rule.

Confirmed if parts 1-3 are met; refuted if halfvar does not reduce choice errors (part 2) at either scale; otherwise
partly.

## How to run it

    source l5_env.sh; export CUDA_VISIBLE_DEVICES=""
    $PY experiment.py --all              # family qwen05, sc2_3b; source stored (seconds)
    $PY experiment.py --summarize        # check_against_stored.csv, rates.csv, contrasts.csv

## Rebuilt from stored outputs vs re-scored

Everything here is rebuilt from the stored per-occurrence outputs. The check is R0: 2026-12-17_171036_summary
`check_against_stored.csv` gives max |diff| 2.8e-14 over 1,080 values (r3C 300, r7C 570, r6 210), same shared-set
sizes. Re-scoring the models (GPU, code/r1r2_views.py via r1r3/r1r6/r1r7 wrappers) is NOT done; from the stored logs
(work/r1r3/logs, r1r6/logs) one 0.5B model takes about 16 min and one 3B model 26-55 min (several processes per GPU),
about 2.5 h for the 9 round-3 0.5B models, about 4.5 h for the 6 3B models; the round-7 baseline arms and the two base
models have no timing log here.

## Results

All 36 audited printed values of numbers_pretrained.csv pass (34 matching exactly, 2 matching with rounding). (The 36 count the rows of
this folder and of ../context_functions together, as in the earlier numbers_pretrained_r1.csv: in the merged
numbers_pretrained.csv, question pretrained/choice_errors has 33 rows, 31 matching exactly and 2 matching with rounding, and
pretrained/context_functions 3 rows matching exactly.) The two last-digit
rows are double roundings in the text: base 0.5B "91 of 141" (rebuilt 90.94 of 140.48, i.e. 141 only via 140.5) and base
3B "69 of 107" (68.50 of 106.75; 68.4956 rounds to 68).

[rebuilt from stored outputs] Key values (printed; audit outcome
translated: PASS R0 = MATCHING EXACTLY, PASS LAST DIGIT = MATCHING WITH ROUNDING). Per 1,000 shared occurrences;
trained arms: seed mean of 3, [95% function bootstrap].

| part | quantity | printed | rule outcome | audit |
|---|---|---|---|---|
| 1 | base 0.5B choices of all induced errors, random | 91 of 141 | more than half | MATCHING WITH ROUNDING |
| 1 | base 0.5B choice share, random | 65% | more than half | MATCHING EXACTLY |
| 1 | base 0.5B choices of all induced errors, natural tm | 108 of 172 | more than half | MATCHING EXACTLY |
| 1 | base 3B choices of all induced errors, random | 69 of 107 | more than half | MATCHING WITH ROUNDING |
| 2 | 0.5B halfvar - plain choice, random | -24.2 [-27.8, -21.1]; per seed -24.6 / -23.0 / -25.2 | reduces | MATCHING EXACTLY |
| 2 | 0.5B halfvar - plain choice, natural tm | -12.6 [-15.1, -10.2]; per seed -12.8 / -12.8 / -12.3 | reduces | MATCHING EXACTLY |
| 2 | 3B halfvar - plain choice, random | -17.8 [-20.0, -15.6] | reduces (all 3 seed pairs, FINDINGS_round6_sc2.md) | MATCHING EXACTLY |
| 2 | 3B halfvar - plain choice, natural tm | -9.1 [-11.1, -7.2] | reduces (same source) | MATCHING EXACTLY |
| 3 | 0.5B choice reduction vs plain, random: c2anon, c3top1, c4pair | 4.8, 2.5 and 1.5 | against 24.2 for halfvar (descriptive) | MATCHING EXACTLY |
| 4 | 0.5B halfvar - plain copy, random | +6.5 [+4.4, +8.5] | increases: clause (b) fails | MATCHING EXACTLY |
| 4 | 0.5B natvar - plain under natural tm, relative: choice / copy / other | -30% / -42% / -39% | not choice-specific | MATCHING EXACTLY |

Answer: confirmed for the hypothesis of this README. Choices are more than half of the base models' induced errors
(part 1, descriptive); halfvar reduces choice errors under random strings at 0.5B and 3B by the R1r3 rule (part 2);
the three other methods reduce them by 4.8, 2.5 and 1.5 against 24.2 (part 3, descriptive; for c4pair the interval
includes 0, results/R1/FINDINGS_round7_baselines.md). The separate R1r3 clause (item 4) is NOT SUPPORTED, as stated in
results/R1/FINDINGS_round3.md: halfvar increases copy/unfamiliar errors under random strings at 0.5B.

Limits: 3 seeds per arm, base models one run each; intervals cover function sampling only; one reading rule over many
cells, no multiplicity correction; the 0.5B-vs-3B comparison is side by side (different shared sets and tokenizers),
not a formal test; nothing re-scored (stored per-occurrence outputs only).
