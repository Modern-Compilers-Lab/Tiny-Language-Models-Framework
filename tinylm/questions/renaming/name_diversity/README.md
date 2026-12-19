# Name diversity of the training sets and of real code

Status: done (15-17 Dec 2026): 6 regenerated TinyPy sets and CodeSearchNet Python;
answer partly; CodeSearchNet L = 4 sentence is a MISMATCH (reported).
Papers: TinyLM paper, Sec. "Variable-name diversity" (definition
of D_L; the sweep levels 0.1-80%; "CodeSearchNet diversity is below 0.1% for L >= 4"); the ICLR
paper, Sec. 4.1 (same CodeSearchNet sentence). Inventory ids TL-D1, TL-D2 (= TL-S8),
ICLR-0, and the 80%/70% label question of TL-D3. Compute: regenerating one 24M
training set is about 2 hours on 64 CPU cores (cluster c2), 6 sets; CodeSearchNet Python (412k
functions) about 10 CPU-minutes.

## Question

What share of the name space do the TinyLM training sets actually use (is the top level 80% or
70%), and how diverse are variable names in real code: is it below 0.1% for names of 4 or more
letters?

## Hypothesis

The sweep's measured diversity equals the requested q for q <= 40% and is about 70% for the run
labelled 80%. Real Python code uses far fewer than 0.1% of the possible 5- and 6-letter names;
for 4-letter names the claim may not hold.

## How the experiment works

- D_L = (distinct names of length L) / 26^L, lowercase letters only (`tinypy.measured_diversity`).
- TinyPy: each training set of the TinyLM sweep is regenerated with Ibrahim's RQ2 generator
  (`tinylm.data.tinypy.legacy.generate_rq`, 24M programs, seed 454647, rarity = q) and
  measured; `rq_saturation_report` gives the numbers their script prints at the end of a run
  ("unique apparent strings of length 5", saturation). Their own `stats.txt` (asset
  `ibrahim_datasets`, `data_{q}_p/stats.txt`) is copied next to the results when reachable.
- CodeSearchNet: the Python train split of the original release (asset `codesearchnet`, layout
  `python/final/jsonl/train/*.jsonl.gz`, field `code`); names = every `ast.Name` and function
  parameter of each function that parses; the same D_L.

## How the results answer the question

- The "80%" level: if D_5 of the q = 0.8 set is within 0.70 ± 0.02 the paper's label is wrong and
  should read 70% (as the students' plot and the generator comment say); if it is about 0.80, the
  comment is wrong.
- CodeSearchNet: the sentence holds for a length L if D_L < 0.001. Our archived measurement
  (`tiny_scale/repro/corpus_div.py`, `work/corpus_div.json`) gave 0.454% at L = 4, so we expect
  the claim to hold only for L >= 5; then the text should say "L >= 5" or quote the numbers.
- Reproduction: TL-D1 is a definition (no number). The requested levels (0.1, 1, 10, 20, 40, 80)
  are R0 against the generator settings; the measured D_5 against the 70% comment is R2 (±0.03).
  The CodeSearchNet claim is a threshold check (R2 on the archived 0.454% at L = 4: ±0.03
  points, the sample differs).

## How to run it

    python experiment.py --dataset codesearchnet_python             # any CPU machine with the data
    python experiment.py --all --on c2                              # cluster CPU reservation
    python experiment.py --summarize                                # name_diversity.csv (D_1..D_6)

Smoke test (CPU, seconds): `python experiment.py --smoke --all` (24 native programs per level,
two inline Python functions).

## Results

Runs (15-16 Dec 2026): one regeneration per level (24,000,064 programs each,
Ibrahim's generator, seed 454647; deterministic, no seeds to vary) and one pass over the
CodeSearchNet Python train split (412,178 functions). Summary:
`results/renaming/name_diversity/2026-12-17_155945_summary/name_diversity.csv`; distinct counts
in each run's `diversity.csv`. D_L in percent:

| set | D_2 | D_3 | D_4 | D_5 | D_6 |
|---|---:|---:|---:|---:|---:|
| q0.1 | 0.1479 | 0.0967 | 0.0998 | 0.1000 | 0 |
| q1 | 0.8876 | 0.9957 | 0.9998 | 1.0000 | 0 |
| q10 | 9.9112 | 9.9966 | 9.9999 | 10.0000 | 0 |
| q20 | 19.6746 | 19.9989 | 19.9997 | 19.9999 | 0 |
| q40 | 39.6450 | 39.9920 | 39.9997 | 39.9381 | 0 |
| q80 | 79.4379 | 79.9784 | 79.9992 | 75.6081 | 0 |
| CodeSearchNet Python | 97.9290 | 29.2330 | 1.6767 | 0.0690 | 0.0032 |

(D_1 = 100 everywhere; the TinyPy sets contain no 6-letter names. q80 at L = 5: 8,983,288
distinct of 11,881,376. CodeSearchNet: 7,662 distinct 4-letter names of 456,976, 8,197 5-letter
names.)

Answer: **partly**, by the hypothesis and the rules in "How the results answer the question":
- Measured = requested for q <= 40%: confirmed (D_3-D_5 within 0.07 points of q; D_2 is coarse:
  at q = 0.1% one 2-letter name is 0.148%).
- The "80%" level: neither branch of the rule holds. D_5 = 75.6%, outside 0.70 ± 0.02 and below
  0.80; at L = 3 and 4 it is 80.0%. So the paper's "80%" is right for the requested setting and
  for L <= 4, and the "gave 70%" comment is not reproduced at any length. The hypothesis "about
  70%" is refuted. (The audit row for this label says PASS R0 only because 0.756 rounds to the
  printed 0.8; it is not a match at the R2 tolerance of its rule.)
- CodeSearchNet: D_5 = 0.069% and D_6 = 0.0032% are below 0.1%; D_4 = 1.68% is not. The
  sentence "below 0.1% for L >= 4" holds for L >= 5 only, as expected.

Paper (`numbers_tinypy.csv`, both papers): L = 4, printed "< 0.001" vs 0.0168: **MISMATCH**
(reported to the author; the text should say L >= 5 or quote the numbers). L = 5: MATCHING
EXACTLY (0.00069 < 0.001). Top level "80%": see above (audit PASS R0 by rounding only).

Limits: one regeneration per level (the generator is deterministic for seed 454647); D_L counts
lowercase-letter names only; CodeSearchNet names = `ast.Name` plus parameters of functions that
parse. Our archived 0.454% at L = 4 (`work/corpus_div.json`) is not reproduced (1.68% now, a
difference of 1.22 points, outside the ±0.03-point R2 check); the conclusion for L = 4 is the
same either way (both above 0.1%). The cause (different name extraction or sample) was not
investigated.

## Notes

- 17 December 2026: the ICLR paper now says "5 characters or more" (paper repo 534ad1c), which these numbers confirm.
- Requested vs measured: Ibrahim's comment (`tiny_scale/data/tinypy_code_tracing_generator_parallel.py:24-34`)
  says the 80% run "gave 70%" when checked by hand; which length they counted is not stated (their
  analysis block counts 5-letter names).
- Smoke runs use TinyLM's native generator with q >= 1%: at q = 0.1% the native coverage has
  fewer than one 2-letter name (Ibrahim's generator rounds up to one).
- No script in the students' code produces the CodeSearchNet sentence; it came from the CGO text.
