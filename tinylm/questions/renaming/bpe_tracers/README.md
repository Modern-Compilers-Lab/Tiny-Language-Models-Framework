# BPE tracers: is the name ending still where renamed traces break?

Status: done (16 Dec 2026): all 8 cells, stored values and stored checkpoints scored again; both give the printed 56-66% and 4-10%. Papers: the ICLR
paper, App. E.4, BPE-4096 tracing models; inventory id ICLR-11.
Compute: teacher-forced scoring of 2 x 2,048 traces per checkpoint, about 5 A100-minutes, 4
checkpoints (plus extracting each from a 2.4 GB archive); reference, seconds.

## Question

The question is whether the name-ending failure is an artefact of the character-level
tokenizer. With a subword tokenizer a name is one or a few pieces; does the first error on
renamed programs still fall where the name should end, or at its first piece?

## Hypothesis

Most first errors (more than half) still fall at the name ending (the model continues the name
instead of closing it); few fall at the first piece of a name.

## How the experiment works

- Data: our tiny_scale datasets `data_p0.1sb` and `data_p1sb` (0.1% and 1% diversity, shuffled,
  BPE vocabulary 4,096 trained on the training set, `bpe.json`); `test.txt` (ID) and `test_rv.txt`
  (renamed with unseen names), 2,048 traces each (asset `tinypy_work`).
- Models: TinyTracer-BPE (12L/16H/384d, ALiBi, untied head, vocabulary 4,096) trained with
  `tiny_scale/repro/train.py --max_iters 15258`: 0.1% seeds 1, 2, 3 and 1% seed 1. Checkpoints
  as printed: seed 1 `checkpoint_1.00`, seeds 2 and 3 `checkpoint_1.33`, 1% `checkpoint_1.29`
  (archives `ckpt_p0.1sb{,_s2,_s3}.tar.zst`, `ckpt_p1sb.tar.zst`).
- Measurement (`decmech.py d0`): teacher-forced hard match of each trace; for each failed trace,
  the first wrong BPE token is classed by what the reference has there: code-name end / first
  piece / inner piece, state-name end / first / inner, value, structure. Reported: share of
  failures per class, with Wilson intervals.
- Implementations: `reference` reads `work/dec_mech.json["d0"]` (written in November by the same
  script); `legacy` re-runs `tiny_scale/repro/decmech.py d0` (with its `interp.py`) on the
  extracted checkpoint. There is no native path yet: TinyLM's `first_divergence` classes
  character-level tokens only (library candidate: BPE-aware token classes).

## How the results answer the question

- Confirmed if the code-name-end share on the renamed set is above 0.5 for every checkpoint and
  the first-piece share below 0.15.
- Refuted if the first-piece share is comparable to the name-end share.
- Reproduction: `reference` and `legacy` (R0): code_name_end .607 / .564 / .587 / .656 and
  code_name_first .059 / .042 / .037 / .096, i.e. the printed ranges 56-66% and 4-10%.
- Printed numbers: `papers/iclr2027/numbers_tinypy.csv`, rows tagged `renaming/bpe_tracers`.

## How to run it

    python experiment.py --all --implementation reference          # anywhere with tinypy_work
    python experiment.py --all --implementation legacy --on cluster # 1 GPU per checkpoint
    python experiment.py --summarize        # bpe_first_error.csv, bpe_ranges.csv

Smoke test (CPU, < 30 s): `python experiment.py --smoke --checkpoint ckpt_p1sb@checkpoint_1.29 --implementation legacy`
(random model of the same shape, 4 traces, `--write-smoke`).

## Results

Summary run `2026-12-16_001720_summary`. Share of the failed renamed traces whose first error is at each place:

| model | name ending | first piece of a name | scored again in December |
|---|---|---|---|
| 0.1%, seed 1 | .607 | .059 | .607 / .059 |
| 0.1%, seed 2 | .564 | .042 | .563 / .042 |
| 0.1%, seed 3 | .587 | .037 | .587 / .037 |
| 1%, seed 1 | .656 | .096 | .656 / .096 |

**Answer: confirmed.** With a subword tokenizer the first error still falls where the name should end (56 to 66%),
and rarely on its first piece (4 to 10%). The failure is not an artefact of the character-level tokenizer.

**Seed 1 needs its own tokenizer.** Its model was trained in September; the data folder, including `bpe.json`, was built
again on 18 November. With the new tokenizer almost every trace is wrong (.160 / .380), which says nothing about the
model. The experiment now takes the original tokenizer and test files from `data_p0.1sb.tar.zst`, and the printed
value returns exactly.

## Notes

- Checkpoint choice matters: seed 2's `checkpoint_1.00` gives .553 and 1%'s `checkpoint_1.02` gives
  .712, both outside the printed range. The printed rows use the snapshots listed above; why
  seeds 2/3 use 1.33 and seed 1 uses 1.00 is not documented (they were the latest scored).
- The seed-1 row was scored on the September data, before the 18 November rebuild of
  `data_p0.1sb`; so `legacy` scores it on the archived data (see Results).
- This definition is teacher-forced (first wrong token given the reference prefix), unlike
  `renaming/failure_location` (first divergence of a greedy trace).
- The ICLR App. C BBPE/SP tracers' error positions (item A3) were never measured; these
  runs replaced them.
