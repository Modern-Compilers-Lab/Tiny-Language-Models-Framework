"""The benchmarks of the continued-pretraining runs and the 0.5B LR-rule table behind the forgetting range:
HumanEval / MBPP pass@1 with renamed and full prompts, Qwen2.5-Coder-0.5B, base and plain / halfvar /
natvar x 3 seeds (LR 2e-5, 900M tokens). REBUILT FROM STORED OUTPUTS: the original code/r3v2_bench3.py runs unchanged on
the stored per-task scored files results/R3/bench/scored/<tag>_{humaneval,mbpp,py150}.jsonl (see ../r3_stored.py and
README.md). No model is run; nothing is re-scored.

    $PY experiment.py --all              # 1 cell, CPU, under a minute
    $PY experiment.py --summarize        # paper_values.csv, check_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import r3_stored as S  # noqa: E402
from tinylm import cli, results  # noqa: E402

ANALYSES = {"q05lr2_bench3": ("r3v2_bench3", S.STORED + "/results/R3/cpt_v2/analysis/q05lr2_bench3.json")}
SEEDS = ("1337", "1338", "1339")


def run(experiment, source):
    analysis = experiment
    assert source == "stored"
    script, stored = ANALYSES[analysis]
    with S.guarded():
        S.load(script).main()        # writes <default out>.json -> redirected into stored_script_outputs/
    S.record(analysis, S.out_dir() / Path(stored).name, stored)


def summarize():
    t = S.values()
    g = S.getter(t)
    a = "q05lr2_bench3"
    rows = []
    for b in ("humaneval", "mbpp"):
        for c in ("full", "orig", "all_rand", "all_nat", "one_rand", "one_nat", "all_ph", "one_ph"):
            for pair in ("halfvar-plain", "natvar-plain", "natvar-halfvar"):
                p = f"{b}/{c}/{pair}"
                v = S.triple(g, a, p + "/pooled")
                rows.append(dict(label=f"{b} {c} {pair}", analysis=a, path=p + "/pooled", value=v[0], lo=v[1], hi=v[2],
                                 per_seed=" ".join(f"{g(a, f'{p}/per_seed/{i}'):+.5f}" for i in range(3)),
                                 n=int(g(a, f"{b}/{c}/n"))))
    # LR rule (Amendment 1): full-prompt pass@1, all tasks, run minus base (Section 7 forgetting range)
    for arm in ("plain", "halfvar", "natvar"):
        for s in SEEDS:
            for b in ("humaneval", "mbpp"):
                k = f"lr_rule/{arm}_{s}"
                d = g(a, f"{k}/{b}") - g(a, f"{k}/{b}_base")
                rows.append(dict(label=f"forgetting {b} full {arm} s{s}", analysis=a, path=f"{k}/{b} - {k}/{b}_base",
                                 value=d, lo=None, hi=None, per_seed="", n=None, arm=arm, loss=-d))   # loss = base - run
    results.save("paper_values.csv", pd.DataFrame(rows))
    results.save("check_summary.csv", results.read("check_by_section.csv"))
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(experiment=list(ANALYSES), source=["stored"]), summarize=summarize,
        renamed={"analysis": "experiment"},
        resources=dict(gpus=0, hours=1, cpus=4, memory="16G"))
