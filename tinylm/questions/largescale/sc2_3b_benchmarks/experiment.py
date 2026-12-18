"""StarCoder2-3B continued pre-training (3B): does quartervar keep HumanEval/MBPP under renaming
without a cost against plain, and how much forgetting against the base model remains? (block L5)

Re-scores the STORED models (base StarCoder2-3B, plain / halfvar / quartervar x seeds 1337-1339, LR 2e-5,
900M tokens) with TinyLM's r3b_benchmark (version 2 = r3b_eval2.py: trailing newlines stripped from
the prompt), on the original prompt sets, under torch 2.5.1 (the stored environment). See README.md.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tinylm import cli, profile, results
from tinylm.evaluate.benchmarks import r3b_benchmark

ARMS = ["base", "plain", "halfvar", "quartervar"]
SEEDS = [1337, 1338, 1339]
BENCHES = ["humaneval", "mbpp"]
VERSION = 2                       # the stored sc2 runs used r3b_eval2.py (gen keys "codestrip")
TAGS = {"base": "sc2_3b_v2nl", "plain": "sc2lr2_plain_s{seed}", "halfvar": "sc2lr2_halfvar_s{seed}",
        "quartervar": "sc2lr2q_quartervar_s{seed}"}
PAIRS = [("halfvar", "plain"), ("quartervar", "plain"), ("quartervar", "halfvar")]
B = 2000                          # paired bootstrap over tasks, as code/r3q_analyze3.py


def tag(arm, seed):
    return TAGS[arm].format(seed=seed)


def model_path(arm, seed):
    if arm == "base":
        return "bigcode/starcoder2-3b"
    return str(profile.path("pretrained_checkpoints") / tag(arm, seed))


def run(arm, seed, bench):
    if arm == "base" and seed != SEEDS[0]:
        print("base model: one seed only (scored once)")
        return
    sets = profile.path("pretrained_results") / "R3/bench/sets"
    conds = ("orig", "all_rand") if profile.smoke() else None
    out = r3b_benchmark(model_path(arm, seed), str(sets), benches=(bench,), version=VERSION, conds=conds,
                        python=str(profile.path("py310_python")))[bench]
    import torch
    from tinylm.evaluate.benchmarks import r3b_rows
    rows = list(r3b_rows(str(sets), bench, conds))           # per_item has no cond/k: add them by index
    t = out.per_item.copy().sort_values("index").reset_index(drop=True)
    t["cond"] = [rows[i].meta["cond"] for i in t["index"]]
    t["k"] = [rows[i].meta["k"] for i in t["index"]]
    t.insert(0, "arm", arm)
    t.insert(1, "seed", seed)
    results.save(f"per_item_{bench}.csv.gz", t)
    for cond, rate in t.groupby("cond", sort=False)["correct"].mean().items():
        results.add("by_condition.csv", arm=arm, seed=seed, bench=bench, cond=cond, pass_rate=rate,
                    rows=int((t["cond"] == cond).sum()), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")


def _stored(arm, seed, bench):
    f = profile.path("pretrained_results") / "R3/bench/scored" / f"{tag(arm, seed)}_{bench}.jsonl"
    return pd.DataFrame([json.loads(l) for l in open(f) if l.strip()])


def _task_view(t, col):
    """bench3 / r3q task view: pass@1 per task (mean over variants k); a task counts only if its orig
    row and all its variants have a passing reference solution."""
    o = t[t.cond == "orig"].set_index("task_id")
    out = {}
    for cond, g in t.groupby("cond"):
        v = {}
        for task, gg in g.groupby("task_id"):
            if task in o.index and bool(o.loc[task, "ref_pass"]) and gg["ref_pass"].astype(bool).all():
                v[task] = gg[col].astype(float).mean()
        out[cond] = v
    return out


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    table = results.read("by_condition.csv", which=which)
    rows, views = [], {}
    for bench in BENCHES:
        try:
            items = results.read(f"per_item_{bench}.csv.gz", which=which)
        except FileNotFoundError:
            print(f"no {bench} cells yet")
            continue
        for (arm, seed), mine in items.groupby(["arm", "seed"]):
            st = _stored(arm, seed, bench)
            mine = mine.sort_values("index").reset_index(drop=True)
            if len(mine) != len(st):
                st = st[st.cond.isin(set(mine.cond))].reset_index(drop=True)
            same_c = (mine["completion"].values == st["completion"].values)
            same_p = (mine["correct"].astype(bool).values == st["pass"].astype(bool).values)
            rows.append(dict(bench=bench, arm=arm, seed=seed, rows=len(st), completions_differ=int((~same_c).sum()),
                             pass_differ=int((~same_p).sum()), same_completion_pass_differ=int((same_c & ~same_p).sum()),
                             stored=float(st["pass"].mean()), tinylm=float(mine["correct"].mean())))
            st = st.assign(tinylm=mine["correct"].astype(bool).values)
            views[(bench, arm, seed)] = (_task_view(st, "pass"), _task_view(st, "tinylm"))
    results.save("check_against_stored.csv", pd.DataFrame(rows))          # rule R0: bitwise per item
    con = []
    for bench in BENCHES:
        for cond in ("orig", "all_nat", "all_rand", "all_ph", "one_nat", "one_rand", "one_ph", "full"):
            for h, p in PAIRS:
                keys = [(bench, a, s) for a in (h, p) for s in SEEDS]
                if not all(k in views and cond in views[k][0] for k in keys):
                    continue
                ids = sorted(set.intersection(*[set(views[k][0][cond]) for k in keys]))
                idx = np.random.default_rng(0).integers(0, len(ids), size=(B, len(ids)))
                for src, j in (("stored", 0), ("tinylm", 1)):
                    arm = lambda a: np.stack([[views[(bench, a, s)][j][cond][t] for t in ids] for s in SEEDS])
                    d = (arm(h) - arm(p)).mean(0)
                    m = d[idx].mean(1)
                    con.append(dict(bench=bench, cond=cond, pair=f"{h}-{p}", source=src, n=len(ids), diff=float(d.mean()),
                                    lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5))))
    results.save("contrasts.csv", pd.DataFrame(con))
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(con).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS, bench=BENCHES), summarize=summarize,
        resources=dict(gpus=1, hours=3, cpus=24, memory="64G"))
