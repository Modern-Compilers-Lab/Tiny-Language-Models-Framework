"""158M StarCoder (ICLR main scale): does half-variable renaming keep Table 4's three tasks under renaming,
and what does it cost on unmodified code? Seed-paired Table 4 (block L2).

Re-scores the stored 158M snapshots (plain, halfvar, poolvar x seeds 1337-1339, snap100) with the
original per-item scorer runs/analysis/code/table4_items.py (the student's decmech bundle), run
unchanged through codelab.legacy under Python 3.10 / torch 2.5.1. See README.md.
"""
import json
import math
import statistics as st

import numpy as np
import pandas as pd

from codelab import cli, legacy, profile, results

ARMS = ["plain", "halfvar", "poolvar"]
SEEDS = [1337, 1338, 1339]
RUN_DIR = {1337: "s25_run", 1338: "s25_run_s1338", 1339: "s25_run_s1339"}
TASKS = {"idrep": "idreproduction", "vmloc": "vmloc_localization", "cloze": "cloze_all"}
NS = [0, 1, 2, 4, 8]
T2 = 4.302652729911275            # t(0.975, df=2)


def snapshot(arm, seed):
    """plain/halfvar: the student's runs (read in place); poolvar: our poolvar runs."""
    root = profile.path("m158_ckpt_poolvar" if arm == "poolvar" else "m158_ckpt_student")
    return root / RUN_DIR[seed] / "ckpt" / arm / "snap100"


def run(arm, seed):
    tag = f"s{seed}_{arm}"
    env = dict(PYTHONHASHSEED="0", WHYSCALE_CACHE=str(profile.path("m158_eval_corpus")),
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    tasks = "idrep" if profile.smoke() else "idrep,vmloc,cloze"
    legacy.run(profile.path("analysis_code") / "table4_items.py",
               args=["--model", snapshot(arm, seed), "--out", ".", "--tag", tag, "--tasks", tasks],
               outputs=[f"{tag}.json", f"{tag}.npz"] + ([] if profile.smoke() else [f"{tag}_cloze_items.json"]),  # smoke runs idrep only: no cloze items
               python=str(profile.path("py310_python")), env=env, name=tag)
    agg = json.load(open(results.folder() / f"{tag}.json"))
    import torch
    for short, task in TASKS.items():
        for N in NS:
            key = f"{short}_N{N}_" + ("localization" if short == "vmloc" else "accuracy")
            k = n = acc = None
            if key in agg:
                k, n = agg[key]
                acc = k / n
            elif short == "cloze" and "cloze_summary" in agg:      # cloze: accuracy on the safe items
                cz = agg["cloze_summary"]
                if N == 0:
                    k, n, acc = cz["N0_accuracy_safe"]["k"], cz["N0_accuracy_safe"]["n"], cz["N0_accuracy_safe"]["rate"]
                else:
                    acc = cz[f"N{N}"]["accuracy_safe"]
            if acc is not None:
                results.add("accuracy.csv", arm=arm, seed=seed, task=task, N=N, correct=k, n=n, accuracy=acc,
                            torch=agg.get("torch"), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")


def _paired(d):
    m, sd = st.mean(d), st.stdev(d)
    h = T2 * sd / math.sqrt(len(d))
    return dict(mean=m, sd=sd, lo=m - h, hi=m + h, n_neg=sum(x < 0 for x in d))


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    stored_dir = profile.path("analysis_results") / "table4_items"
    rows = []
    for folder in results.run_folders():
        if folder.name.endswith("_smoke") != profile.smoke():
            continue
        for npz in sorted(folder.glob("s13*_*.npz")):
            tag = npz.stem
            ref = np.load(stored_dir / f"{tag}.npz", allow_pickle=True)
            new = np.load(npz, allow_pickle=True)
            keys = sorted(set(ref.files) & set(new.files))
            differ = [k for k in keys if not np.array_equal(ref[k], new[k])]
            rows.append(dict(tag=tag, folder=str(folder), arrays_compared=len(keys), arrays_differ=len(differ),
                             differ=" ".join(differ[:20]), only_stored=" ".join(sorted(set(ref.files) - set(new.files)))))
    if rows:
        results.save("check_against_stored.csv", pd.DataFrame(rows))       # rule R0, per item
    acc = results.read("accuracy.csv", which=which)
    out = []
    for task in TASKS.values():
        for N in NS:
            a = acc[(acc.task == task) & (acc.N == N)].set_index(["arm", "seed"])["accuracy"]
            if not all((x, s) in a.index for x in ("plain", "halfvar") for s in SEEDS):
                continue
            d = [a[("halfvar", s)] - a[("plain", s)] for s in SEEDS]
            out.append(dict(task=task, N=N, metric="acc", plain_mean=st.mean(a[("plain", s)] for s in SEEDS),
                            halfvar_mean=st.mean(a[("halfvar", s)] for s in SEEDS), **_paired(d),
                            per_seed=" ".join("%+.4f" % x for x in d)))
    if out:
        mine = pd.DataFrame(out)
        results.save("table4_paired_accuracy.csv", mine)
        ref = pd.read_csv(profile.path("analysis_results") / "E1_table4_paired" / "table4_paired.csv")
        ref = ref[ref.metric == "acc"]
        cmp = mine.merge(ref, on=["task", "N", "metric"], suffixes=("_codelab", "_paper"))
        cmp["abs_diff_mean"] = (cmp.mean_codelab - cmp.mean_paper).abs()
        results.save("check_against_paper.csv", cmp[["task", "N", "mean_codelab", "mean_paper", "abs_diff_mean",
                                                       "lo_codelab", "lo_paper", "hi_codelab", "hi_paper"]])
        print(cmp[["task", "N", "mean_codelab", "mean_paper", "abs_diff_mean"]].to_string())
    print(pd.DataFrame(rows).to_string())
    if not profile.smoke():
        item_bootstrap()


def item_bootstrap():
    """App D.4 per-seed paired item bootstrap (2,000 resamples): runs/analysis/code/analyze_round2.py, unchanged,
    through ../round2_on_mirror.py on a mirror whose table4_items/ holds this folder's per-item outputs (seeds
    1337-1339, plain/halfvar/poolvar). table4_new/ (seeds 1340-1342, fullvar) is the stored folder: out of scope,
    not reproduced; the script draws the 158M halfvar-plain contrast first and seeds 1337-1339 first within it,
    so their intervals depend only on their own items. qwen/ is left empty (Qwen rows: largescale/qwen_cpt_1e4).
    Every 158M row must equal the stored round2_results/round2_table4_contrasts.csv."""
    from pathlib import Path
    stored = profile.path("analysis_results")
    mirror = results.folder() / "rb_mirror"
    (mirror / "table4_items").mkdir(parents=True, exist_ok=True)
    (mirror / "qwen").mkdir(exist_ok=True)
    for folder in results.run_folders():
        if folder.name.endswith(("_smoke", "_summary")):
            continue
        for f in folder.glob("s13*_*"):
            if f.suffix in (".json", ".npz") and f.name != "config.json":
                link = mirror / "table4_items" / f.name
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(f)
    if not (mirror / "table4_new").exists():
        (mirror / "table4_new").symlink_to(stored / "table4_new")
    out = results.folder() / "round2_results"
    legacy.run(Path(__file__).resolve().parents[1] / "round2_on_mirror.py",
               args=[profile.path("analysis_code") / "analyze_round2.py", mirror, out, out / "paired_calls.json"],
               env=dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=""),
               python=str(profile.path("m158_env_python")), name="analyze_round2")
    new = pd.read_csv(out / "round2_table4_contrasts.csv", dtype=str, keep_default_na=False)
    ref = pd.read_csv(stored / "round2_results" / "round2_table4_contrasts.csv", dtype=str, keep_default_na=False)
    ref = ref[ref.contrast.str.startswith("158M")].reset_index(drop=True)
    assert len(new) == len(ref), (len(new), len(ref))
    chk = pd.DataFrame([dict(contrast=b.contrast, task=b.task, N=b.N, identical_to_stored=bool((a == b).all()))
                        for (_, a), (_, b) in zip(new.iterrows(), ref.iterrows())])
    results.save("check_round2_against_stored.csv", chk)
    print("158M round-2 rows identical:", int(chk.identical_to_stored.sum()), "of", len(chk))
    # unrounded values: analyze_round2 calls paired() for the 158M halfvar-plain contrast first, seed by seed
    # (1337, 1338, ...), and within a seed task by task (idrep, vmloc, cloze), N by N (0, 1, 2, 4, 8)
    import json
    calls = json.load(open(out / "paired_calls.json"))
    rows, i = [], 0
    for seed in SEEDS:
        for task in ("idrep", "vmloc", "cloze"):
            for N in NS:
                d, lo, hi, n = calls[i]
                i += 1
                r = new[(new.contrast == "158M halfvar - plain") & (new.task == task) & (new.N == str(N))].iloc[0]
                shown = next(x for x in r.per_seed.split() if x.startswith(f"{seed}:"))
                assert shown == "%d:%+.4f[%+.4f,%+.4f]" % (seed, d, lo, hi), (shown, d, lo, hi)
                rows.append(dict(task=task, N=N, seed=seed, diff=d, boot_lo=lo, boot_hi=hi, n_items=n, shown=shown))
    results.save("table4_item_bootstrap.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS), summarize=summarize,
        resources=dict(gpus=1, hours=1, cpus=8, memory="32G"))
