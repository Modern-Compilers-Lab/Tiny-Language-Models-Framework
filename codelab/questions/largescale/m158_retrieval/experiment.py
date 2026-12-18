"""158M StarCoder, Table 4 retrieval task (ICLR App D.4 Table 4, ICLR-14 retrieval rows): the renamed function
must retrieve its own original among the ~2,000 originals (mean-pooled last hidden state, cosine). Runs the
student's lib/eval_snapshot.py --tasks curves unchanged through codelab.legacy, Python 3.10 / torch 2.5.1
(py310_env), with the arguments of scale25_pkg/04_eval.sh, on the stored snap100 snapshots (read in place).
One cell per (seed, arm). See README.md.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codelab import cli, legacy, profile, results  # noqa: E402

RUNS = {1337: "s25_run", 1338: "s25_run_s1338", 1339: "s25_run_s1339"}
ARMS = ["plain", "halfvar"]
SCRIPT = "scale25_pkg/lib/eval_snapshot.py"


def _env():
    return dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="", TOKENIZERS_PARALLELISM="false",
                HF_HUB_OFFLINE="1", WHYSCALE_BLOCK="400", S25_REPRO=str(profile.path("m158_s25_repro")),
                WHYSCALE_CACHE=str(profile.path("m158_eval_corpus")), OMP_NUM_THREADS="8")


def run(seed, arm):
    import os
    import torch
    profile.require_gpu()
    (results.folder() / "gpu.json").write_text(json.dumps({"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                                           "gpu": torch.cuda.get_device_name(0)}))
    snap = profile.path("m158_ckpt_student") / RUNS[seed] / "ckpt" / arm / "snap100"
    out = results.folder() / f"{arm}_snap100_curves.json"
    args = ["--model", snap, "--arm", arm, "--snap", "snap100", "--tasks", "curves", "--out", out,
            "--n", "200" if profile.smoke() else "2000", "--batch", "16", "--max-len", "320", "--device", "auto"]
    legacy.run(profile.path("m158_ckpt_student") / SCRIPT, args=args, env=_env(),
               python=str(profile.path("py310_python")), name="eval_snapshot")


def _cells():
    out = {}
    for f in results.run_folders():
        if f.name.endswith(("_smoke", "_summary")):
            continue
        c = json.loads((f / "config.json").read_text())["cell"]
        out[(c["seed"], c["arm"])] = f / f"{c['arm']}_snap100_curves.json"
    return out


def summarize():
    """R0: the 'retrieval' (and 'views_meta') parts of every cell's JSON equal the stored
    <run>/results/raw/<arm>_snap100_curves.json (timing fields ignored); then the Table 4 retrieval rows
    (accuracy N=0..8 mean over seeds; N=8 retained / supported summed over seeds) rebuilt."""
    def clean(d):
        if isinstance(d, dict):
            return {k: clean(v) for k, v in d.items() if k not in ("seconds", "when", "model")}
        if isinstance(d, list):
            return [clean(v) for v in d]
        return d
    rows, table = [], []
    for (seed, arm), f in sorted(_cells().items()):
        new = json.loads(f.read_text())
        ref = json.loads((profile.path("m158_student_results") / RUNS[seed] / "results" / "raw" / f.name).read_text())
        rows.append(dict(seed=seed, arm=arm,
                         retrieval_identical=clean(new["retrieval"]) == clean(ref["retrieval"]),
                         views_meta_identical=clean(new["views_meta"]) == clean(ref["views_meta"])))
        r = new["retrieval"]
        for N in (0, 1, 2, 4, 8):
            acc = r["N0_accuracy"] if N == 0 else r["accuracy"][str(N)]
            ret = 1.0 if N == 0 else r["retention"][str(N)]
            sup = r["N0_n"] if N == 0 else r["retention_support"][str(N)]
            table.append(dict(seed=seed, arm=arm, N=N, accuracy=acc, retention=ret, support=sup,
                              retained=round(ret * sup)))
    chk = pd.DataFrame(rows)
    results.save("check_against_stored.csv", chk)
    print(chk.to_string())
    t = pd.DataFrame(table)
    results.save("retrieval_per_seed.csv", t)
    # the student's curves_5tasks.csv (the table Table 4 was built from): accuracy and retention per seed
    cmp = []
    for seed, run in RUNS.items():
        c = pd.read_csv(profile.path("m158_student_results") / run / "results" / "curves_5tasks.csv")
        c = c[(c.snap == "snap100") & (c.task == "retrieval")]
        for _, r in t[t.seed == seed].iterrows():
            ref = c[(c.arm == r.arm) & (c.N == r.N)].iloc[0]
            cmp.append(dict(seed=seed, arm=r.arm, N=r.N, accuracy=r.accuracy, accuracy_student=ref.accuracy,
                            retention=r.retention, retention_student=ref.retention,
                            abs_diff=max(abs(r.accuracy - ref.accuracy), abs(r.retention - ref.retention))))
    cmp = pd.DataFrame(cmp)
    results.save("check_against_curves5tasks.csv", cmp)
    print("curves_5tasks rows:", len(cmp), "max |diff|", cmp.abs_diff.max())
    s = t.groupby(["arm", "N"]).agg(accuracy_mean=("accuracy", "mean"), retained=("retained", "sum"),
                                     support=("support", "sum")).reset_index()
    results.save("retrieval_summary.csv", s)
    print(s.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(seed=list(RUNS), arm=ARMS), summarize=summarize,
        resources=dict(gpus=1, hours=1, cpus=8, memory="32G"))
