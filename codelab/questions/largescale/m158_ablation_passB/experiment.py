"""158M StarCoder, ablation pass B (ICLR App E.3): layer-matched random-head mean ablation (Fig 17, ICLR-24),
accuracy gap under copy-head removal (difference in differences, ICLR-25), per-seed gaps and swapped heads,
layers of the top heads. Runs our ablation45_passB.py (built on add_meanablate45.py)
unchanged through codelab.legacy, one cell per (seed, arm), meanabl45_env (Python 3.12, torch 2.11), on a
private mirror of runs/<seed run>, with --cross-from = the other arm's pass-A output of the same seed (from
largescale/m158_ablation_passA); then analyze_passB.py + summarize_passB.py. See README.md.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, legacy, profile, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
STAGE = "passB"
SCRIPT = "ablation45_passB.py"
SUMMARY_FILES = ["e2_summary.csv", "e3_summary.csv", "e2_per_seed.csv", "e3_per_seed.csv", "gate_meanabl45.csv",
                 "SUMMARY_passB.md"]


def _code(name):
    return profile.path("ablation45_dir") / "code" / name


def _env():
    return {**L.env(ARMS), "PYTHONPATH": "", "HF_HOME": str(profile.path("meanabl45_pkg") / "cache/hf"),
            "XDG_CACHE_HOME": str(profile.path("meanabl45_pkg") / "cache/xdg"), "OMP_NUM_THREADS": "4"}


def run(seed, arm):
    L.record_gpu()
    rd = L.mirror([seed], [arm])
    out = results.folder() / STAGE
    other = "halfvar" if arm == "plain" else "plain"
    cross = cell_outputs(question="largescale/m158_ablation_passA", stage="passA").get(f"{L.RUNS[seed]}_{other}_snap100.json")
    if cross is None:
        raise results.NoRuns(f"run largescale/m158_ablation_passA for seed {seed} arm {other} first")
    args = ["--run-dir", rd[0], "--arm", arm, "--out", out, "--cross-from", cross] + \
        (["--limit", "40"] if profile.smoke() else [])
    legacy.run(_code(SCRIPT), args=args, env=_env(), python=str(profile.path("m158_env_python")), name=STAGE)


def cell_outputs(question=None, stage=STAGE):
    """{name: path} of the per-(seed, arm) outputs (<run>_<arm>_snap100.{json,npz}) of the latest cells."""
    out = {}
    for folder in results.run_folders(question=question):
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        for f in (folder / stage).glob("*_snap100.*"):
            out[f.name] = f
    return out


def _clean(d):
    for k in ("model", "minutes", "run_dir", "when", "cross_from"):
        d.pop(k, None)
    return d


def summarize():
    import numpy as np
    cells = cell_outputs()
    stored = profile.path("ablation45_dir") / STAGE
    rows = []
    for name, f in sorted(cells.items()):
        if name.endswith(".json"):
            same = _clean(json.loads(f.read_text())) == _clean(json.loads((stored / name).read_text()))
        else:
            a, b = np.load(f, allow_pickle=True), np.load(stored / name, allow_pickle=True)
            same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
        rows.append(dict(file=name, identical_to_stored=bool(same)))
    results.save("check_against_stored.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string())
    d = results.folder() / STAGE
    d.mkdir(exist_ok=True)
    for name, f in cells.items():
        shutil.copy(f, d / name)
    res = results.folder() / f"{STAGE}_results"
    res.mkdir(exist_ok=True)
    py = str(profile.path("m158_env_python"))
    legacy.run(_code(f"analyze_{STAGE}.py"), args=[d, res], env=_env(), python=py, name="analyze")
    _extra_inputs(res)
    legacy.run(_code(f"summarize_{STAGE}.py"), args=[res], env=_env(), python=py, name="summarize")
    ref = profile.path("ablation45_dir") / f"{STAGE}_results"
    chk = [dict(file=n, identical_to_stored=(res / n).exists() and (res / n).read_text() == (ref / n).read_text())
           for n in SUMMARY_FILES if (ref / n).exists()]
    results.save("check_against_paper.csv", pd.DataFrame(chk))
    print(pd.DataFrame(chk).to_string())


def _extra_inputs(res):
    """base_first_ood.json: read by summarize_passB.py, written by no script (hand-made on 7 Nov). Copied
    from the stored passB_results and flagged in check_against_paper.csv; see README."""
    src = profile.path("ablation45_dir") / "passB_results" / "base_first_ood.json"
    if src.exists():
        shutil.copy(src, res / "base_first_ood.json")


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS), summarize=summarize, resources=dict(gpus=1, hours=1, cpus=8, memory="32G"))
