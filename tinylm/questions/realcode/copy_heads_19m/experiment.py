"""Are the copy heads of the 19.1M StarCoder necessary, and do they carry the renaming advantage?

Runs the harness ablation_engine.py (E2 mean ablation with matched controls, E3 gap
under ablation, E4 attention, E5 forced attention, E6 error taxonomy) unchanged on the stored
plain and halfvar checkpoints, one training seed per cell (both arms, so that seed-paired
conditions exist), then reduces all seeds with ablation_score.py. See README.md.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import legacy19m  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar"]
CHECKPOINTS = "stored"            # "stored" (R0) or "retrained" (realcode/train_19m, R1)
ENGINE = "ablation_engine.py"     # the original script; copy_heads_19m_retrained sets its own wrapper


def run(seed):
    out = results.folder() / "predictions"
    if profile.smoke():
        # The engine needs a GPU allocation; on CPU its own --smoke takes about 10 minutes, so the
        # smoke run reduces the archived predictions of this seed instead (wiring check only).
        out.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            for suffix in (".json", ".npz"):
                shutil.copy(profile.path("extra19m_results") / f"full-{arm}-{seed}{suffix}", out)
    else:
        registry = write_registry(results.folder() / "registry.json", seed)
        legacy19m.run_original(ENGINE, [
            "--model", "small", "--registry", registry, "--seeds", seed, "--arms", *ARMS,
            "--eval-set", "original", "--device", "cuda", "--out", out], name="engine",
            folder="starcoder_paper_experiments")
    legacy19m.run_original("ablation_score.py", ["--out", out], name="score", folder="starcoder_paper_experiments")
    long = pd.read_csv(out / "full-long.csv")
    results.save("long.csv", long)                                  # every scalar, this seed
    for arm in ARMS:                                                # ICLR-29: where renaming errors start
        arrays = np.load(out / f"full-{arm}-{seed}.npz")
        before, after = arrays["base_identity"], arrays["base_samelen"]   # [item, (first token, whole name)]
        broken = before[:, 1] & ~after[:, 1]
        results.add("first_error.csv", arm=arm, seed=seed, broken_by_renaming=int(broken.sum()),
                    first_token_wrong=int((broken & ~after[:, 0]).sum()),
                    first_token_share=float((broken & ~after[:, 0]).sum() / broken.sum()))


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    pooled = results.folder() / "predictions"                       # all seeds, then one reduction
    pooled.mkdir(exist_ok=True)
    for folder in results.cell_folders(smoke=profile.smoke()):
        for f in (folder / "predictions").glob("full-*-1[0-9][0-9][0-9].*"):   # full-<arm>-<seed>.json/.npz
            shutil.copy(f, pooled)
    legacy19m.run_original("ablation_score.py", ["--out", pooled], name="score", folder="starcoder_paper_experiments")
    metrics = json.loads((pooled / "full-metrics.json").read_text())
    results.save("seed_means.csv", _table(metrics["summary"]))
    results.save("paired.csv", _table(metrics["paired_differences"]))
    results.save("e3_did.csv", pd.DataFrame([dict(view=v["view"], metric=v["metric"], k=v["k"], verdict=v["verdict"],
                                                  **{f"did_{k}": x for k, x in v["did"].items() if k in ("mean", "sd", "ci", "negative")})
                                             for v in metrics["E3_verdicts"]]))
    errors = results.read("first_error.csv", which=which)
    results.save("first_error_summary.csv", errors.groupby("arm").first_token_share.agg(["mean", "std", "count"]).reset_index())
    if not profile.smoke():                                          # R0: same predictions as the archive
        ours = pd.read_csv(pooled / "full-long.csv")
        archive = pd.read_csv(profile.path("extra19m_results") / "full-long.csv")
        keys = ["arm", "seed", "task", "N", "view", "condition", "k", "metric"]
        check = ours.merge(archive, on=keys, suffixes=("", "_archive"))
        check["abs_diff"] = (check.value - check.value_archive).abs()
        results.save("check_against_archive.csv", check)
        print("largest difference from the archived outputs:", check.abs_diff.max())
    print(errors.to_string())


def _table(rows):
    return pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows])


def write_registry(path, seed=1337):
    """The engine's model registry, with this machine's checkpoint and corpus locations.

    Stored checkpoints follow one pattern ({seed} filled in by the engine); retrained ones live in
    run folders with their own time stamps, so the registry names this cell's seed directly."""
    spe = profile.path("starcoder_paper_experiments")
    entry = json.loads((spe / "models.json").read_text())["models"]["small"]
    runs = profile.path("starcoder19m_runs")
    if CHECKPOINTS == "stored":
        entry["checkpoints"] = {arm: str(legacy19m.checkpoint(arm, 1337, CHECKPOINTS)).replace("1337", "{seed}")
                                for arm in ARMS}
    else:
        entry["checkpoints"] = {arm: str(legacy19m.checkpoint(arm, seed, CHECKPOINTS)) for arm in ARMS}
    entry["tokenizer"] = str(runs / "plain-s1337/snap100")
    entry["corpus"] = str(legacy19m.eval_corpus())
    Path(path).write_text(json.dumps({"models": {"small": entry}}, indent=1))
    return path


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS), summarize=summarize, resources=dict(gpus=1, hours=4, cpus=4, memory="48G"))
