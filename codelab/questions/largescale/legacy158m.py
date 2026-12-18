"""Shared by the largescale/m158_* mechanism questions: where the 158M StarCoder assets are and how to
run the original (September 2026) add-on scripts of the poolvar package (add_mech45.py,
add_pairedloc45.py, add_meanablate45.py, add_force45.py, poolvar.py) unchanged.

Those scripts read <run_dir>/ckpt/<arm>/snap*/ and <run_dir>/eval_corpus/, and WRITE their results
into <run_dir>/results/. To never touch the stored results, every CodeLab run gets its own mirror
of the run directories inside its run folder: ckpt/<arm>/snap100 symlinked to the stored snapshot,
eval_corpus copied (10 MB), poolvar_settings.json copied, results/ empty.

Profile paths:
    m158_runs        our run folders (runs/s25_run, s25_run_s1338, s25_run_s1339: ckpt symlinks to the
                     student's plain/halfvar snapshots + our poolvar, eval_corpus, stored results/)
    m158_pkg         the poolvar package (poolvar_pkg/: add_*.py, poolvar.py, vendor/)
    m158_env_python  the environment that produced the stored results: meanabl45_env (Python 3.12,
                     torch 2.11.0+cu128, transformers 5.5.4, installed 24 Sep 2026, before the runs)

Item sets depend on the Python version: Python 3.12 builds 1,513 functions (n_items 18,723 for the
mechanism scripts), Python 3.10 builds 1,998 (Table 4). Each question states which one it reproduces.
"""
import os
import shutil
from pathlib import Path

from codelab import legacy, profile, results

RUNS = {1337: "s25_run", 1338: "s25_run_s1338", 1339: "s25_run_s1339"}
ARMS = ["plain", "halfvar", "poolvar"]


def mirror(seeds, arms=ARMS, root=None, source="m158_runs"):
    """Mirror of the run directories of `seeds` (under the profile path `source`) inside the current
    run folder; returns their paths."""
    root = Path(root or results.folder()) / "runs"
    out = []
    for seed in seeds:
        src = profile.path(source) / RUNS[seed]
        dst = root / RUNS[seed]
        for arm in arms:
            snap = (src / "ckpt" / arm / "snap100").resolve()
            (dst / "ckpt" / arm).mkdir(parents=True, exist_ok=True)
            link = dst / "ckpt" / arm / "snap100"
            if not link.exists():
                link.symlink_to(snap)
            for f in (src / "ckpt" / arm).iterdir():          # history.json (training step), DONE
                if f.is_file() and not (dst / "ckpt" / arm / f.name).exists():
                    shutil.copy(f, dst / "ckpt" / arm / f.name)
        if not (dst / "eval_corpus").exists():
            shutil.copytree(src / "eval_corpus", dst / "eval_corpus")
        if (src / "poolvar_settings.json").exists():
            shutil.copy(src / "poolvar_settings.json", dst / "poolvar_settings.json")
        (dst / "results").mkdir(exist_ok=True)
        out.append(dst)
    return out


def env(arms=ARMS, gpu=None):
    e = dict(PYTHONHASHSEED="0", TOKENIZERS_PARALLELISM="false", PYTHONWARNINGS="ignore",
             PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", S25_ARMS=",".join(arms),
             HF_HOME=os.environ.get("HF_HOME", ""), XDG_CACHE_HOME=os.environ.get("XDG_CACHE_HOME", ""))
    return e


def run_script(script, run_dirs, args=(), arms=ARMS, name=None, python="m158_env_python", extra_env=None):
    """Run <script> (relative to the poolvar package, or absolute) unchanged on the mirrored run dirs,
    with the environment named by the profile path `python` (default meanabl45_env)."""
    a = []
    for rd in run_dirs:
        a += ["--run-dir", str(rd)]
    path = Path(script) if Path(script).is_absolute() else profile.path("m158_pkg") / script
    return legacy.run(path, args=a + [str(x) for x in args], env={**env(arms), **(extra_env or {})},
                      python=str(profile.path(python)), name=name or Path(script).stem)


def stored(seed, *parts):
    return profile.path("m158_runs") / RUNS[seed] / "results" / Path(*parts)


def record_gpu():
    """The GPU index and name of this run, written to the run's config (hung runs are traceable)."""
    import torch
    cur = results.folder()
    info = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (cur / "gpu.json").write_text(__import__("json").dumps(info))
    return info


# ---------------------------------------------------------------- worker cells + plot-only tables
def worker_cell(script, raw, seed, arm, source="m158_runs_rescore", python="m158_env_python", extra_env=None):
    """One (seed, arm) worker of an add-on script (`--worker ARM snap100`) on a private mirror; copies
    results/<raw>/<arm>_snap100.json into the run folder and returns it."""
    rd = mirror([seed], [arm], source=source)
    args = ["--worker", arm, "snap100"] + (["--smoke"] if profile.smoke() else [])
    run_script(script, rd, args=args, arms=[arm], python=python, extra_env=extra_env)
    out = rd[0] / "results" / raw / f"{arm}_snap100.json"
    shutil.copy(out, results.folder() / f"{arm}_snap100.json")
    return out


def cell_outputs(question=None):
    """{(seed, arm): json path} of the latest finished non-smoke worker cells of a question."""
    import json
    out = {}
    for folder in results.run_folders(question=question):
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        cell = json.loads((folder / "config.json").read_text()).get("cell", {})
        f = folder / f"{cell.get('arm')}_snap100.json"
        if f.exists():
            out[(cell["seed"], cell["arm"])] = f
    return out


def compare_raw(cells, raw, source="m158_runs_rescore", drop=("model", "minutes", "when", "run_dir")):
    """R0 per (seed, arm): the cell's raw JSON equal to the stored one, ignoring run-specific fields."""
    import json

    def clean(d):
        if isinstance(d, dict):
            return {k: clean(v) for k, v in d.items() if k not in drop}
        if isinstance(d, list):
            return [clean(v) for v in d]
        return d
    rows = []
    for (seed, arm), f in sorted(cells.items()):
        ref = profile.path(source) / RUNS[seed] / "results" / raw / f.name
        rows.append(dict(seed=seed, arm=arm, identical_to_stored=clean(json.loads(f.read_text())) == clean(json.loads(ref.read_text()))))
    return rows


def plot_only_table(script, raw, numbers, cells, arms=ARMS, source="m158_runs_rescore", python="m158_env_python",
                    extra_env=None, extra_raw=None):
    """Rebuild the script's numbers table from the cells' raw JSONs (`--plot-only`, no model run) and
    compare it byte for byte with the stored table of the first stored run dir."""
    seeds = sorted({s for s, _ in cells})
    rds = mirror(seeds, arms, source=source, root=results.folder() / "table")
    for (seed, arm), f in cells.items():
        d = rds[seeds.index(seed)] / "results" / raw
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / f.name)
    for raw2, cells2 in (extra_raw or {}).items():          # other scripts' outputs the table reads
        for (seed, arm), f in cells2.items():
            if seed in seeds:
                d = rds[seeds.index(seed)] / "results" / raw2
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, d / f.name)
    run_script(script, rds, args=["--plot-only"], arms=arms, python=python, extra_env=extra_env, name="table")
    mine = rds[0] / "results" / numbers
    ref = profile.path(source) / RUNS[seeds[0]] / "results" / numbers
    shutil.copy(mine, results.folder() / numbers)
    return mine.read_text() == ref.read_text()
