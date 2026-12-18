"""158M StarCoder: the small-pool control (ICLR App D.7 / Fig 16, ICLR-17; TinyLM App poolvar fig:poolvar,
TL-S6): does the gain of halfvar come from name diversity or from renaming itself? halfvar - poolvar
retention at N = 8: +.225 / +.106 / +.049 (identifier reproduction, misuse localization, cloze).

Cells: add_4tasks.py workers (group "curves" = retrieval + identifier reproduction -> raw_4tasks;
group "both" = misuse localization + cloze -> raw_vmloc, raw_cloze), per (seed, arm), unchanged through
codelab.legacy, meanabl45_env (Python 3.12, torch 2.11), on a private mirror of runs_rescore/.
summarize: curves_4tasks.csv rebuilt per seed (add_4tasks --plot-only) and poolvar.py compare over a mirror
holding this question's outputs plus those of m158_mech45, m158_mean_ablation and m158_forced_attention;
compared with the stored runs_rescore/*/results/curves_4tasks.csv and poolvar_results/poolvar_numbers.md.
See README.md.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy158m as L  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar", "poolvar"]
GROUPS = {"curves": ["raw_4tasks"], "both": ["raw_vmloc", "raw_cloze"]}
OTHERS = {"raw_mech45": "largescale/m158_mech45", "raw_meanabl45": "largescale/m158_mean_ablation",
          "raw_force45": "largescale/m158_forced_attention"}


def run(seed, arm, group):
    L.record_gpu()
    rd = L.mirror([seed], [arm], source="m158_runs_rescore")
    args = ["--worker", arm, "snap100", group] + (["--smoke"] if profile.smoke() else [])
    L.run_script("add_4tasks.py", rd, args=args, arms=[arm])
    out = rd[0] / "results" / ("smoke_4tasks" if profile.smoke() else "")  # add_4tasks.py --smoke writes to results/smoke_4tasks/
    for raw in GROUPS[group]:
        shutil.copy(out / raw / f"{arm}_snap100.json", results.folder() / f"{raw}__{arm}_snap100.json")


def _cells():
    """{(raw, seed, arm): path} of this question's latest finished cells."""
    out = {}
    for folder in results.run_folders():
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        cell = json.loads((folder / "config.json").read_text()).get("cell", {})
        for f in folder.glob("raw_*__*_snap100.json"):
            out[(f.name.split("__")[0], cell["seed"], cell["arm"])] = f
    return out


def summarize():
    cells = _cells()
    rows = []
    for (raw, seed, arm), f in sorted(cells.items()):
        ref = profile.path("m158_runs_rescore") / L.RUNS[seed] / "results" / raw / f"{arm}_snap100.json"
        a, b = json.loads(f.read_text()), json.loads(ref.read_text())
        for d in (a, b):
            for k in ("model", "when", "minutes"):
                d.pop(k, None)
            if isinstance(d.get("provenance"), dict):
                d["provenance"].pop("time", None)
        rows.append(dict(raw=raw, seed=seed, arm=arm, identical_to_stored=a == b))
    results.save("check_against_stored.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string())
    # mirror with every raw output, then the original tables
    seeds = sorted({s for _, s, _ in cells})
    rds = L.mirror(seeds, ARMS, source="m158_runs_rescore", root=results.folder() / "table")
    for (raw, seed, arm), f in cells.items():
        d = rds[seeds.index(seed)] / "results" / raw
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / f"{arm}_snap100.json")
    for raw, q in OTHERS.items():
        for (seed, arm), f in L.cell_outputs(question=q).items():
            if seed in seeds:
                d = rds[seeds.index(seed)] / "results" / raw
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, d / f.name)
    for numbers, q in (("mech45_numbers.md", "m158_mech45"), ("meanabl45_numbers.md", "m158_mean_ablation"),
                       ("force45_numbers.md", "m158_forced_attention")):   # the tables compare copies
        summaries = [f for f in results.run_folders(question=f"largescale/{q}") if "summary" in f.name
                     and not f.name.endswith("smoke") and (f / numbers).exists()]
        if summaries:
            shutil.copy(summaries[-1] / numbers, rds[0] / "results" / numbers)
    same_curves = []
    for seed, rd in zip(seeds, rds):
        L.run_script("add_4tasks.py", [rd], args=["--plot-only"], name=f"curves_{seed}")
        ref = profile.path("m158_runs_rescore") / L.RUNS[seed] / "results" / "curves_4tasks.csv"
        same_curves.append(dict(seed=seed, curves_identical=(rd / "results" / "curves_4tasks.csv").read_text() == ref.read_text()))
    out = results.folder() / "poolvar_results"
    L.legacy.run(profile.path("m158_pkg") / "poolvar.py",
                 args=["compare", "--runs-root", str(rds[0].parent), "--pooldata", str(profile.path("m158_pooldata")),
                       "--out", str(out)], env=L.env(ARMS), python=str(profile.path("m158_env_python")), name="compare")
    ref = profile.path("m158_poolvar_results") / "poolvar_numbers.md"
    same = (out / "poolvar_numbers.md").exists() and (out / "poolvar_numbers.md").read_text() == ref.read_text()
    results.save("check_against_paper.csv", pd.DataFrame(same_curves + [dict(seed="all", poolvar_numbers_identical=same)]))
    print(pd.DataFrame(same_curves).to_string(), "\npoolvar_numbers.md identical to the stored one:", same)


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS, arm=ARMS, group=list(GROUPS)), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=8, memory="32G"))
