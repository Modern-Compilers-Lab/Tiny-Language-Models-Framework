"""Shared by the realcode/ questions: where the 19.1M StarCoder assets are, how to call the
original (October 2026) scripts that produced the printed numbers, and the seed statistics.

Profile paths used (see questions/names/smoke_fixtures.py for a smoke profile):
    starcoder19m_runs            .../small_scale_diversity_starcoder/runs/starcoder  ({arm}-s{seed}/snap100)
    starcoder19m_eval_corpus     the extracted eval_corpus/ (real6_corpus.json, cached views, cloze cache)
    starcoder19m_code            .../small_scale_diversity_starcoder  (paper_evaluate.py, strict.py)
    starcoder_paper_experiments  .../starcoder_paper_experiments  (ablation_engine.py, ablation_score.py)
    starcoder19m_paper_results   .../small_scale_diversity_starcoder/runs/report  (the CSVs behind the figures)
    extra19m_results             .../starcoder_paper_experiments/runs/extra19M  (the archived outputs)

The original scripts live outside this repository (our October code); they are called
unchanged through codelab.legacy.run, which records each script's SHA-256. Native ports
(codelab.evaluate.code_tasks, codelab.interp.methods) wait for gates G-E2 and G-I2.

Library candidates: paired() (seed-paired t interval) -> codelab.results stats;
plot_curves() -> codelab.results plotting.
"""
import json
import math
from pathlib import Path

from codelab import legacy, profile, results

T_975_DF2 = 4.302652729911275       # two-sided 95% t quantile, 2 degrees of freedom (3 seeds)
TASK_TITLES = {"idreproduction": "Identifier reproduction",
               "vmloc_localization": "Variable-misuse localization", "cloze_all": "Cloze test"}


def device():
    return "cpu" if profile.smoke() else "cuda"


def eval_corpus():
    return profile.path("starcoder19m_eval_corpus")


def checkpoint(arm, seed, source="stored"):
    """The snap100 folder of one 19M model: stored (October runs) or retrained (realcode/train_19m)."""
    if source == "stored":
        path = profile.path("starcoder19m_runs") / f"{arm}-s{seed}" / "snap100"
    else:
        table = results.read("checkpoint.csv", question="realcode/train_19m",
                             which="smoke" if profile.smoke() else "latest")
        row = table[(table.arm == arm) & (table.seed == seed)]
        if row.empty:
            raise results.NoRuns(f"realcode/train_19m has no finished model for {arm} seed {seed}")
        path = Path(row.iloc[-1]["snapshot"])
    if not (path / "model.safetensors").exists():
        raise profile.MissingAsset(f"missing checkpoint {path}")
    return path


def run_original(script, args, name=None, folder="starcoder19m_code"):
    """Run one original script unchanged (hash seed 0, its own folder first on the path)."""
    code = profile.path(folder)
    env = dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
               HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", PYTHONPATH=str(code))
    result = legacy.run(code / script, args=[str(a) for a in args], env=env, name=name)
    return result.folder


def read_json(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------- statistics
def paired(table, treated, control, value_columns=("accuracy", "retention"), by=("task", "N")):
    """Seed-paired differences treated - control: mean, sample SD, t(2) 95% interval, signs."""
    rows = []
    for keys, group in table.groupby(list(by)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for column in value_columns:
            a = group[group.arm == treated].set_index("seed")[column]
            b = group[group.arm == control].set_index("seed")[column]
            seeds = sorted(set(a.dropna().index) & set(b.dropna().index))
            d = [float(a[s] - b[s]) for s in seeds]
            mean = sum(d) / len(d) if d else None
            sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else None
            half = T_975_DF2 * sd / math.sqrt(len(d)) if sd is not None and len(d) == 3 else None
            rows.append(dict(zip(by, keys), contrast=f"{treated}-{control}", metric=column, seeds=seeds,
                             per_seed=d, mean=mean, sd=sd,
                             low=None if half is None else mean - half, high=None if half is None else mean + half,
                             negative_seeds=sum(x < 0 for x in d)))
    import pandas as pd
    return pd.DataFrame(rows)


def compare_with_paper(summary, tolerance=5e-4):
    """R0 check: our seed means against the CSV behind the printed figures (starcoder_summary.csv)."""
    import pandas as pd
    paper = pd.read_csv(profile.path("starcoder19m_paper_results") / "starcoder_summary.csv")
    merged = summary.merge(paper, on=["task", "arm", "N"], suffixes=("", "_paper"))
    for column in ("accuracy_mean", "retention_mean"):
        merged[column + "_diff"] = merged[column] - merged[column + "_paper"]
    merged["match_r0"] = (merged.accuracy_mean_diff.abs() <= tolerance) & (merged.retention_mean_diff.abs() <= tolerance)
    return merged


def plot_curves(summary, column, filename, arms):
    """One panel per task: `column` against N, one line per arm, band = +-1 sample SD."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = [t for t in TASK_TITLES if t in set(summary.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3), squeeze=False)
    sd = column.replace("_mean", "_sd")
    for ax, task in zip(axes[0], tasks):
        for arm in arms:
            part = summary[(summary.task == task) & (summary.arm == arm)].sort_values("N")
            if part.empty:
                continue
            ax.plot(part.N, part[column], marker="o", label=arm)
            if sd in part:
                ax.fill_between(part.N, part[column] - part[sd].fillna(0), part[column] + part[sd].fillna(0), alpha=0.2)
        ax.set_title(TASK_TITLES[task]); ax.set_xlabel("N renamed variables"); ax.set_xticks([0, 1, 2, 4, 8])
    axes[0][0].set_ylabel(column.replace("_mean", ""))
    axes[0][-1].legend()
    fig.tight_layout()
    fig.savefig(results.folder() / filename)
    plt.close(fig)

