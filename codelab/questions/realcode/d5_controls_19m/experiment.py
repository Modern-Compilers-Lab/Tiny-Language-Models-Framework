"""Does renaming every variable (or half) cost the 19.1M StarCoder accuracy away from the names?

Appendix D.5 controls on the stored 19M models (plain, halfvar, highdiv x 3 seeds): next-token
accuracy at tokens that are not variable names, and two-way variable-misuse detection, each on
original code and after renaming. Scored with the D.5 entry points of the scoring library
(release_2026/other_models: `nonidentifier`, `misuse-detection`) with the paper's renaming
(--allow-seen-names). See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / "names"))
import legacy19m  # noqa: E402
import zakaria  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

ARMS = ["plain", "halfvar", "highdiv"]
SEEDS = [1337, 1338, 1339]
MEASURES = {"nonidentifier": "pilot_comp.json", "misuse-detection": "pilot_vm.json"}


def run(arm, seed, measure):
    args = ["experiment", measure, "--model", legacy19m.checkpoint(arm, seed), "--corpus",
            legacy19m.eval_corpus(), "--allow-seen-names", "--device", legacy19m.device(), "--run", "out"]
    args += ["--n", "40", "--limit", "8", "--threads", "4"] if profile.smoke() else ["--n", "2000"]
    out = zakaria.cli(*args, name=measure).folder / "out"
    zakaria.save_flat(f"{measure}.csv", out / "results" / MEASURES[measure], arm=arm, seed=seed)


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    for measure in MEASURES:
        try:
            table = results.read(f"{measure}.csv", which=which)
        except FileNotFoundError:
            continue
        table = table[table.value.apply(_is_number)].astype({"value": float})
        means = table.groupby(["metric", "arm"]).value.agg(["mean", "std", "count"]).reset_index()
        results.save(f"{measure}_seed_means.csv", means)
        print(means[means.metric.str.contains("rate|accuracy")].to_string())


def _is_number(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS, measure=list(MEASURES)), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=4, memory="24G"))
