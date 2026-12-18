"""Where does a renamed trace first go wrong? (ICLR Sec. 4.2: 91.2% / 93.7% at the name ending)

Each TinyTracer traces 5,120 renamed programs; for every failed trace, find the first token that
differs from the reference and ask whether a variable name should have ended there (previous
reference token a letter, expected token not a letter). See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

from codelab import cli, evaluate, legacy, profile, results

sys.path.insert(0, str(Path(__file__).parents[1] / "copy_heads"))
from aziz_tracers import SEEDS, TOKENIZER, load_tracer, test_programs  # noqa: E402

PCTS = [0.5, 1]
IMPLEMENTATIONS = ["reference", "legacy", "native"]
# reference: Aziz's failures_summary.csv (dry_framework_new/reference_results)
# legacy:    his eval_checkpoint.py + failure_analysis.py re-run
# native:    codelab.evaluate.trace_exact_match(definition="dry") + the rule below
DFN = "release_2026/dry_framework_new"
LETTERS = set("abcdefghijklmnopqrstuvwxyz")


def run(pct, seed, implementation):
    if implementation == "native":
        rows = native(pct, seed)
    else:
        folder = legacy.script_path(f"{DFN}/reference_results")
        if implementation == "legacy":
            if profile.smoke():
                print("smoke: the legacy path needs Aziz's checkpoints; skipped")
                return
            folder = run_original_scripts(pct, seed)
        d = pd.read_csv(Path(folder) / "failures_summary.csv")
        rows = d[(d.pct.astype(float) == float(pct)) & (d.seed == seed)]
    results.save("failures.csv", rows.assign(pct=pct, seed=seed, implementation=implementation))


def first_divergence(ref, gen):
    """Index of the first trace token where the generated tokens differ from the reference."""
    for i in range(max(len(ref), len(gen))):
        if i >= len(ref) or i >= len(gen) or ref[i] != gen[i]:
            return i
    return None


def native(pct, seed):
    model = load_tracer(pct, seed)
    rows = []
    for names in ("id", "ood"):
        programs = test_programs(pct, names)
        scores = evaluate.trace_exact_match(model, programs, definition="dry")
        analysed = name_end = 0
        for record, (_, item) in zip(programs, scores.per_item.iterrows()):
            if item.correct:
                continue
            ref = TOKENIZER.tokenize(record.target[len("#STEP\n"):])
            d = first_divergence(ref, item.generated.split(" ") if item.generated else [])
            if d is None:
                continue
            analysed += 1
            expected = ref[d] if d < len(ref) else "<END>"
            name_end += d > 0 and ref[d - 1] in LETTERS and expected not in LETTERS
        rows.append(dict(set=names.upper(), n=scores.n, failures=scores.n - scores.correct,
                         analysed=analysed, pct_name_end=100 * name_end / max(1, analysed)))
    return pd.DataFrame(rows)


def run_original_scripts(pct, seed):
    out = results.folder() / "legacy" / "out"
    legacy.run(f"{DFN}/03_evaluation/eval_checkpoint.py", [
        "--pct", f"{pct:g}", "--seed", seed, "--runs-dir", profile.path("aziz_checkpoints"),
        "--data-dir", profile.path("aziz_data"), "--out-dir", "../out/eval",
        "--num-test", 10240, "--start", 0, "--end", 5120], name="dfn")
    legacy.run(f"{DFN}/04_behavioral/failure_analysis.py", [
        "--csv", out / "eval" / f"eval_pct{pct:g}_seed{seed}.csv", "--out-dir", "../out/failures"],
        name="dfn")
    return out / "failures"


def summarize():
    d = results.read("failures.csv", which="smoke" if profile.smoke() else "latest")
    d = d[d["set"] == "OOD"]
    d["weighted"] = d.pct_name_end * d.analysed
    t = d.groupby(["implementation", "pct"]).agg(analysed=("analysed", "sum"),
                                                 weighted=("weighted", "sum"))
    t["name_end_pooled"] = t.weighted / t.analysed.clip(lower=1)
    t["name_end_per_seed"] = d.groupby(["implementation", "pct"]).pct_name_end.apply(
        lambda v: " / ".join(f"{x:.1f}" for x in v))
    results.save("sec42_failure_location.csv", t.drop(columns="weighted").reset_index())
    print(t)


if __name__ == "__main__":
    cli(run, grid=dict(pct=PCTS, seed=SEEDS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=1))
