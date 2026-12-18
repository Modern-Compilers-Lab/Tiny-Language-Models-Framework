"""Do the copy heads matter for complete traces, not just one token? (ICLR Table 5c)

Each TinyTracer at 0.5% and 1% diversity traces 5,120 held-out renamed programs by greedy
decoding under five conditions: none, the 3 copy heads ablated, 3 random heads ablated, and two
oracle forced-attention conditions. Exact match of the complete trace. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

from codelab import cli, legacy, profile, results
from codelab.data import tinypy
from codelab.data.tinypy import legacy as generators

sys.path.insert(0, str(Path(__file__).parents[1] / "copy_heads"))
from aziz_tracers import EVAL_POOL, SEEDS, load_tracer  # noqa: E402

PCTS = [0.5, 1]
IMPLEMENTATIONS = ["reference", "legacy", "native"]
# reference: Aziz's per-program CSVs of follow-up task T2 (asset aziz_t1t2, followup_T2/)
# legacy:    his followup_t2_trace_interventions.py re-run
# native:    codelab.interp.methods.trace_interventions
CONDITIONS = ["none", "ablate_selected", "ablate_random_d0", "ablate_random_d1",
              "ablate_random_d2", "forced_match", "forced_on_error"]
ROWS = (5120, 10240)   # the held-out half of the pool: never used to select heads
COPY_SUMMARY = "release_2026/dry_framework_new/reference_results/copy_summary_all.csv"


def run(pct, seed, implementation):
    if implementation == "reference":
        folder = profile.path("aziz_t1t2") / "followup_T2"
        traces = pd.concat(pd.read_csv(folder / f"t2_pct{pct:g}_seed{seed}_{c}.csv")
                           for c in CONDITIONS)
    elif implementation == "legacy":
        if profile.smoke():
            print("smoke: the legacy path needs Aziz's checkpoints; skipped")
            return
        traces = run_original_script(pct, seed)
    else:
        traces = native(pct, seed)
    results.save("traces.csv.gz", traces.assign(pct=pct, seed=seed, implementation=implementation))


def native(pct, seed):
    from codelab.interp.methods.trace_interventions import (load_programs, selected_heads,
                                                            trace_interventions)
    seed_, size, _ = EVAL_POOL
    start, end = (4, 8) if profile.smoke() else ROWS
    pool = generators.generate_skeleton(8 if profile.smoke() else size, seed=seed_, kind="ood",
                                        num_processes=2 if profile.smoke() else 64)
    pool_file = results.folder() / "pool_ood.txt"          # Aziz's 10240_snippets_test_OOD.txt
    pool_file.write_text("".join(tinypy.to_texts(pool)))
    heads = ([(0, 0), (1, 1), (1, 2)] if profile.smoke() else
             selected_heads(legacy.script_path(COPY_SUMMARY), f"{pct:g}", str(seed)))
    table = trace_interventions(load_tracer(pct, seed), load_programs(pool_file, start=start, end=end),
                                heads, CONDITIONS, model_pct=f"{pct:g}", model_seed=str(seed))
    pool_file.unlink()
    return table


def run_original_script(pct, seed):
    script = profile.path("aziz_t1t2") / "followup_t2_trace_interventions.py"
    for condition in CONDITIONS:
        name, draw = (condition[:-3], ["--draw", condition[-1]]) if "random" in condition else (condition, [])
        legacy.run(script, ["--pct", f"{pct:g}", "--seed", seed, "--condition", name, *draw,
                            "--train-dir", profile.path("aziz_checkpoints"),
                            "--data-dir", profile.path("aziz_data"),
                            "--copy-summary", legacy.script_path(COPY_SUMMARY),
                            "--out-dir", "out"], name="t2")
    out = results.folder() / "legacy" / "t2" / "out"
    return pd.concat(pd.read_csv(out / f"t2_pct{pct:g}_seed{seed}_{c}.csv") for c in CONDITIONS)


def per_model(d):
    """Against the unmodified model (none): exact, repaired (wrong -> right), broken (right -> wrong)."""
    rows = []
    for (impl, pct, seed), g in d.groupby(["implementation", "pct", "seed"]):
        base = g[g.condition == "none"].set_index("idx").correct.astype(bool)
        for condition, c in g.groupby("condition"):
            now = c.set_index("idx").correct.astype(bool).reindex(base.index)
            rows.append(dict(implementation=impl, pct=pct, seed=seed, condition=condition,
                             n=len(c), exact=now.mean(), wrong_before=int((~base).sum()),
                             repaired=int((~base & now).sum()), correct_before=int(base.sum()),
                             broken=int((base & ~now).sum()),
                             broken_rate=(base & ~now).sum() / max(1, base.sum()),
                             forced_per_program=c.n_forced.mean(),
                             forced_per_failed=c[~base.reindex(c.idx).values].n_forced.mean()))
    return pd.DataFrame(rows)


def per_level(m):
    """Table 5c: accuracy = mean over seeds; repaired / broken = counts summed over seeds."""
    m = m.copy()
    m["condition"] = m.condition.where(~m.condition.str.startswith("ablate_random"), "ablate_random")
    g = m.groupby(["implementation", "pct", "condition"])
    t = g[["exact"]].mean()
    for col in ("repaired", "wrong_before", "broken", "correct_before"):
        # the three random draws: mean of the draws' counts, as Aziz's "mean of 3 draws" row
        t[col] = g[col].sum() / g.size() * g.seed.nunique()
    t["repaired_rate"] = t.repaired / t.wrong_before
    t["broken_rate"] = t.broken / t.correct_before
    return t.reset_index()


def summarize():
    traces = results.read("traces.csv.gz", which="smoke" if profile.smoke() else "latest")
    models = per_model(traces)
    results.save("table5c_per_model.csv", models)
    level = per_level(models)
    results.save("table5c.csv", level)
    print(level.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(pct=PCTS, seed=SEEDS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=3))
