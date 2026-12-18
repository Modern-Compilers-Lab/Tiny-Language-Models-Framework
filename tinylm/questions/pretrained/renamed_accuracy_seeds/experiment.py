"""Renamed-use accuracy,
halfvar - plain, at Qwen2.5-Coder-0.5B and StarCoder2-3B (LR 2e-5, 900M tokens, 3 seeds), per seed and pooled,
and 3B quartervar - plain. REBUILT FROM STORED OUTPUTS: the original analysis scripts run unchanged on the
stored per-occurrence / per-task files (see ../r3_stored.py and README.md). No model is run.

    $PY experiment.py --all              # 3 cells (one per analysis script), CPU, a few minutes
    $PY experiment.py --summarize        # paper_values.csv (the printed numbers), check_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import r3_stored as S  # noqa: E402
from tinylm import cli, results  # noqa: E402

AN = S.STORED + "/results/R3"
ANALYSES = {
    # name: (script, stored json the original run wrote)
    "q05lr2": ("r3v2_analyze", AN + "/cpt_v2/analysis/q05lr2.json"),          # 0.5B a=1: paper eval + R4 views
    "sc2lr2": ("r3s_analyze", AN + "/cpt_v2/analysis/sc2lr2.json"),            # 3B a=1 and a=.75, cross-scale
    "d7_quarter": ("r3q_analyze3", AN + "/forgetting/D7/D7_sc2_quarter_3seed.json"),   # 3B quartervar, 3 seeds
}


def run(experiment, source):
    analysis = experiment
    assert source == "stored"
    script, stored = ANALYSES[analysis]
    out = S.out_dir()
    with S.guarded():
        if analysis == "q05lr2":                       # = the __main__ block of r3v2_analyze.py
            m = S.load(script)
            P, V, Bn = m.primary(), m.views(), m.bench()
            rebuilt = {"primary": P, "views": V, "bench": Bn, "lr_rule": m.lr_rule(P, Bn)}
            (out / "q05lr2.md").write_text(m.md(P, V, Bn, rebuilt["lr_rule"]) + "\n")
        elif analysis == "sc2lr2":                     # = the __main__ block of r3s_analyze.py
            m = S.load(script)
            Pr = m.primary()
            V, raw, distx = m.views()
            Bn = m.bench()
            T = m.tolerance(Pr, V, Bn)
            X = m.cross_scale(V, raw, distx)
            txt, xrows = m.md(Pr, V, Bn, T, X)
            rebuilt = {"primary": Pr, "views": V, "bench": Bn, "tolerance": T, "cross_scale": xrows, "seed_x": m.SEED_X}
            (out / "sc2lr2.md").write_text(txt + "\n")
        else:                                          # r3q_analyze3.main() writes into R3M_OUT = this run folder
            m = S.load(script, env={"R3M_OUT": out})
            m.main()
            rebuilt = out / Path(stored).name
    S.record(analysis, rebuilt, stored)


def summarize():
    t = S.values()
    g = S.getter(t)
    rows = []

    def add(label, analysis, path, per_seed=None, n=None):
        v = S.triple(g, analysis, path) if path.endswith(("pooled", "-plain", "-base", "diff_0.5B_minus_3B")) else [g(analysis, path), None, None]
        ps = " ".join(f"{g(analysis, f'{per_seed}/{i}'):+.5f}" for i in range(3)) if per_seed else ""
        rows.append(dict(label=label, analysis=analysis, path=path, value=v[0], lo=v[1], hi=v[2], per_seed=ps))

    # 0.5B (q05lr2): paper evaluation (primary) and R4 natural token-matched view, a=1
    add("0.5B halfvar-plain rand N8 (paper eval)", "q05lr2", "primary/N8/d_lr2e-5/pooled", "primary/N8/d_lr2e-5/per_seed")
    add("0.5B halfvar-plain orig N0 (paper eval)", "q05lr2", "primary/N0/d_lr2e-5/pooled", "primary/N0/d_lr2e-5/per_seed")
    add("0.5B halfvar-plain nat_tm N8 (R4 view)", "q05lr2", "views/nat_tm_N8/d_lr2e-5/pooled", "views/nat_tm_N8/d_lr2e-5/per_seed")
    add("0.5B halfvar-plain nat N8 (R4 view)", "q05lr2", "views/nat_N8/d_lr2e-5/pooled", "views/nat_N8/d_lr2e-5/per_seed")
    add("0.5B paper eval occurrences", "q05lr2", "primary/n_occ")
    add("0.5B paper eval functions", "q05lr2", "primary/n_functions")
    # 3B (sc2lr2), a=1 ("ref")
    add("3B halfvar-plain rand N8 (paper eval)", "sc2lr2", "primary/N8/ref/halfvar-plain/pooled", "primary/N8/ref/halfvar-plain/per_seed")
    add("3B halfvar-plain orig N0 (paper eval)", "sc2lr2", "primary/N0/ref/halfvar-plain/pooled", "primary/N0/ref/halfvar-plain/per_seed")
    add("3B halfvar-plain nat_tm N8 (R4 view)", "sc2lr2", "views/nat_tm_N8/ref/halfvar-plain/pooled", "views/nat_tm_N8/ref/halfvar-plain/per_seed")
    add("3B halfvar-plain rand N8 (R4 view)", "sc2lr2", "views/rand_N8/ref/halfvar-plain/pooled", "views/rand_N8/ref/halfvar-plain/per_seed")
    add("3B paper eval occurrences", "sc2lr2", "primary/n_occ")
    add("3B paper eval functions", "sc2lr2", "primary/n_functions")
    add("0.5B-3B rand N8 (paper eval)", "sc2lr2", "cross_scale/0/diff_0.5B_minus_3B")
    add("0.5B-3B nat_tm N8 (R4 view)", "sc2lr2", "cross_scale/2/diff_0.5B_minus_3B")
    # 3B cost on unrenamed MBPP (Section 7) and the a=.75 tolerance (Amendment 4), same analysis
    add("3B halfvar-plain MBPP full a=1", "sc2lr2", "bench/mbpp/full/ref/halfvar-plain/pooled", "bench/mbpp/full/ref/halfvar-plain/per_seed")
    add("3B halfvar-plain MBPP full a=.75", "sc2lr2", "bench/mbpp/full/int/halfvar-plain/pooled", "bench/mbpp/full/int/halfvar-plain/per_seed")
    tol = t[(t.analysis == "sc2lr2") & t.path.str.match(r"tolerance/int_(plain|halfvar)_\d+/pass$")]
    rows.append(dict(label="3B a=.75 runs passing the tolerance", analysis="sc2lr2", path="tolerance/int_*_*/pass",
                     value=float(tol.value.astype(float).sum())))
    rows.append(dict(label="3B a=.75 runs", analysis="sc2lr2", path="tolerance/int_*_*/pass", value=float(len(tol))))
    mb = [g("sc2lr2", f"tolerance/int_halfvar_{s}/mbpp") for s in ("1337", "1338", "1339")]
    rows.append(dict(label="3B a=.75 halfvar runs failing MBPP (< -.05 vs base)", analysis="sc2lr2", path="tolerance/int_halfvar_*/mbpp",
                     value=float(sum(v < -0.05 for v in mb)), per_seed=" ".join(f"{v:+.5f}" for v in mb)))
    # 3B quartervar (D7)
    add("3B quartervar-plain rand N8 (R4 view)", "d7_quarter", "views/rand_N8/quarter-plain", "views/rand_N8/quarter-plain per_seed")
    add("3B quartervar-plain MBPP full", "d7_quarter", "bench/mbpp/full/quarter-plain", "bench/mbpp/full/quarter-plain per_seed")
    results.save("paper_values.csv", pd.DataFrame(rows))
    chk = results.read("check_against_stored.csv")
    results.save("check_summary.csv", chk)
    print(pd.DataFrame(rows).to_string())
    print(chk[["analysis", "numeric", "numeric_equal", "differing", "only_in_stored", "max_abs_diff"]].to_string())


if __name__ == "__main__":
    cli(run, grid=dict(experiment=list(ANALYSES), source=["stored"]), summarize=summarize,
        renamed={"analysis": "experiment"},
        resources=dict(gpus=0, hours=1, cpus=4, memory="16G"))
