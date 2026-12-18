"""The cost of continued pretraining, and a recipe (the 0.5B forgetting range and the 3B a=1 / a=.75
numbers come from ../benchmarks_05b and ../renamed_accuracy_seeds): 0.5B recipes against forgetting (23 recipes,
interpolation a=.75 with 3 seeds, KL), the 3B renaming cost (a=.5, first-mention masking, behaviour of completions,
quartervar, tag, quartervar + a=.75). REBUILT FROM STORED OUTPUTS: the original analysis scripts run unchanged
(as __main__, writes redirected into the run folder) on the stored per-occurrence, per-task and per-token files
(see ../r3_stored.py and README.md). No model is run; nothing is re-scored.

    $PY experiment.py --all              # 8 cells, CPU, about 10 minutes in all
    $PY experiment.py --summarize        # paper_values.csv, check_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import r3_stored as S  # noqa: E402
from tinylm import cli, results  # noqa: E402

F = S.STORED + "/results/R3/forgetting"
A = S.STORED + "/results/R3/cpt_v2/analysis"
# cell -> [(script, argv, analysis name, stored json)], run in this order in one process
ANALYSES = {
    "phase2_final": [("r3f_analyze2", ["phase2_final"], "phase2_final", F + "/phase2_final.json")],      # 23 recipes, 0.5B, seed 1337
    "final3_a75": [("r3f_final3", ["final3_interp_a75"], "final3_a75", F + "/final3_interp_a75.json")],  # 0.5B a=.75, 3 seeds
    "sc2lr2_a50": [("r3s_analyze_a50", [], "sc2lr2_a50", A + "/sc2lr2_a50.json")],                    # 3B a=.5 (labels 'int' = a=.5)
    "d6_mask": [("r3m_analyze3", [], "d6_mask", F + "/D6/D6_sc2_3seed.json"),                         # 3B first-mention masking
                ("r3m_extra", ["sc2_3seed"], "d6_mask_extra", F + "/D6/D6_sc2_3seed_extra.json")],    # + behaviour (stubs, new locals)
    "d5": [("r3s_d5", [], "d5", F + "/D5/D5.json"),                                                    # 3B: anatomy of the MBPP cost
           ("r3s_d5b", [], "d5b", F + "/D5/D5b.json")],                                                # lost tasks bind a new local
    "d7_quarter": [("r3q_analyze3", [], "d7_quarter", F + "/D7/D7_sc2_quarter_3seed.json"),          # 3B quartervar, 3 seeds
                   ("r3q_extra3", ["sc2_3seed"], "d7_quarter_extra", F + "/D7/D7_sc2_quarter_3seed_extra.json")],
    "d7_tag": [("r3q_analyze", [], "d7_tag", F + "/D7/D7_sc2.json")],                                  # 3B seed 1337 incl. halfvar-tag
    "d8_quarter_a75": [("r3q_analyze_a75", [], "d8_quarter_a75", F + "/D8/D8_sc2_quarter_a75.json")],  # quartervar + a=.75
}


def run(experiment, source):
    analysis = experiment
    assert source == "stored"
    out = S.out_dir()
    for script, argv, name, stored in ANALYSES[analysis]:
        with S.guarded():
            S.run_main(script, argv, env={"R3M_OUT": out})
        S.record(name, out / Path(stored).name, stored)


def summarize():
    t = S.values()
    g = S.getter(t)
    rows = []

    def add(label, analysis, path, value=None, per_seed=None, lo=None, hi=None):
        if value is None:
            try:
                value, lo, hi = S.triple(g, analysis, path)
            except KeyError:
                value = g(analysis, path)
        ps = " ".join(f"{g(analysis, f'{per_seed}/{i}'):+.5f}" for i in range(3)) if per_seed else ""
        rows.append(dict(label=label, analysis=analysis, path=path, value=value, lo=lo, hi=hi, per_seed=ps))

    # ---- 0.5B, 23 recipes (phase2_final, r3f_analyze2)
    rec = sorted({p.split("/")[1] for p in t[t.analysis == "phase2_final"].path if p.startswith("recipes/")})
    add("0.5B number of recipes", "phase2_final", "invariance/n_all")
    for v in ("rand_N8", "nat_tm_N8"):
        add(f"0.5B 23 recipes halfvar-plain {v} min", "phase2_final", f"invariance/all/{v}/0")
        add(f"0.5B 23 recipes halfvar-plain {v} max", "phase2_final", f"invariance/all/{v}/2")
        add(f"0.5B recipes with CI above 0, {v}", "phase2_final", f"invariance/n_ci_excl_0/{v}")
    add("0.5B KL lambda 1.0 passes (1 = pass)", "phase2_final", "recipes/[P2] KL lambda 1.0/pass")
    add("0.5B recipes listed", "phase2_final", "", value=float(len(rec)))
    # ---- 0.5B interpolation a=.75, 3 seeds (final3_a75, r3f_final3)
    tol = t[(t.analysis == "final3_a75") & t.path.str.match(r"tolerance/int_(plain|halfvar)_\d+/pass")]
    add("0.5B a=.75 plain+halfvar runs passing", "final3_a75", "tolerance/int_{plain,halfvar}_*/pass",
        value=float(tol.value.astype(float).sum()))
    add("0.5B a=.75 plain+halfvar runs", "final3_a75", "tolerance/int_{plain,halfvar}_*/pass", value=float(len(tol)))
    for v in ("rand_N8", "nat_tm_N8", "orig_N0"):
        add(f"0.5B a=.75 halfvar-plain {v}", "final3_a75", f"idrep/{v}/int/halfvar-plain/pooled", per_seed=f"idrep/{v}/int/halfvar-plain/per_seed")
    for b in ("humaneval", "mbpp"):
        add(f"0.5B a=.75 halfvar-plain {b} full", "final3_a75", f"bench/{b}/full/int/halfvar-plain/pooled")
    # ---- 3B a=.5 (sc2lr2_a50: 'int' = a=.5)
    tol = t[(t.analysis == "sc2lr2_a50") & t.path.str.match(r"tolerance/int_(plain|halfvar)_\d+/pass$")]
    add("3B a=.5 runs passing", "sc2lr2_a50", "tolerance/int_*_*/pass", value=float(tol.value.astype(float).sum()))
    add("3B a=.5 runs", "sc2lr2_a50", "tolerance/int_*_*/pass", value=float(len(tol)))
    add("3B a=.5 halfvar-plain rand N8 (R4 view)", "sc2lr2_a50", "views/rand_N8/int/halfvar-plain/pooled", per_seed="views/rand_N8/int/halfvar-plain/per_seed")
    add("3B a=.5 halfvar-plain nat_tm N8 (R4 view)", "sc2lr2_a50", "views/nat_tm_N8/int/halfvar-plain/pooled")
    add("3B a=.5 halfvar-plain MBPP full", "sc2lr2_a50", "bench/mbpp/full/int/halfvar-plain/pooled")
    # ---- 3B masking and behaviour
    add("3B mask-plain rand N8 (R4 view)", "d6_mask", "views/rand_N8/mask-plain", per_seed="views/rand_N8/mask-plain per_seed")
    add("3B mask-plain MBPP full", "d6_mask", "bench/mbpp/full/mask-plain", per_seed="bench/mbpp/full/mask-plain per_seed")
    add("3B halfvar-plain MBPP full (D6 denominators)", "d6_mask", "bench/mbpp/full/halfvar-plain")
    for arm in ("plain", "halfvar", "mask"):
        add(f"3B {arm} MBPP completions binding no new local, % (mean of seeds)", "d6_mask_extra", f"{arm}_mean/nonew")
        add(f"3B {arm} MBPP stub completions, % (mean of seeds)", "d6_mask_extra", f"{arm}_mean/stub")
    st = [g("d6_mask_extra", f"('plain', '{s}')/stub") for s in ("1337", "1338", "1339")]
    add("3B plain stub %, seed min", "d6_mask_extra", "('plain', *)/stub", value=min(st))
    add("3B plain stub %, seed max", "d6_mask_extra", "('plain', *)/stub", value=max(st))
    for k in ("with", "without"):
        add(f"3B halfvar-plain MBPP full, reference {k} a new local", "d5b", f"by_ref_locals/sc2 a=1/{k}/1")
        add(f"3B tasks whose reference binds {k} a new local", "d5b", f"by_ref_locals/sc2 a=1/{k}/0")
    hm, mm = g("d6_mask", "bench/mbpp/full/halfvar-plain/0"), g("d6_mask", "bench/mbpp/full/mask-plain/0")
    add("3B share of the MBPP cost removed by masking (1 - mask/halfvar)", "d6_mask", "bench/mbpp/full/{mask,halfvar}-plain/0", value=1 - mm / hm)
    # ---- 3B quartervar, tag, quartervar a=.75
    add("3B quartervar-plain rand N8 (R4 view)", "d7_quarter", "views/rand_N8/quarter-plain", per_seed="views/rand_N8/quarter-plain per_seed")
    add("3B quartervar-plain nat_tm N8 (R4 view)", "d7_quarter", "views/nat_tm_N8/quarter-plain")
    add("3B halfvar-plain nat_tm N8 (R4 view, D7 denominators)", "d7_quarter", "views/nat_tm_N8/halfvar-plain")
    add("3B quartervar-plain MBPP full", "d7_quarter", "bench/mbpp/full/quarter-plain", per_seed="bench/mbpp/full/quarter-plain per_seed")
    add("3B quartervar-base MBPP full", "d7_quarter", "bench/mbpp/full/quarter-base")
    add("3B plain-base MBPP full", "d7_quarter", "bench/mbpp/full/plain-base")
    for arm, k in (("quartervar", "quarter-base"), ("plain", "plain-base")):     # printed as a loss (positive)
        v, lo, hi = S.triple(g, "d7_quarter", f"bench/mbpp/full/{k}")
        add(f"3B {arm} loss vs base MBPP full (base - model)", "d7_quarter", f"-bench/mbpp/full/{k}", value=-v, lo=-hi, hi=-lo)
    for arm in ("plain", "halfvar", "quarter"):
        add(f"3B {arm} MBPP stub completions, % (D7 mean of seeds)", "d7_quarter_extra", f"{arm}_mean/stub")
    add("3B H-fail task-seed pairs (plain passes, halfvar fails)", "d7_quarter_extra", "hfail_all_quarter/n")
    add("3B quartervar pass % on H-fail pairs", "d7_quarter_extra", "hfail_all_quarter/pass")
    add("3B quartervar / halfvar rand N8 ratio", "d7_quarter", "views/rand_N8/quarter-plain/0",
        value=g("d7_quarter", "views/rand_N8/quarter-plain/0") / g("d7_quarter", "views/rand_N8/halfvar-plain/0"))
    add("3B tag-plain rand N8 (seed 1337)", "d7_tag", "views/rand_N8/tag-plain")
    add("3B tag-plain MBPP full (seed 1337)", "d7_tag", "bench/mbpp/full/tag-plain")
    tol = t[(t.analysis == "d8_quarter_a75") & t.path.str.match(r"tolerance/sc2lr2q_quartervar_s\d+_a75/within$")]
    add("3B quartervar a=.75 runs within tolerance", "d8_quarter_a75", "tolerance/sc2lr2q_quartervar_s*_a75/within", value=float(tol.value.astype(float).sum()))
    add("3B quartervar a=.75 HE full - base, s1337", "d8_quarter_a75", "tolerance/sc2lr2q_quartervar_s1337_a75/he_full_minus_base")
    add("3B quartervar-plain a=.75 MBPP full", "d8_quarter_a75", "bench/mbpp/full/quarter-plain")
    add("3B quartervar-plain a=.75 rand N8 (R4 view)", "d8_quarter_a75", "views/rand_N8/quarter-plain")
    results.save("paper_values.csv", pd.DataFrame(rows))
    results.save("check_summary.csv", results.read("check_by_section.csv"))
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(experiment=list(ANALYSES), source=["stored"]), summarize=summarize,
        renamed={"analysis": "experiment"},
        resources=dict(gpus=0, hours=1, cpus=4, memory="16G"))
