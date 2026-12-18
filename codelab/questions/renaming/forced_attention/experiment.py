"""Does pointing three copy heads at the earlier delimiter repair name-ending failures? (ICLR Tables 5, 5b)

For each TinyTracer at 0.5% and 1% diversity and each of three probe sets: force the top-3 copy
heads onto the delimiters after the same name (matching), after other names (different), or
force 3 random same-layer heads (random); count repaired failures, per probe. See README.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from codelab import cli, legacy, profile, results
from codelab.interp.methods.copy_score import copy_score, copy_scores
from codelab.interp.methods.forced_attention import forced_attention
from codelab.interp.positions import split_by_group

sys.path.insert(0, str(Path(__file__).parents[1] / "copy_heads"))
from aziz_tracers import SEEDS, failure_probes, load_tracer, test_programs  # noqa: E402

PCTS = [0.5, 1]
IMPLEMENTATIONS = ["reference", "legacy", "native"]
# reference: Aziz's outputs (Table 5: dry_framework_new/reference_results/force_all.csv;
#            Table 5b: his followup_T1 per-probe CSVs, asset aziz_t1t2)
# legacy:    his force_heads.py and followup_t1_probe_overlap.py re-run
# native:    codelab.interp.methods.forced_attention on the same checkpoints
K, N_RANDOM, SPLIT_SEED = 3, 5, 0
DFN = "release_2026/dry_framework_new"
CONDITIONS = {"copy_this": "matching", "copy_other": "different", "copy_this_sub": "matching_sub",
              "random_this": "random"}
PROBE_COLUMNS = ["probe_seed", "has_other", "fail", "repaired_matching", "repaired_different",
                 "repaired_random_any", "att_match_mean", "att_other_mean"]


def run(pct, seed, implementation):
    if implementation == "native":
        table5, probes = native(pct, seed)
    elif implementation == "reference":
        table5 = read_force_summary(legacy.script_path(f"{DFN}/reference_results/force_all.csv"), pct, seed)
        probes = read_t1_probes(profile.path("aziz_t1t2") / "followup_T1", pct, seed)
    else:
        if profile.smoke():
            print("smoke: the legacy path needs Aziz's checkpoints; skipped")
            return
        table5, probes = run_original_scripts(pct, seed)
    tag = dict(pct=pct, seed=seed, implementation=implementation)
    results.save("table5.csv", table5.assign(**tag))
    results.save("probes.csv.gz", probes[PROBE_COLUMNS].assign(**tag))


def native(pct, seed):
    model = load_tracer(pct, seed)
    rows, per_probe = [], []
    id_programs, ood_programs = test_programs(0.5, "id"), test_programs(0.5, "ood")
    for probe_seed in SEEDS:                       # every model is scored on all three sets
        ood, _ = failure_probes(load_tracer(0.5, probe_seed), id_programs, ood_programs,
                                n=32 if profile.smoke() else 2048)
        ranking = list(zip(*[copy_score(model, ood, seed=SPLIT_SEED)[c] for c in ("layer", "head")]))
        _, half_b = split_by_group(ood, SPLIT_SEED)
        summary, pp = forced_attention(model, half_b, ranking, ks=[K], n_random=N_RANDOM)
        summary["condition"] = summary.condition.map(CONDITIONS)
        rows.append(summary.rename(columns={"n_repaired": "n_rescued"}).assign(probe_seed=probe_seed))
        fail = pp.base != pp.answer
        att = copy_scores(model, half_b)                         # (probes, layers, heads)
        att_other = copy_scores(model, half_b, keys="other_keys")
        top = ranking[:K]
        per_probe.append(pd.DataFrame(dict(
            probe_seed=probe_seed, has_other=pp[f"copy_other_k{K}"] >= 0, fail=fail,
            repaired_matching=fail & (pp[f"copy_this_k{K}"] == pp.answer),
            repaired_different=fail & (pp[f"copy_other_k{K}"] == pp.answer),
            repaired_random_any=fail & np.any([pp[c] == pp.answer for c in pp.columns
                                                if c.startswith(f"random_this_k{K}_")], axis=0),
            att_match_mean=np.mean([att[:, l, h] for l, h in top], axis=0),
            att_other_mean=np.mean([att_other[:, l, h] for l, h in top], axis=0))))
    table5 = pd.concat(rows)[["probe_seed", "condition", "draw", "heads", "n_fail", "n_rescued"]]
    return table5, pd.concat(per_probe)


def run_original_scripts(pct, seed):
    """force_heads.py (Table 5) and followup_t1_probe_overlap.py (Table 5b), unchanged."""
    out = results.folder() / "legacy" / "out"
    common = ["--pct", f"{pct:g}", "--seed", seed, "--probe-dir", profile.path("aziz_copy_probes"),
              "--probe-seeds", *SEEDS, "--n-probes", 2048]
    copy_dir = profile.path("aziz_t1t2") / "3seeds_copy_results"
    legacy.run(f"{DFN}/05_xai/force_heads.py", common + [
        "--runs-dir", profile.path("aziz_checkpoints"), "--copy-dir", copy_dir, "--max-k", 15,
        "--n-rand", N_RANDOM, "--out-dir", "../out/force"], name="dfn")
    legacy.run(profile.path("aziz_t1t2") / "followup_t1_probe_overlap.py", common + [
        "--train-dir", profile.path("aziz_checkpoints"), "--copy-dir", copy_dir,
        "--force-dir", out / "force", "--out-dir", "../out/t1"], name="t1")
    return (read_force_summary(out / "force" / f"force_pct{pct:g}_seed{seed}_summary.csv", pct, seed),
            read_t1_probes(out / "t1", pct, seed))


def read_force_summary(path, pct, seed):
    d = pd.read_csv(path)
    d = d[(d.model_pct.astype(float) == float(pct)) & (d.model_seed == seed) & (d.k == K)]
    d = d.assign(condition=d.condition.map(CONDITIONS))
    return d[["probe_seed", "condition", "draw", "heads", "n_fail", "n_rescued"]].reset_index(drop=True)


def read_t1_probes(folder, pct, seed):
    d = pd.read_csv(Path(folder) / f"t1_pct{pct:g}_seed{seed}_probes.csv")
    return d.rename(columns={"att_other_all_mean": "att_other_mean"})


# ------------------------------------------------------------------ tables
def table5_rows(t):
    """Table 5: one row per model, counts pooled over the three probe sets."""
    rows = []
    for (impl, pct, seed), g in t.groupby(["implementation", "pct", "seed"]):
        c = {name: part for name, part in g.groupby("condition")}
        rows.append(dict(implementation=impl, pct=pct, seed=seed,
                         heads=" | ".join(c["matching"].sort_values("probe_seed").heads),
                         failures=c["matching"].n_fail.sum(), matching=c["matching"].n_rescued.sum(),
                         matching_rate=c["matching"].n_rescued.sum() / c["matching"].n_fail.sum(),
                         different=c["different"].n_rescued.sum(),
                         matching_same_probes=c["matching_sub"].n_rescued.sum()
                         if "matching_sub" in c else None,
                         different_probes=c["different"].n_fail.sum(),
                         different_rate=c["different"].n_rescued.sum() / c["different"].n_fail.sum(),
                         random=c["random"].n_rescued.sum(), random_trials=c["random"].n_fail.sum(),
                         random_rate=c["random"].n_rescued.sum() / c["random"].n_fail.sum()))
    return pd.DataFrame(rows)


def overlap_rows(p):
    """Table 5b: on failed probes where another name occurs earlier."""
    rows = []
    p = p[p.fail.astype(bool) & p.has_other.astype(bool)]
    for keys, g in list(p.groupby(["implementation", "pct", "seed"])) + \
            [((i, q, "all"), g) for (i, q), g in p.groupby(["implementation", "pct"])]:
        a, b = g.repaired_matching.astype(bool), g.repaired_different.astype(bool)
        rows.append(dict(zip(["implementation", "pct", "seed"], keys), probes=len(g),
                         matching=int(a.sum()), different=int(b.sum()), both=int((a & b).sum()),
                         both_over_different=(a & b).sum() / max(1, b.sum()),
                         both_over_matching=(a & b).sum() / max(1, a.sum())))
    return pd.DataFrame(rows)


def attention_rows(p, by=("implementation", "pct")):
    """Attention before intervention by repair group (text after Table 5b): pooled over seeds,
    or per model with by=(..., "seed") ("higher in three models, lower in three")."""
    p = p[p.fail.astype(bool) & p.has_other.astype(bool)].copy()
    a, b = p.repaired_matching.astype(bool), p.repaired_different.astype(bool)
    p["group"] = np.select([a & b, a, b], ["both", "matching only", "different only"], "neither")
    p["repaired"] = np.where(a, "repaired", "not repaired")
    t = p.groupby([*by, "group"])[["att_match_mean", "att_other_mean"]].agg(["mean", "size"])
    t.columns = ["_".join(c) for c in t.columns]
    if "seed" in by:
        t = p.groupby([*by, "repaired"]).att_match_mean.mean().unstack()
        t = t.reindex(columns=["not repaired", "repaired"])     # a small run may have one group only
        t["repaired_minus_not"] = t["repaired"] - t["not repaired"]
    return t.reset_index()


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    t5 = table5_rows(results.read("table5.csv", which=which))
    results.save("table5_forced_attention.csv", t5)
    results.save("table5_mean_over_seeds.csv", t5.groupby(["implementation", "pct"])[
        ["matching_rate", "different_rate", "random_rate"]].mean().reset_index())
    probes = results.read("probes.csv.gz", which=which)
    results.save("table5b_overlap.csv", overlap_rows(probes))
    results.save("attention_groups.csv", attention_rows(probes))
    results.save("attention_per_model.csv", attention_rows(probes, ("implementation", "pct", "seed")))
    print(t5.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(pct=PCTS, seed=SEEDS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=1))
