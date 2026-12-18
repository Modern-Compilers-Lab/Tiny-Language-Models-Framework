"""Error classes of pretrained code models under renaming: base-model error classes,
later-token rise, natvar, other baselines.

REBUILT FROM STORED OUTPUTS: this question does not run any model. It reads the stored per-occurrence scorer
outputs (R1 rounds 3, 6, 7: v_<model>.npz/.json written by code/r1r2_views.py through r1r3_views.py / r1r6_views_sc2.py /
r1r7_views.py, float32, R4 views at N=8) and recomputes the class rates, seed means, differences and function-bootstrap
intervals with the original helpers (code/r1r2_lib.py, imported in place) and the logic of code/r1r3_choice_by_arm.py,
r1r6_sc2_choice.py and r1r7_choice_baselines.py (ported here; those scripts write into results/R1 and cannot be run as is).
See README.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tinylm import cli, profile, results

SEEDS = [1337, 1338, 1339]
VIEWS = ["rand", "nat_tm"]
B = 2000                                     # function bootstrap, rng 0 (r1r2_lib.boot_stat)
# family -> (arms, model-name pattern, base model, raw folders relative to work / pretrained_results)
FAMILIES = {
    "qwen05": dict(arms=["plain", "halfvar", "natvar", "c2anon", "c3top1", "c4pair"], pattern="cpt2_{arm}_s{seed}",
                   base="qwen05", raw=("work", "r1r3/raw"),
                   desc="Qwen2.5-Coder-0.5B continued pretraining, LR 2e-5, 900M tokens"),
    "sc2_3b": dict(arms=["plain", "halfvar"], pattern="sc2lr2_{arm}_s{seed}", base="sc2_3b", raw=("work", "r1r6/raw"),
                   desc="StarCoder2-3B continued pretraining, LR 2e-5, 900M tokens"),
}
# grouped classes as r1r3_choice_by_arm.GRP, plus the explanation classes themselves (fine split)
GROUPS = {"choice": ["CHOICE", "REVERT"], "copy": ["LATER", "OUTSIDE", "TGT_ALT"], "other": ["LEAVE"], "unk": ["UNK"]}
FINE = ["CHOICE", "REVERT", "LATER", "OUTSIDE", "TGT_ALT", "LEAVE", "UNK"]
CLASSES = list(GROUPS) + ["total"] + ["fine_" + c.lower() for c in FINE]   # fine_later = later-token errors


def _lib():
    sys.path.insert(0, str(profile.path("pretrained_code")))
    import r1r2_lib as L
    return L


def _contrasts(arms):
    out = [(a, "plain") for a in arms if a != "plain"]
    if "natvar" in arms:
        out.append(("natvar", "halfvar"))
    out += [(a, "halfvar") for a in arms if a.startswith("c")]
    return out


def run(family, source):
    assert source == "stored", "only stored outputs are rebuilt here (re-scoring needs a GPU; see README)"
    F = FAMILIES[family]
    L = _lib()
    L.RAW2 = str(profile.path(F["raw"][0]) / F["raw"][1])
    arms = F["arms"]
    S, NA = len(SEEDS), len(arms)
    names = [F["pattern"].format(arm=a, seed=s) for a in arms for s in SEEDS] + [F["base"]]
    Z = {n: L.load(n) for n in names}
    passes = [("orig", 0)] + [(v, 8) for v in VIEWS]
    keys = L.shared_keys(Z.values(), passes)
    fid = np.array([k[0] for k in keys])
    n, M, nv, nk = len(keys), len(names), len(VIEWS), len(CLASSES)
    CL = L.ECL[1:]
    code = {c: CL.index(c) + 1 for c in FINE}
    T = np.zeros((n, M, nv, nk)); A0 = np.zeros((n, M)); AR = np.zeros((n, M, nv))
    for mi, nm in enumerate(names):
        z = Z[nm]
        _, R = L.aligned(z, passes, keys=keys)
        ok0 = z["ok_all"][R[("orig", 0)]] == 1
        A0[:, mi] = ok0
        for vi, v in enumerate(VIEWS):
            e = z["ecl"][R[(v, 8)]]
            AR[:, mi, vi] = e == 0
            for ki, k in enumerate(CLASSES):
                if k in GROUPS:
                    T[:, mi, vi, ki] = ok0 & np.isin(e, [code[c] for c in GROUPS[k]])
                elif k == "total":
                    T[:, mi, vi, ki] = ok0 & (e != 0)
                else:
                    T[:, mi, vi, ki] = ok0 & (e == code[k[5:].upper()])
    PF = L.per_function(fid, np.concatenate([T.reshape(n, -1), A0, AR.reshape(n, -1), np.ones((n, 1))], 1))
    nT = M * nv * nk
    pairs = _contrasts(arms)
    ai = {a: i for i, a in enumerate(arms)}
    tot, cho = CLASSES.index("total"), CLASSES.index("choice")

    def stats(v):
        r = v[:nT].reshape(M, nv, nk) / v[-1] * 1000
        a0 = v[nT:nT + M] / v[-1]
        ar = v[nT + M:-1].reshape(M, nv) / v[-1]
        ra = r[:NA * S].reshape(NA, S, nv, nk)
        pooled = ra.mean(1)
        dps = np.stack([ra[ai[x]] - ra[ai[y]] for x, y in pairs])           # pair, seed, view, class
        dpool = np.stack([pooled[ai[x]] - pooled[ai[y]] for x, y in pairs])   # pair, view, class
        rel = dpool / np.stack([pooled[ai[y]] for _, y in pairs]) * 100
        share = r[:, :, cho] / r[:, :, tot] * 100                             # model, view: choice share of induced errors
        aa = ar[:NA * S].reshape(NA, S, nv).mean(1)
        a0a = a0[:NA * S].reshape(NA, S).mean(1)
        return np.concatenate([x.ravel() for x in (r, pooled, dps, dpool, rel, share, a0, ar, a0a, aa)])

    est, lo, hi = L.boot_stat(PF, stats, B=B)
    pos = [0]

    def take(shape):
        k = int(np.prod(shape)); s = slice(pos[0], pos[0] + k); pos[0] += k
        return est[s].reshape(shape), lo[s].reshape(shape), hi[s].reshape(shape)
    r, pooled, dps, dpool, rel = (take((M, nv, nk)), take((NA, nv, nk)), take((len(pairs), S, nv, nk)),
                                  take((len(pairs), nv, nk)), take((len(pairs), nv, nk)))
    share, a0, ar, a0a, aa = take((M, nv)), take((M,)), take((M, nv)), take((NA,)), take((NA, nv))
    nf = int(len(np.unique(fid)))
    common = dict(family=family, source=source, n_occ=n, n_functions=nf)

    rows = []
    for mi, nm in enumerate(names):
        arm, seed = ("base", "base") if mi == M - 1 else (arms[mi // S], str(SEEDS[mi % S]))
        for vi, v in enumerate(VIEWS):
            for ki, k in enumerate(CLASSES):
                rows.append(dict(**common, model=nm, arm=arm, seed=seed, view=v, cls=k, rate=r[0][mi, vi, ki],
                                 lo=r[1][mi, vi, ki], hi=r[2][mi, vi, ki],
                                 choice_share_pct=share[0][mi, vi] if k == "total" else np.nan,
                                 acc_orig=a0[0][mi], acc_renamed=ar[0][mi, vi]))
    for a in arms:
        for vi, v in enumerate(VIEWS):
            for ki, k in enumerate(CLASSES):
                rows.append(dict(**common, model=f"{family}_{a}", arm=a, seed="mean", view=v, cls=k,
                                 rate=pooled[0][ai[a], vi, ki], lo=pooled[1][ai[a], vi, ki], hi=pooled[2][ai[a], vi, ki],
                                 choice_share_pct=np.nan, acc_orig=a0a[0][ai[a]], acc_renamed=aa[0][ai[a], vi]))
    results.save(f"rates_{family}.csv", pd.DataFrame(rows))

    con = []
    for pi, (x, y) in enumerate(pairs):
        for vi, v in enumerate(VIEWS):
            for ki, k in enumerate(CLASSES):
                ps = dps[0][pi, :, vi, ki]
                d, l, h = dpool[0][pi, vi, ki], dpool[1][pi, vi, ki], dpool[2][pi, vi, ki]
                verdict = ("reduces" if (ps < 0).all() and h < 0 else
                           "increases" if (ps > 0).all() and l > 0 else "no clear difference")
                con.append(dict(**common, contrast=f"{x}-{y}", view=v, cls=k, diff=d, lo=l, hi=h, reduction=-d,
                                **{f"diff_s{s}": ps[si] for si, s in enumerate(SEEDS)},
                                rel_pct=rel[0][pi, vi, ki], rel_lo=rel[1][pi, vi, ki], rel_hi=rel[2][pi, vi, ki],
                                verdict=verdict))
    results.save(f"contrasts_{family}.csv", pd.DataFrame(con))
    results.add("cells.csv", **common, models=" ".join(names), raw_dir=L.RAW2, bootstrap=f"{B} function resamples, rng 0")
    print(f"{family}: {n} occurrences in {nf} functions; models {len(names)}")


# ---------------------------------------------------------------------------------------------------- summary
STORED = {"qwen05": ["R1/tables/r3C_cpt2.json", "R1/tables/r7C_cpt2.json"], "sc2_3b": ["R1/tables/r6_sc2.json"]}
STORED_GROUPS = ["choice", "copy", "other", "unk", "total"]


def _stored_values(path):
    """(model, view, group) -> (est, lo, hi) of the per-model rates in a stored table json."""
    d = json.load(open(path))
    key = "rate[model,cond,group]" if "rate[model,cond,group]" in d else "rate"
    E, Lo, Hi = (np.array(d[key][x]) for x in ("est", "lo", "hi"))
    out = {}
    for mi, m in enumerate(d["models"]):
        for ci, c in enumerate(d["conds"]):
            for gi, g in enumerate(d["groups"]):
                out[(m, c, g)] = (E[mi, ci, gi], Lo[mi, ci, gi], Hi[mi, ci, gi])
    return d, out


def summarize():
    """Every per-model rate and interval against the stored tables (R0, exact to float precision), then
    one combined rates.csv / contrasts.csv for the paper audit."""
    which = "smoke" if profile.smoke() else "latest"
    rates, cons, checks = [], [], []
    for fam in FAMILIES:
        try:
            rt = results.read(f"rates_{fam}.csv", which=which)
            ct = results.read(f"contrasts_{fam}.csv", which=which)
        except FileNotFoundError:
            print(f"no {fam} cell yet")
            continue
        rates.append(rt); cons.append(ct)
        for rel in STORED[fam]:
            d, st = _stored_values(profile.path("pretrained_results") / rel)
            mine = rt[rt.seed != "mean"].set_index(["model", "view", "cls"])
            diffs = []
            for (m, c, g), (e, l, h) in st.items():
                row = mine.loc[(m, c, g)]
                diffs.append(max(abs(row.rate - e), abs(row.lo - l), abs(row.hi - h)))
            checks.append(dict(family=fam, stored=rel, stored_n_occ=d["n_occ"], tinylm_n_occ=int(rt.n_occ.iloc[0]),
                               values=3 * len(diffs), max_abs_diff=float(max(diffs)),
                               r0_exact=bool(max(diffs) < 1e-9 and d["n_occ"] == int(rt.n_occ.iloc[0]))))
    if not rates:
        raise results.NoRuns("no finished family yet: run the cells first")
    results.save("check_against_stored.csv", pd.DataFrame(checks))
    results.save("rates.csv", pd.concat(rates, ignore_index=True))
    results.save("contrasts.csv", pd.concat(cons, ignore_index=True))
    print(pd.DataFrame(checks).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(family=list(FAMILIES), source=["stored"]), summarize=summarize,
        resources=dict(gpus=0, hours=1, cpus=4, memory="16G"))
