"""Does halfvar's reduction of choice errors survive unrelated code in the context?
Qwen2.5-Coder-0.5B, LR 2e-5, plain vs halfvar x 3 seeds + base.

REBUILT FROM STORED OUTPUTS: no model is run. Reads the stored scorer outputs for context (a) none
(round-3 files v_*.npz), (b) one and (c) two unrelated functions prepended (round-4 files c1_*/c2_*.npz written by
code/r1r4_ctx_views.py), and recomputes rates, halfvar - plain, the difference-in-differences vs (a) and the function
bootstrap with code/r1r2_lib.py (imported in place) and the logic of code/r1r4_analyze.py (ported; the original writes
into results/R1). See README.md.
"""
import json
import sys

import numpy as np
import pandas as pd

from tinylm import cli, profile, results

SEEDS = [1337, 1338, 1339]
ARMS = ["plain", "halfvar"]
BASE = "qwen05"
VIEWS = ["rand", "nat_tm"]
CTX = ["a", "b", "c"]                           # 0, 1, 2 unrelated functions before the target
NFUN = {"a": 0, "b": 1, "c": 2}
GROUPS = {"choice": ["CHOICE", "REVERT"], "copy": ["LATER", "OUTSIDE", "TGT_ALT"], "other": ["LEAVE"], "unk": ["UNK"]}
GN = ["choice", "copy", "other", "unk", "total"]
B = 2000


def _load(L, ctx, name):
    if ctx == "a":
        L.RAW2 = str(profile.path("pretrained_results") / "R1/raw2") if name == BASE else str(profile.path("work") / "r1r3/raw")
        return L.load(name, "v")
    L.RAW2 = str(profile.path("work") / "r1r4/raw")
    return L.load(name, "c1" if ctx == "b" else "c2")


def run(source):
    assert source == "stored", "only stored outputs are rebuilt here (re-scoring needs a GPU; see README)"
    sys.path.insert(0, str(profile.path("pretrained_code")))
    import r1r2_lib as L
    S = len(SEEDS)
    names = [f"cpt2_{a}_s{s}" for a in ARMS for s in SEEDS] + [BASE]
    M, nv, ng, nx = len(names), len(VIEWS), len(GN), len(CTX)
    Z = {(x, n): _load(L, x, n) for x in CTX for n in names}
    passes = [("orig", 0)] + [(v, 8) for v in VIEWS]
    keys = L.shared_keys(Z.values(), passes)
    fid = np.array([k[0] for k in keys]); n = len(keys)
    CL = L.ECL[1:]
    T = np.zeros((n, nx, M, nv, ng)); A0 = np.zeros((n, nx, M))
    for xi, x in enumerate(CTX):
        for mi, nm in enumerate(names):
            z = Z[(x, nm)]
            _, R = L.aligned(z, passes, keys=keys)
            ok0 = z["ok_all"][R[("orig", 0)]] == 1
            A0[:, xi, mi] = ok0
            for vi, v in enumerate(VIEWS):
                e = z["ecl"][R[(v, 8)]]
                for gi, g in enumerate(GN[:-1]):
                    T[:, xi, mi, vi, gi] = ok0 & np.isin(e, [CL.index(c) + 1 for c in GROUPS[g]])
                T[:, xi, mi, vi, -1] = ok0 & (e != 0)
    nT = T[0].size
    PF = L.per_function(fid, np.concatenate([T.reshape(n, -1), A0.reshape(n, -1), np.ones((n, 1))], 1))

    def stats(vec):
        r = vec[:nT].reshape(nx, M, nv, ng) / vec[-1] * 1000
        ra = r[:, :2 * S].reshape(nx, 2, S, nv, ng)
        pooled = ra.mean(2)
        dps = ra[:, 1] - ra[:, 0]
        dpool = pooled[:, 1] - pooled[:, 0]
        rel = dpool / pooled[:, 0] * 100
        chg = pooled - pooled[:1]
        did = dpool - dpool[:1]
        base_chg = r[:, -1] - r[:1, -1]
        return np.concatenate([x.ravel() for x in (r, pooled, dps, dpool, rel, chg, did, base_chg)])

    est, lo, hi = L.boot_stat(PF, stats, B=B)
    pos = [0]

    def take(shape):
        k = int(np.prod(shape)); s = slice(pos[0], pos[0] + k); pos[0] += k
        return est[s].reshape(shape), lo[s].reshape(shape), hi[s].reshape(shape)
    r, pooled, dps, dpool, rel, chg, did, base_chg = (take((nx, M, nv, ng)), take((nx, 2, nv, ng)), take((nx, S, nv, ng)),
                                                      take((nx, nv, ng)), take((nx, nv, ng)), take((nx, 2, nv, ng)),
                                                      take((nx, nv, ng)), take((nx, nv, ng)))
    nf = int(len(np.unique(fid)))
    common = dict(source=source, n_occ=n, n_functions=nf)
    rows = []
    for xi, x in enumerate(CTX):
        for vi, v in enumerate(VIEWS):
            for gi, g in enumerate(GN):
                for mi, nm in enumerate(names):
                    arm, seed = ("base", "base") if nm == BASE else (ARMS[mi // S], str(SEEDS[mi % S]))
                    rows.append(dict(**common, ctx=x, extra_functions=NFUN[x], model=nm, arm=arm, seed=seed, view=v, cls=g,
                                     rate=r[0][xi, mi, vi, gi], lo=r[1][xi, mi, vi, gi], hi=r[2][xi, mi, vi, gi]))
                for ai, arm in enumerate(ARMS):
                    rows.append(dict(**common, ctx=x, extra_functions=NFUN[x], model=f"cpt2_{arm}", arm=arm, seed="mean",
                                     view=v, cls=g, rate=pooled[0][xi, ai, vi, gi], lo=pooled[1][xi, ai, vi, gi],
                                     hi=pooled[2][xi, ai, vi, gi], change_vs_a=chg[0][xi, ai, vi, gi],
                                     change_lo=chg[1][xi, ai, vi, gi], change_hi=chg[2][xi, ai, vi, gi]))
    results.save("rates.csv", pd.DataFrame(rows))
    con = []
    for xi, x in enumerate(CTX):
        for vi, v in enumerate(VIEWS):
            for gi, g in enumerate(GN):
                ps = dps[0][xi, :, vi, gi]
                d, l, h = dpool[0][xi, vi, gi], dpool[1][xi, vi, gi], dpool[2][xi, vi, gi]
                con.append(dict(**common, ctx=x, extra_functions=NFUN[x], contrast="halfvar-plain", view=v, cls=g,
                                diff=d, lo=l, hi=h, **{f"diff_s{s}": ps[si] for si, s in enumerate(SEEDS)},
                                rel_pct=rel[0][xi, vi, gi],
                                did_vs_a=did[0][xi, vi, gi], did_lo=did[1][xi, vi, gi], did_hi=did[2][xi, vi, gi],
                                base_change_vs_a=base_chg[0][xi, vi, gi],
                                verdict=("reduces" if (ps < 0).all() and h < 0 else
                                         "increases" if (ps > 0).all() and l > 0 else "no clear difference")))
    results.save("contrasts.csv", pd.DataFrame(con))
    # R0 against the stored table (results/R1/tables/r4_context.json): every estimate and interval bound
    st = json.load(open(profile.path("pretrained_results") / "R1/tables/r4_context.json"))
    check = []
    for key, mine in (("rate[ctx,model,view,group]", r), ("pooled[ctx,arm,view,group]", pooled),
                      ("diff_perseed[ctx,seed,view,group]", dps), ("diff_pooled[ctx,view,group]", dpool),
                      ("rel_diff_pct[ctx,view,group]", rel), ("change_vs_a[ctx,arm,view,group]", chg),
                      ("did_vs_a[ctx,view,group]", did), ("base_change_vs_a[ctx,view,group]", base_chg)):
        diffs = [np.nanmax(np.abs(np.array(st[key][p], float) - m)) for p, m in zip(("est", "lo", "hi"), mine)]
        check.append(dict(stored="R1/tables/r4_context.json", key=key, values=3 * mine[0].size,
                          max_abs_diff=float(max(diffs)), stored_n_occ=st["n_occ"], tinylm_n_occ=n,
                          r0_exact=bool(max(diffs) < 1e-9 and st["n_occ"] == n)))
    results.save("check_against_stored.csv", pd.DataFrame(check))
    print(pd.DataFrame(check).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(source=["stored"]), resources=dict(gpus=0, hours=1, cpus=4, memory="16G"))
