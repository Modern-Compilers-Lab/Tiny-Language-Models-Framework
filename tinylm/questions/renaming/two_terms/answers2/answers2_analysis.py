"""Numbers for answers2.tex, from the stored routes (exchange of two names) and pointer records.

Nothing is run on a model: every number comes from routes_items.npz (experiments-v3, else
experiments) and pointer_items.npz (experiments). Writes answers2_numbers.json.

1. transfer   The name-dependent term moves with the string. When a and b exchange names, the
              other candidates (bystanders) keep theirs. Against the mean logit of the bystanders,
              a's score changes by delta_a and b's by delta_b. z = A(v) + D(n(v)) + c predicts
              delta_a = -N and delta_b = +N: b gains what a loses, e = (delta_a + delta_b)/2 = 0.
              Done for the natural names (identity -> pairK) and for random strings
              (randK -> randxK, where the bystanders keep their original names).
2. cues       What the name-agnostic term holds: the structure term S of each pair regressed on
              name-free properties of a and b (from the pointer records of the same item):
              where and how often each occurred, and how it was bound and used. Five folds by
              function. The name-dependent term N against the same cues is the control.
3. robust     Per model: A (= S), D (= N), the spread of the random strings' name-dependent term
              (sigma, SD of N_rand), A/sigma, how often the right variable wins once a and b carry
              random strings (measured), and the same predicted by mean Phi(A_i / sigma).

Run on the cluster login node with the env's Python:
  python answers2_analysis.py [only-these-groups...]
"""

import os
import json
import math
import sys
from pathlib import Path

import numpy as np

RUNS = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments")
RUNS3 = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments-v3")
REPO = (
    Path(__file__).resolve().parents[4]
    / "originals/other_models/experiments/robustness_to_variable_renaming"
)
sys.path.insert(0, str(REPO))
import routes_analysis as RA  # noqa: E402

BASE = "starcoder-codeparrot-lr3e-4"
GROUPS = [
    ("StarCoder 17.5M", [BASE + "-s1", BASE, BASE + "-s3", BASE + "-s4"], "trained"),
    (
        "StarCoder 17.5M HD",
        [
            "starcoder-codeparrot-halfvar-s2",
            "starcoder-codeparrot-halfvar-s3",
            "starcoder-codeparrot-halfvar-s4",
        ],
        "trained",
    ),
    (
        "Llama 18.3M",
        ["llama-codeparrot-lr3e-4-s2", "llama-codeparrot-lr3e-4-s3"],
        "trained",
    ),
    (
        "Llama 18.3M HD",
        ["llama-codeparrot-lr3e-4-halfvar-s2", "llama-codeparrot-lr3e-4-halfvar-s3"],
        "trained",
    ),
    ("StarCoder 37.4M", ["starcoder-w320-codeparrot-lr3e-4-s2"], "trained"),
    ("StarCoder 37.4M HD", ["starcoder-w320-codeparrot-lr3e-4-halfvar-s2"], "trained"),
    ("tiny_starcoder_py 164M", ["public-tiny_starcoder_py"], "published"),
    ("Qwen2.5-Coder 0.5B", ["public-qwen-0.5b"], "published"),
    ("DeepSeek-Coder 1.3B", ["public-deepseek-1.3b"], "published"),
    ("Qwen2.5-Coder 1.5B", ["public-qwen-1.5b"], "published"),
    ("Qwen2.5-Coder 3B", ["public-qwen-3b"], "published"),
    ("CodeLlama 7B", ["public-codellama-7b"], "published"),
    ("Qwen2.5-Coder 7B", ["public-qwen-7b"], "published"),
]
CONTINUED = []
for arch, suffix in (
    ("StarCoder 17.5M", ["s2", "s3"]),
    ("Llama 18.3M", ["llama-s2"]),
    ("StarCoder 37.4M", ["w320-s2"]),
):
    for cond, label in (
        ("plain", "more training alone"),
        ("random", "random strings"),
        ("familiar", "frequent names, random roles"),
        ("exchange", "own names, moved"),
    ):
        CONTINUED.append(
            (
                "%s +3,000 steps, %s" % (arch, label),
                ["ft-names-%s-%s" % (cond, s) for s in suffix],
                "continued",
            )
        )

ONLY = set(sys.argv[1:])


def phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def routes_items(name):
    for root in (RUNS3, RUNS):
        path = root / name / "routes/results/routes_items.npz"
        if path.exists():
            return dict(np.load(path))
    return None


def pointer_items(name):
    path = RUNS / name / "pointer/results/pointer_items.npz"
    return dict(np.load(path)) if path.exists() else None


def offsets(n):
    return np.concatenate([[0], np.cumsum(n)[:-1]]).astype(int)


def pair_units(z):
    """The units of RA.units, in its order: (pair view index, item index, a, b) with the same
    filter (clean and distinct first tokens of a and b in the original and the exchanged view)."""
    views = [str(v) for v in z["views"]]
    pairs = [v for v in views if v.startswith("pair")]
    n = z["identity.n_cand"].astype(int)
    start = offsets(n)
    out = []
    for p in pairs:
        partner = z[p + ".partner"].astype(int)
        items = np.nonzero(partner >= 0)[0]
        gold = z["identity.gold_c"].astype(int)[items]
        other = partner[items]
        ia, ib = start[items] + gold, start[items] + other
        ok = np.ones(len(items), bool)
        for view in ("identity", p):
            ta, tb = z[view + ".c_tok"][ia], z[view + ".c_tok"][ib]
            ok &= (ta >= 0) & (tb >= 0) & (ta != tb)
        for i, a, b, good in zip(items, gold, other, ok):
            if good:
                out.append((p, int(i), int(a), int(b)))
    return out, start, n


def shift(z, before, after, s, k, a, b):
    """delta_a and delta_b of one item between two views, against the mean of the bystanders
    (candidates other than a and b whose first token is the same in both views and differs from
    those of a and b); NaN without a bystander."""
    t0, t1 = z[before + ".c_tok"][s : s + k], z[after + ".c_tok"][s : s + k]
    l0, l1 = (
        z[before + ".c_logit"][s : s + k].astype(float),
        z[after + ".c_logit"][s : s + k].astype(float),
    )
    pair_tokens = {int(t0[a]), int(t0[b]), int(t1[a]), int(t1[b])}
    keep = [
        c
        for c in range(k)
        if c not in (a, b)
        and t0[c] >= 0
        and t0[c] == t1[c]
        and int(t0[c]) not in pair_tokens
        and np.isfinite(l0[c])
        and np.isfinite(l1[c])
    ]
    if not keep or not all(np.isfinite([l0[a], l0[b], l1[a], l1[b]])):
        return np.nan, np.nan, 0
    r0, r1 = l0[keep].mean(), l1[keep].mean()
    return (l1[a] - r1) - (l0[a] - r0), (l1[b] - r1) - (l0[b] - r0), len(keep)


def transfer_arrays(z):
    units, start, n = pair_units(z)
    fn = z["identity.fn"]
    rows = []
    for p, i, a, b in units:
        s, k = start[i], n[i]
        da, db, nb = shift(z, "identity", p, s, k, a, b)
        l0, l1 = (
            z["identity.c_logit"][s : s + k].astype(float),
            z[p + ".c_logit"][s : s + k].astype(float),
        )
        N = ((l0[a] - l0[b]) - (l1[a] - l1[b])) / 2
        S = ((l0[a] - l0[b]) + (l1[a] - l1[b])) / 2
        # The same with random strings: a and b carry random strings (randK), then exchanged (randxK).
        kk = p[len("pair") :]
        rv, rx = "rand" + kk, "randx" + kk
        dra = drb = Nr = np.nan
        nbr = 0
        if (
            rv + ".c_tok" in z
            and z[rv + ".partner"][i] == b
            and z[rx + ".partner"][i] == b
        ):
            ta, tb = z[rv + ".c_tok"][s + a], z[rv + ".c_tok"][s + b]
            xa, xb = z[rx + ".c_tok"][s + a], z[rx + ".c_tok"][s + b]
            if min(ta, tb, xa, xb) >= 0 and ta != tb and xa != xb:
                dra, drb, nbr = shift(z, rv, rx, s, k, a, b)
                r0, r1 = (
                    z[rv + ".c_logit"][s : s + k].astype(float),
                    z[rx + ".c_logit"][s : s + k].astype(float),
                )
                Nr = ((r0[a] - r0[b]) - (r1[a] - r1[b])) / 2
        rows.append((fn[i], S, N, da, db, nb, Nr, dra, drb, nbr))
    arr = np.array(rows, float) if rows else np.zeros((0, 10))
    keys = ["fn", "S", "N", "da", "db", "nb", "Nr", "dra", "drb", "nbr"]
    return {key: arr[:, j] for j, key in enumerate(keys)}


def transfer_stats(t, random=False):
    da, db, N = (t["dra"], t["drb"], t["Nr"]) if random else (t["da"], t["db"], t["N"])
    m = np.isfinite(da) & np.isfinite(db) & np.isfinite(N)
    if m.sum() < 30:
        return None
    da, db, N = da[m], db[m], N[m]
    e = (da + db) / 2
    return dict(
        n=int(m.sum()),
        corr=RA.corr(db, -da),
        slope=RA.slope(-da, db),
        mean_da=float(da.mean()),
        mean_db=float(db.mean()),
        mean_e=float(e.mean()),
        sd_e=float(e.std()),
        sd_N=float(N.std()),
        mean_N=float(N.mean()),
        transfer_share=float(N.var() / (N.var() + e.var())),
        same_sign=float((np.sign(db) == np.sign(-da)).mean()),
        corr_e_N=RA.corr(e, N),
    )


# 2. Cues of the name-agnostic term

KINDS = 9


def cue_features(pz, view="identity"):
    """Per candidate, name-free cues, as in structural_cues.py (grouped)."""
    n = pz[view + ".n_cand"].astype(int)
    start = offsets(n)
    last = pz[view + ".c_dist_last"].astype(float)
    first = pz[view + ".c_dist_first"].astype(float)
    n_occ = pz[view + ".c_n_occ"].astype(float)
    written = pz[view + ".c_n_written"].astype(float)
    recency = np.zeros(len(last))
    age = np.zeros(len(last))
    for s, k in zip(start, n):
        recency[s : s + k] = np.argsort(
            np.argsort(last[s : s + k], kind="stable"), kind="stable"
        )
        age[s : s + k] = np.argsort(
            np.argsort(-first[s : s + k], kind="stable"), kind="stable"
        )
    item_of = np.repeat(np.arange(len(n)), n)
    others = np.maximum(n[item_of] - 1, 1).astype(float)
    position = np.stack(
        [
            np.log1p(last),
            np.log1p(first),
            np.log1p(n_occ),
            recency == 0,
            recency == 1,
            recency / others,
            age / others,
            pz[view + ".c_same_line"].astype(float),
            last <= 3,
            last <= 10,
            n_occ == 1,
        ],
        1,
    ).astype(float)
    kinds = np.zeros((len(last), KINDS))
    kinds[
        np.arange(len(last)), np.clip(pz[view + ".c_kind"].astype(int), 0, KINDS - 1)
    ] = 1
    role = np.concatenate(
        [
            kinds,
            np.stack(
                [
                    pz[view + ".c_last_written"].astype(float),
                    written > 1,
                    n_occ == written,
                ],
                1,
            ).astype(float),
        ],
        1,
    )
    return dict(
        n=n,
        start=start,
        position=position,
        role=role,
        recency=recency,
        n_occ=n_occ,
        last=last,
    )


def cv_r2(x, y, groups, folds=5, seed=0, ridge=1e-3):
    """Out-of-fold R^2 of a linear model (with intercept), folds by function."""
    keep = np.isfinite(y) & np.all(np.isfinite(x), 1)
    x, y, groups = x[keep], y[keep], groups[keep]
    ids = np.unique(groups)
    fold_of = dict(zip(ids, np.random.default_rng(seed).integers(0, folds, len(ids))))
    fold = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y))
    X = np.concatenate([np.ones((len(x), 1)), x], 1)
    for f in range(folds):
        tr, te = fold != f, fold == f
        if te.sum() == 0 or tr.sum() < X.shape[1] + 5:
            continue
        mu, sd = X[tr, 1:].mean(0), X[tr, 1:].std(0)
        sd[sd == 0] = 1
        Xt = X.copy()
        Xt[:, 1:] = (X[:, 1:] - mu) / sd
        A = Xt[tr].T @ Xt[tr] + ridge * len(y) * np.eye(X.shape[1])
        A[0, 0] -= ridge * len(y)
        w = np.linalg.solve(A, Xt[tr].T @ y[tr])
        pred[te] = Xt[te] @ w
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()), int(len(y))


def cues(z, pz):
    """Join the units of z with the pointer records of the same items; the cue differences a - b."""
    if pz is None:
        return None
    units, start, n = pair_units(z)
    f = cue_features(pz)
    index = {
        (int(fn), int(oc)): j
        for j, (fn, oc) in enumerate(zip(pz["identity.fn"], pz["identity.occ"]))
    }
    pn, ps, ptok = f["n"], f["start"], pz["identity.c_tok"]
    rows, matched, tried = [], 0, 0
    for p, i, a, b in units:
        key = (int(z["identity.fn"][i]), int(z["identity.occ"][i]))
        tried += 1
        j = index.get(key)
        if j is None or pn[j] != n[i]:
            continue
        s, k = start[i], n[i]
        if not np.array_equal(ptok[ps[j] : ps[j] + k], z["identity.c_tok"][s : s + k]):
            continue
        matched += 1
        l0, l1 = (
            z["identity.c_logit"][s : s + k].astype(float),
            z[p + ".c_logit"][s : s + k].astype(float),
        )
        S = ((l0[a] - l0[b]) + (l1[a] - l1[b])) / 2
        N = ((l0[a] - l0[b]) - (l1[a] - l1[b])) / 2
        pa, pb = ps[j] + a, ps[j] + b
        rows.append(
            dict(
                fn=key[0],
                S=S,
                N=N,
                pos=f["position"][pa] - f["position"][pb],
                role=f["role"][pa] - f["role"][pb],
                ra=f["recency"][pa],
                rb=f["recency"][pb],
                ua=f["n_occ"][pa],
                ub=f["n_occ"][pb],
                la=f["last"][pa],
                lb=f["last"][pb],
            )
        )
    if not rows:
        return dict(tried=tried, matched=matched, rows=None)
    arrays = {
        key: np.array([r[key] for r in rows])
        for key in rows[0]
        if key not in ("pos", "role")
    }
    arrays["pos"] = np.stack([r["pos"] for r in rows])
    arrays["role"] = np.stack([r["role"] for r in rows])
    return dict(tried=tried, matched=matched, rows=arrays)


def cue_stats(c):
    """Pooled statistics of the joined units: the name-agnostic cues against S, and against N."""
    fn, S, N = c["fn"], c["S"], c["N"]
    out = dict(n=int(len(S)))
    for target, y in (("S", S), ("N", N)):
        for label, x in (
            ("position", c["pos"]),
            ("role", c["role"]),
            ("both", np.concatenate([c["pos"], c["role"]], 1)),
        ):
            out["%s_%s" % (target, label)] = cv_r2(x, y, fn)[0]
    recent = c["ra"] < c["rb"]
    more = c["ua"] > c["ub"]
    fewer = c["ua"] < c["ub"]
    lead = np.log1p(c["lb"]) - np.log1p(c["la"])
    out.update(
        share_a_more_recent=float(recent.mean()),
        S_recent=float(S[recent].mean()),
        S_not_recent=float(S[~recent].mean()),
        N_recent=float(N[recent].mean()),
        N_not_recent=float(N[~recent].mean()),
        S_corr_rank=RA.corr(S, c["rb"] - c["ra"]),
        N_corr_rank=RA.corr(N, c["rb"] - c["ra"]),
        S_corr_distance=RA.corr(S, lead),
        N_corr_distance=RA.corr(N, lead),
        S_slope_distance=RA.slope(lead, S),
        share_more_uses=float(more.mean()),
        share_fewer_uses=float(fewer.mean()),
        S_more_uses=float(S[more].mean()) if more.any() else None,
        S_fewer_uses=float(S[fewer].mean()) if fewer.any() else None,
        N_more_uses=float(N[more].mean()) if more.any() else None,
        N_fewer_uses=float(N[fewer].mean()) if fewer.any() else None,
        S_corr_uses=RA.corr(S, np.log1p(c["ua"]) - np.log1p(c["ub"])),
        N_corr_uses=RA.corr(N, np.log1p(c["ua"]) - np.log1p(c["ub"])),
    )
    # The two cues together, five folds by function: how much of S (and of N) they hold.
    two = np.stack([c["rb"] - c["ra"], lead, np.log1p(c["ua"]) - np.log1p(c["ub"])], 1)
    out["S_two_cues"], out["N_two_cues"] = cv_r2(two, S, fn)[0], cv_r2(two, N, fn)[0]
    return out


# 3. Robustness


def robust(u):
    m = np.isfinite(u["S_rand"]) & np.isfinite(u["N_rand"]) & np.isfinite(u["d_rand"])
    S, N = u["S"][m], u["N"][m]
    Sr, Nr, dr = u["S_rand"][m], u["N_rand"][m], u["d_rand"][m]
    sigma = float(Nr.std())
    du = u["d_unseen"][m]
    good = np.isfinite(du)
    return dict(
        pairs=int(m.sum()),
        A=float(S.mean()),
        D=float(N.mean()),
        D_share=float(N.mean() / (S.mean() + N.mean())),
        A_rand=float(Sr.mean()),
        sigma=sigma,
        sigma_N=float(N.std()),
        sd_A=float(S.std()),
        ratio=float(S.mean() / sigma),
        ratio_rand=float(Sr.mean() / sigma),
        wins_orig=float((u["d_orig"][m] > 0).mean()),
        wins_rand=float((dr > 0).mean()),
        wins_unseen=float((du[good] > 0).mean()) if good.any() else None,
        pred_rand=float(phi(Sr / sigma).mean()),
        pred_S=float(phi(S / sigma).mean()),
        A_positive=float((S > 0).mean()),
        A_rand_positive=float((Sr > 0).mean()),
        names_decide=float(((S <= 0) & (u["d_orig"][m] > 0)).mean()),
        noise_flips=float(((Sr > 0) & (dr <= 0)).mean()),
        noise_rescues=float(((Sr <= 0) & (dr > 0)).mean()),
        N_retest=RA.corr(u["N_rand"], u["N_rerand"]),
        S_retest=RA.corr(u["S_rand"], u["S_rerand"]),
        N_rand_mean=float(Nr.mean()),
        N_positive=float((N > 0).mean()),
        N_rand_positive=float((Nr > 0).mean()),
    )


def view_summary(name):
    for root in (RUNS3, RUNS):
        path = root / name / "routes/results/routes.json"
        if path.exists():
            out = json.loads(path.read_text())
            return out.get("summary", out)
    return None


def main():
    results = {}
    for label, names, kind in GROUPS + CONTINUED:
        if ONLY and label not in ONLY and kind not in ONLY:
            continue
        parts, tparts, cue_rows, accs = [], [], [], []
        for k, name in enumerate(names):
            z = routes_items(name)
            if z is None:
                print("missing routes:", name, flush=True)
                continue
            u = RA.units(z)
            u["fn"] = u["fn"] + 100000 * k
            parts.append(u)
            t = transfer_arrays(z)
            t["fn"] = t["fn"] + 100000 * k
            tparts.append(t)
            if kind != "continued":
                c = cues(z, pointer_items(name))
                if c is not None and c.get("rows") is not None:
                    c["rows"]["fn"] = c["rows"]["fn"] + 100000 * k
                    cue_rows.append(c)
            s = view_summary(name)
            if s is not None:
                v = s["views"]
                accs.append(
                    dict(
                        original=v["identity"]["accuracy"],
                        unseen=v["samelen"]["accuracy"],
                        among_original=v["identity"]["among"],
                        among_unseen=v["samelen"]["among"],
                    )
                )
        if not parts:
            continue
        u = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        t = {key: np.concatenate([p[key] for p in tparts]) for key in tparts[0]}
        cell = dict(
            kind=kind,
            runs=names,
            robust=robust(u),
            transfer=transfer_stats(t),
            transfer_random=transfer_stats(t, random=True),
            bystanders=float(np.nanmean(np.where(t["nb"] > 0, t["nb"], np.nan))),
            with_bystander=float((t["nb"] > 0).mean()),
        )
        if accs:
            cell["accuracy"] = {key: [a[key] for a in accs] for key in accs[0]}
        if cue_rows:
            pooled = {
                key: np.concatenate([c["rows"][key] for c in cue_rows])
                for key in cue_rows[0]["rows"]
            }
            cell["cues"] = cue_stats(pooled)
            cell["cues"]["matched"] = [c["matched"] for c in cue_rows]
            cell["cues"]["tried"] = [c["tried"] for c in cue_rows]
        results[label] = cell
        r, tr = cell["robust"], cell["transfer"]
        print(
            "%-45s A %.2f D %.2f sigma %.2f A/s %.2f wins %.3f pred %.3f | transfer r %s slope %s e %.3f sd_e %.2f sd_N %.2f"
            % (
                label,
                r["A"],
                r["D"],
                r["sigma"],
                r["ratio"],
                r["wins_rand"],
                r["pred_rand"],
                None if tr is None else round(tr["corr"], 3),
                None if tr is None else round(tr["slope"], 3),
                np.nan if tr is None else tr["mean_e"],
                np.nan if tr is None else tr["sd_e"],
                np.nan if tr is None else tr["sd_N"],
            ),
            flush=True,
        )
        if "cues" in cell:
            print(
                "    cues:",
                {
                    k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in cell["cues"].items()
                },
                flush=True,
            )
    out = Path("answers2_numbers.json" if not ONLY else "answers2_numbers_partial.json")
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
