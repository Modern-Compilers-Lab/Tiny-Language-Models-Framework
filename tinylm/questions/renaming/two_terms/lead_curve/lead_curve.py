"""One curve for every model: how often the right variable still wins once every variable is
renamed, against the pair's name-agnostic lead in units of the noise.

Nothing is run on a model. Every number comes from the routes_items.npz files that answers2 used
(read with answers2_analysis.routes_items and routes_analysis.units), on the pairs of answers2's
Table robust: finite S_rand, N_rand and d_rand (answers2_analysis.robust), and here also a finite
d_unseen (the outcome).

  sigma  SD of N_rand over those pairs, exactly as answers2 (the random strings' name-dependent
         term: the noise that renaming brings).
  x      A'/sigma, A' = S_rand (the lead measured with random strings, as in answers2's law).
  xa     A/sigma,  A  = S      (the lead measured by exchanging the original names: no new string).
  y      d_unseen > 0: the right variable is preferred to b once every variable of the function
         carries an unseen name (a separate input, other strings).

Per model and per group of models (x computed with each model's own sigma):
  bins     observed share of y against the mean of Phi(x) in the bin; 95% intervals over 400
           resamples of the functions (one function in several seeds or models resampled together).
  probit   P(y) = Phi(g + b x) by maximum likelihood: the law has no free parameter (b = 1, g = 0).
  noise    corr(A', D_rand) and corr(A, D_rand); SD of D_rand in the thirds of A.
  where    the share of the pairs with x <= 0, 0-1, 1-2, 2-3, > 3 (and the same for xa).
  xe       A'/sigma_eff, sigma_eff^2 = sigma^2 + var(A'_1 - A'_2): the noise counted in full, with the
           lead's own variation between two sets of random strings (S_rand, S_rerand; A1's retest).

Run on the cluster login node with the env's Python:
  python lead_curve.py [labels...]      (labels: only these models, for a test)
Writes lead_curve.json (lead_curve_partial.json with labels).
"""

import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "answers2"))
import answers2_analysis as A2  # noqa: E402  (GROUPS, CONTINUED, routes_items, RA)

EDGES = [-np.inf, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, np.inf]
WHERE = [-np.inf, 0.0, 1.0, 2.0, 3.0, np.inf]
RESAMPLES = 400
GROUP_OF = {
    "natural": ["StarCoder 17.5M", "Llama 18.3M", "StarCoder 37.4M"],
    "diverse": ["StarCoder 17.5M HD", "Llama 18.3M HD", "StarCoder 37.4M HD"],
    "published": [
        "tiny_starcoder_py 164M",
        "Qwen2.5-Coder 0.5B",
        "DeepSeek-Coder 1.3B",
        "Qwen2.5-Coder 1.5B",
        "Qwen2.5-Coder 3B",
        "CodeLlama 7B",
        "Qwen2.5-Coder 7B",
    ],
}
ONLY = set(sys.argv[1:])


def phi(x):
    """Standard normal distribution function (Abramowitz and Stegun 7.1.26, error below 2e-7)."""
    x = np.asarray(x, float) / math.sqrt(2.0)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    return 0.5 * (1.0 + s * (1.0 - poly * np.exp(-a * a)))


def density(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / math.sqrt(2.0 * math.pi)


def loglik(coef, X, y, w):
    p = np.clip(phi(X @ coef), 1e-12, 1 - 1e-12)
    return float((w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum())


def probit(x, y, w=None, start=None, iters=100):
    """(g, b) of P(y) = Phi(g + b x): Fisher scoring with step halving, optional weights.

    Stops once the Fisher step is below 1e-7 (the coefficients are reported to 0.01), or when no
    step along it raises the log-likelihood beyond rounding. (A first version required steps below
    1e-9 and a gain above 1e-10: near the optimum, rounding in the log-likelihood made some fits
    halve their step for a hundred iterations, with the same result.)"""
    w = np.ones(len(x)) if w is None else w
    X = np.stack([np.ones(len(x)), x], 1)
    coef = np.array([0.0, 1.0] if start is None else start, float)
    ll = loglik(coef, X, y, w)
    for _ in range(iters):
        eta = X @ coef
        p = np.clip(phi(eta), 1e-12, 1 - 1e-12)
        d = density(eta)
        grad = X.T @ (w * d * (y - p) / (p * (1 - p)))
        info = X.T @ (X * (w * d * d / (p * (1 - p)))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(info, grad)
        if np.abs(step).max() < 1e-7:
            return coef + step
        t, moved = 1.0, False
        while t >= 1e-4:
            new = coef + t * step
            ll_new = loglik(new, X, y, w)
            if ll_new >= ll - 1e-12 * abs(ll):
                coef, ll, moved = new, ll_new, True
                break
            t /= 2
        if not moved:
            return coef
    return coef


def load(names):
    parts = []
    for k, name in enumerate(names):
        z = A2.routes_items(name)
        if z is None:
            print("missing routes:", name, flush=True)
            continue
        u = A2.RA.units(z)
        part = {
            key: np.asarray(u[key], float)
            for key in (
                "S",
                "N",
                "S_rand",
                "N_rand",
                "d_rand",
                "d_unseen",
                "d_orig",
                "S_rerand",
                "N_rerand",
            )
        }
        part["fn"] = np.asarray(u["fn"]).astype(
            np.int64
        )  # the function's own index: seeds share it
        parts.append(part)
    if not parts:
        return None
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def pairs_of(u):
    """The pairs of answers2's Table robust with an unseen-name outcome; sigma as in answers2."""
    m = np.isfinite(u["S_rand"]) & np.isfinite(u["N_rand"]) & np.isfinite(u["d_rand"])
    sigma = float(u["N_rand"][m].std())
    g = m & np.isfinite(u["d_unseen"])
    # The lead's own variation from one naming to another: two sets of random strings on the same
    # pair (A1's retest). The outcome and A' each carry one such draw, so it adds twice its variance.
    r = g & np.isfinite(u["S_rerand"])
    jitter_var = float(np.var(u["S_rand"][r] - u["S_rerand"][r]))
    sigma_eff = math.sqrt(sigma**2 + jitter_var)
    return dict(
        sigma=sigma,
        n_robust=int(m.sum()),
        n=int(g.sum()),
        jitter_sd=math.sqrt(jitter_var / 2),
        sigma_eff=sigma_eff,
        n_retest=int(r.sum()),
        xe=u["S_rand"][g] / sigma_eff,
        x=u["S_rand"][g] / sigma,
        xa=u["S"][g] / sigma,
        y=(u["d_unseen"][g] > 0).astype(float),
        A=u["S"][g],
        Ar=u["S_rand"][g],
        Dr=u["N_rand"][g],
        fn=u["fn"][g],
        pred_rand_robust=float(phi(u["S_rand"][m] / sigma).mean()),
        pred_S_robust=float(phi(u["S"][m] / sigma).mean()),
    )


def bins(x, y, w):
    out = []
    which = np.digitize(x, EDGES[1:-1])
    for j in range(len(EDGES) - 1):
        k = which == j
        n = float(w[k].sum())
        if n == 0:
            out.append(
                dict(lo=EDGES[j], hi=EDGES[j + 1], n=0, x=None, obs=None, pred=None)
            )
            continue
        out.append(
            dict(
                lo=EDGES[j],
                hi=EDGES[j + 1],
                n=n,
                x=float((w[k] * x[k]).sum() / n),
                obs=float((w[k] * y[k]).sum() / n),
                pred=float((w[k] * phi(x[k])).sum() / n),
            )
        )
    return out


def where(x):
    which = np.digitize(
        x, WHERE[1:-1], right=True
    )  # x <= 0, (0, 1], (1, 2], (2, 3], > 3
    return [float((which == j).mean()) for j in range(len(WHERE) - 1)]


VARIANTS = (("", "x"), ("_A", "xa"), ("_eff", "xe"))


def summarize(p, resamples=RESAMPLES, seed=0):
    """For x = A'/sigma (suffix ''), A/sigma ('_A') and A'/sigma_eff ('_eff')."""
    y, fn = p["y"], p["fn"]
    ones = np.ones(len(y))
    out = dict(
        n=p["n"],
        sigma=p.get("sigma"),
        sigma_eff=p.get("sigma_eff"),
        jitter_sd=p.get("jitter_sd"),
        obs=float(y.mean()),
    )
    for suffix, key in VARIANTS:
        x = p[key]
        out["pred" + suffix] = float(phi(x).mean())
        out["probit" + suffix] = probit(x, y).tolist()
        out["bins" + suffix] = bins(x, y, ones)
        out["where" + suffix] = where(x)
    # Resample the functions (all pairs of a function together, in every seed and model).
    ids, inv = np.unique(fn, return_inverse=True)
    rng = np.random.default_rng(seed)
    keep = {"obs": []}
    for suffix, _ in VARIANTS:
        keep.update(
            {
                "probit" + suffix: [],
                "bins" + suffix: [],
                "pred" + suffix: [],
                "obs_minus_pred" + suffix: [],
            }
        )
    for _ in range(resamples):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[
            inv
        ].astype(float)
        obs = float((w * y).sum() / w.sum())
        keep["obs"].append(obs)
        for suffix, key in VARIANTS:
            x = p[key]
            pred = float((w * phi(x)).sum() / w.sum())
            keep["probit" + suffix].append(
                probit(x, y, w, start=out["probit" + suffix])
            )
            keep["bins" + suffix].append(
                [b["obs"] if b["n"] else np.nan for b in bins(x, y, w)]
            )
            keep["pred" + suffix].append(pred)
            keep["obs_minus_pred" + suffix].append(obs - pred)
    ci = lambda a: np.nanpercentile(np.asarray(a, float), [2.5, 97.5], axis=0).tolist()  # noqa: E731
    out["ci"] = {key: ci(val) for key, val in keep.items()}
    return out


def noise(p):
    A, Ar, Dr = p["A"], p["Ar"], p["Dr"]
    third = np.digitize(A, np.quantile(A, [1 / 3, 2 / 3]))
    return dict(
        corr_Ar_Dr=float(np.corrcoef(Ar, Dr)[0, 1]),
        corr_A_Dr=float(np.corrcoef(A, Dr)[0, 1]),
        sd_Dr_by_A_third=[float(Dr[third == j].std()) for j in range(3)],
        mean_Dr_by_A_third=[float(Dr[third == j].mean()) for j in range(3)],
    )


def one_model(entry):
    label, names, kind = entry
    u = load(names)
    if u is None:
        return label, None, None
    p = pairs_of(u)
    cell = summarize(p)
    cell.update(
        kind=kind,
        runs=names,
        noise=noise(p),
        n_robust=p["n_robust"],
        pred_rand_robust=p["pred_rand_robust"],
        pred_S_robust=p["pred_S_robust"],
    )
    return label, cell, p


def main():
    labels = [
        (label, names, kind)
        for label, names, kind in A2.GROUPS + A2.CONTINUED
        if not ONLY or label in ONLY or kind in ONLY
    ]
    models, pooled = {}, {}
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    with Pool(max(1, min(workers, len(labels)))) as pool:
        results = pool.imap(one_model, labels)
        for label, cell, p in results:
            if cell is None:
                continue
            models[label] = cell
            pooled[label] = p
            b = cell["probit"]
            e = cell["probit_eff"]
            print(
                "%-52s n %5d sig %.2f eff %.2f | obs %.3f pred A' %.3f A %.3f eff %.3f | probit A' %+.2f %.2f [%.2f, %.2f]"
                " A %+.2f %.2f eff %+.2f %.2f [%.2f, %.2f] | corr(A',Dr) %+.3f"
                % (
                    label,
                    cell["n"],
                    cell["sigma"],
                    cell["sigma_eff"],
                    cell["obs"],
                    cell["pred"],
                    cell["pred_A"],
                    cell["pred_eff"],
                    b[0],
                    b[1],
                    cell["ci"]["probit"][0][1],
                    cell["ci"]["probit"][1][1],
                    cell["probit_A"][0],
                    cell["probit_A"][1],
                    e[0],
                    e[1],
                    cell["ci"]["probit_eff"][0][1],
                    cell["ci"]["probit_eff"][1][1],
                    cell["noise"]["corr_Ar_Dr"],
                ),
                flush=True,
            )
    groups = {}
    for group, members in GROUP_OF.items():
        have = [m for m in members if m in pooled]
        if not have:
            continue
        p = {
            key: np.concatenate([pooled[m][key] for m in have])
            for key in ("x", "xa", "xe", "y", "A", "Ar", "Dr", "fn")
        }
        p["n"] = int(len(p["y"]))
        groups[group] = summarize(p)
        groups[group]["members"] = have
        b = groups[group]["probit"]
        e = groups[group]["probit_eff"]
        print(
            "group %-12s n %6d obs %.3f pred %.3f eff %.3f | probit A' %+.2f %.2f [%.2f, %.2f] | A %+.2f %.2f | eff %+.2f %.2f"
            % (
                group,
                p["n"],
                groups[group]["obs"],
                groups[group]["pred"],
                groups[group]["pred_eff"],
                b[0],
                b[1],
                groups[group]["ci"]["probit"][0][1],
                groups[group]["ci"]["probit"][1][1],
                groups[group]["probit_A"][0],
                groups[group]["probit_A"][1],
                e[0],
                e[1],
            ),
            flush=True,
        )
    out = Path("lead_curve.json" if not ONLY else "lead_curve_partial.json")
    out.write_text(
        json.dumps(
            dict(
                edges=[str(e) for e in EDGES],
                where_edges=[str(e) for e in WHERE],
                models=models,
                groups=groups,
            ),
            indent=1,
        )
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
