"""Extra numbers for answers2.tex, from the same stored files as answers2_analysis.py (no model run).

1. content   Recency and use count in the name-agnostic term, each with the other held fixed:
             the difference of A (and of D, the control) between pairs where a is the more recent
             of the two and pairs where b is, within groups of equal use-count relation; and between
             pairs where a was used more often and pairs where it was used less often, within groups
             of equal recency relation. 95% intervals from 400 resamples of functions.
2. swap      How much of the gain in robustness comes from each term: every model's pairs scored
             with another model's spread sigma, and the reverse (mean Phi(A'_i / sigma)).

Run on the cluster login node, from the folder of answers2_analysis.py:
  python answers2_extra.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers2_analysis as AA  # noqa: E402

RA = AA.RA
RNG = np.random.default_rng(0)
BOOT = 400


def strat_diff(y, group, strata, use):
    """Weighted mean over strata of mean(y | group) - mean(y | not group), weights the smaller side."""
    num = den = 0.0
    for s in np.unique(strata[use]):
        m = use & (strata == s)
        g1, g0 = m & group, m & ~group
        n1, n0 = int(g1.sum()), int(g0.sum())
        if n1 < 10 or n0 < 10:
            continue
        w = min(n1, n0)
        num += w * (y[g1].mean() - y[g0].mean())
        den += w
    return num / den if den else np.nan


def boot(fn, stat):
    """Value and 95% interval of stat(index) over resamples of functions."""
    ids = np.unique(fn)
    rows = {f: np.nonzero(fn == f)[0] for f in ids}
    value = stat(np.arange(len(fn)))
    draws = []
    for _ in range(BOOT):
        pick = RNG.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([rows[f] for f in pick])
        draws.append(stat(idx))
    draws = np.array(draws, float)
    draws = draws[np.isfinite(draws)]
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
    return dict(value=float(value), lo=float(lo), hi=float(hi))


def content(c):
    fn, S, N = c["fn"], c["S"], c["N"]
    rec = c["ra"] < c["rb"]
    use_sign = np.sign(c["ua"] - c["ub"]).astype(int)
    more = c["ua"] > c["ub"]
    differ = c["ua"] != c["ub"]
    every = np.ones(len(S), bool)
    out = dict(n=int(len(S)), share_equal_uses=float((~differ).mean()))
    for name, y in (("A", S), ("D", N)):
        # Recency, use count held fixed (strata: a used more, as often, less often).
        out[name + "_recency"] = boot(
            fn, lambda i, y=y: strat_diff(y[i], rec[i], use_sign[i], every[i])
        )
        # Recency among the pairs whose two variables were used equally often.
        out[name + "_recency_equal"] = boot(
            fn,
            lambda i, y=y: (
                y[i][rec[i] & ~differ[i]].mean() - y[i][~rec[i] & ~differ[i]].mean()
            ),
        )
        # Use count, recency held fixed (strata: a the more recent or not).
        out[name + "_uses"] = boot(
            fn, lambda i, y=y: strat_diff(y[i], more[i], rec[i].astype(int), differ[i])
        )
        # Raw differences, for reference.
        out[name + "_recency_raw"] = float(y[rec].mean() - y[~rec].mean())
        out[name + "_uses_raw"] = float(y[more].mean() - y[differ & ~more].mean())
    return out


def pair_arrays(names):
    parts = []
    for k, name in enumerate(names):
        z = AA.routes_items(name)
        if z is None:
            continue
        u = RA.units(z)
        m = (
            np.isfinite(u["S_rand"])
            & np.isfinite(u["N_rand"])
            & np.isfinite(u["d_rand"])
        )
        parts.append((u["S_rand"][m], u["N_rand"][m]))
    if not parts:
        return None
    A = np.concatenate([p[0] for p in parts])
    Nr = np.concatenate([p[1] for p in parts])
    return A, float(Nr.std())


def pred(A, sigma):
    return float(AA.phi(A / sigma).mean())


def main():
    out = {"content": {}, "swap": {}}
    arrays = {}
    for label, names, kind in AA.GROUPS:
        rows = []
        for k, name in enumerate(names):
            z = AA.routes_items(name)
            if z is None:
                continue
            c = AA.cues(z, AA.pointer_items(name))
            if c is not None and c.get("rows") is not None:
                c["rows"]["fn"] = c["rows"]["fn"] + 100000 * k
                rows.append(c["rows"])
        if rows:
            pooled = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
            out["content"][label] = content(pooled)
            r = out["content"][label]
            print(
                "%-24s A rec %+.2f [%+.2f,%+.2f] eq %+.2f | A uses %+.2f [%+.2f,%+.2f] | D rec %+.2f [%+.2f,%+.2f] D uses %+.2f"
                % (
                    label,
                    r["A_recency"]["value"],
                    r["A_recency"]["lo"],
                    r["A_recency"]["hi"],
                    r["A_recency_equal"]["value"],
                    r["A_uses"]["value"],
                    r["A_uses"]["lo"],
                    r["A_uses"]["hi"],
                    r["D_recency"]["value"],
                    r["D_recency"]["lo"],
                    r["D_recency"]["hi"],
                    r["D_uses"]["value"],
                ),
                flush=True,
            )
        arrays[label] = pair_arrays(names)
    base = "StarCoder 17.5M"
    pairs = [(base, label) for label, _, _ in AA.GROUPS if label != base]
    pairs += [
        ("Llama 18.3M", "Llama 18.3M HD"),
        ("StarCoder 37.4M", "StarCoder 37.4M HD"),
    ]
    for x, y in pairs:
        if arrays.get(x) is None or arrays.get(y) is None:
            continue
        (Ax, sx), (Ay, sy) = arrays[x], arrays[y]
        own_x, own_y = pred(Ax, sx), pred(Ay, sy)
        y_with_sx, x_with_sy = pred(Ay, sx), pred(Ax, sy)
        total = own_y - own_x
        from_sigma = 0.5 * ((x_with_sy - own_x) + (own_y - y_with_sx))
        out["swap"]["%s -> %s" % (x, y)] = dict(
            pred_x=own_x,
            pred_y=own_y,
            x_with_sigma_y=x_with_sy,
            y_with_sigma_x=y_with_sx,
            total=total,
            from_sigma=from_sigma,
            from_A=total - from_sigma,
            sigma_x=sx,
            sigma_y=sy,
            A_x=float(Ax.mean()),
            A_y=float(Ay.mean()),
            A_x_positive=float((Ax > 0).mean()),
            A_y_positive=float((Ay > 0).mean()),
        )
        s = out["swap"]["%s -> %s" % (x, y)]
        print(
            "%-45s pred %.3f -> %.3f (+%.1f pts): from sigma %+.1f, from A' %+.1f | x with sigma_y %.3f, y with sigma_x %.3f"
            % (
                "%s -> %s" % (x, y),
                own_x,
                own_y,
                100 * total,
                100 * from_sigma,
                100 * (total - from_sigma),
                x_with_sy,
                y_with_sx,
            ),
            flush=True,
        )
    Path("answers2_extra.json").write_text(json.dumps(out, indent=1))
    print("wrote answers2_extra.json")


if __name__ == "__main__":
    main()
