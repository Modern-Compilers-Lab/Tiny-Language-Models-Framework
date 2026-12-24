"""The transfer test in logits and in raw units, all pairs and equal-length pairs (read-only)."""

import sys

import numpy as np

sys.path.insert(0, ".")
import answers2_analysis as A  # noqa: E402

RA = A.RA


def run(names):
    rows = []
    for name in names:
        z = A.routes_items(name)
        units, start, n = A.pair_units(z)
        for p, i, a, b in units:
            s, k = start[i], n[i]
            t0, t1 = z["identity.c_tok"][s : s + k], z[p + ".c_tok"][s : s + k]
            pair_tokens = {int(t0[a]), int(t0[b]), int(t1[a]), int(t1[b])}
            keep = [
                c
                for c in range(k)
                if c not in (a, b)
                and t0[c] >= 0
                and t0[c] == t1[c]
                and int(t0[c]) not in pair_tokens
            ]
            if not keep:
                continue
            out = []
            for raw in (False, True):
                l0 = z["identity.c_logit"][s : s + k].astype(float)
                l1 = z[p + ".c_logit"][s : s + k].astype(float)
                if raw:
                    l0 = (l0 - z["identity.c_off"][s : s + k].astype(float)) * float(
                        z["identity.scale"][i]
                    )
                    l1 = (l1 - z[p + ".c_off"][s : s + k].astype(float)) * float(
                        z[p + ".scale"][i]
                    )
                if not (
                    np.all(np.isfinite(l0[keep + [a, b]]))
                    and np.all(np.isfinite(l1[keep + [a, b]]))
                ):
                    out = None
                    break
                r0, r1 = l0[keep].mean(), l1[keep].mean()
                m0, m1 = np.median(l0[keep]), np.median(l1[keep])
                da, db = (l1[a] - r1) - (l0[a] - r0), (l1[b] - r1) - (l0[b] - r0)
                dam, dbm = (l1[a] - m1) - (l0[a] - m0), (l1[b] - m1) - (l0[b] - m0)
                top = max(keep, key=lambda c: l0[c])
                dat, dbt = (
                    (l1[a] - l1[top]) - (l0[a] - l0[top]),
                    (l1[b] - l1[top]) - (l0[b] - l0[top]),
                )
                out += [da, db, dam, dbm, dat, dbt]
            if out is None:
                continue
            same = z["identity.c_len"][s + a] == z["identity.c_len"][s + b]
            sc = float(z[p + ".scale"][i]) / float(z["identity.scale"][i])
            rows.append(out + [same, len(keep), sc])
    return np.array(rows, float)


def stats(da, db):
    e = (da + db) / 2
    N = (db - da) / 2
    return "r %.3f  share %.3f  mean e %+.3f  sd e %.2f  sd N %.2f" % (
        np.corrcoef(db, -da)[0, 1],
        N.var() / (N.var() + e.var()),
        e.mean(),
        e.std(),
        N.std(),
    )


for label, names, _ in A.GROUPS:
    if A.ONLY and label not in A.ONLY:
        continue
    x = run(names)
    same = x[:, 12] > 0
    print(
        "==",
        label,
        "units",
        len(x),
        "same length",
        int(same.sum()),
        "| scale ratio sd %.3f" % x[:, 14].std(),
    )
    for units, off in (("logits", 0), ("raw", 6)):
        for ref, j in (("mean", 0), ("median", 2), ("top", 4)):
            da, db = x[:, off + j], x[:, off + j + 1]
            print("  %-6s %-6s all : %s" % (units, ref, stats(da, db)))
            print("  %-6s %-6s same: %s" % (units, ref, stats(da[same], db[same])))
    many = x[:, 13] >= 3
    print("  logits mean, >=3 bystanders:", stats(x[many, 0], x[many, 1]))
