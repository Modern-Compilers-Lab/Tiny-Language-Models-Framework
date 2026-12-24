"""Time the probit fits on one pooled group of models (light: numpy on ~10^4 pairs)."""

import sys
import time

import numpy as np

import lead_curve as L

group = sys.argv[1] if len(sys.argv) > 1 else "published"
table = dict((lab, n) for lab, n, k in L.A2.GROUPS)
parts = [L.pairs_of(L.load(table[m])) for m in L.GROUP_OF[group]]
p = {
    key: np.concatenate([q[key] for q in parts]) for key in ("x", "xa", "xe", "y", "fn")
}
print(group, "n", len(p["y"]), flush=True)
calls = {"ll": 0}
orig = L.loglik


def counted(*a):
    calls["ll"] += 1
    return orig(*a)


L.loglik = counted
ids, inv = np.unique(p["fn"], return_inverse=True)
rng = np.random.default_rng(0)
w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inv].astype(
    float
)
for tag, weights in (("full", None), ("resample", w)):
    for key in ("x", "xa", "xe"):
        calls["ll"] = 0
        t = time.time()
        c = L.probit(p[key], p["y"], weights)
        print(
            "%-8s %-3s coef %s loglik calls %4d  %.2fs"
            % (tag, key, np.round(c, 4), calls["ll"], time.time() - t),
            flush=True,
        )
