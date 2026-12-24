"""Where the time goes in lead_curve.summarize for one model: load, pairs, probit fits (counted)."""

import sys
import time

import numpy as np

import lead_curve as L

label = sys.argv[1] if len(sys.argv) > 1 else "StarCoder 17.5M HD"
names = dict((lab, n) for lab, n, k in L.A2.GROUPS + L.A2.CONTINUED)[label]
t0 = time.time()
u = L.load(names)
t1 = time.time()
p = L.pairs_of(u)
print(
    "%s: load %.1fs, pairs %.1fs, n %d" % (label, t1 - t0, time.time() - t1, p["n"]),
    flush=True,
)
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
t = time.time()
L.bins(p["x"], p["y"], w)
print("bins %.3fs" % (time.time() - t))
