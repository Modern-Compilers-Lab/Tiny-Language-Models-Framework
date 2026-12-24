"""Inspect the routes and pointer records of one model (read-only)."""

import os
import sys
from pathlib import Path

import numpy as np

run = sys.argv[1] if len(sys.argv) > 1 else "starcoder-codeparrot-lr3e-4"
R = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments-v3") / run / "routes"
P = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments") / run / "pointer"
for base in (R, P):
    print("==", base)
    for f in sorted(base.rglob("*"))[:40]:
        if f.is_file():
            print("  ", f.relative_to(base), f.stat().st_size)

rz = np.load(next(R.rglob("routes_items.npz")))
keys = list(rz.keys())
print("routes keys:", len(keys))
print(sorted({k.split(".", 1)[1] for k in keys if "." in k}))
print("views:", list(rz["views"]))
print(
    "identity items:",
    len(rz["identity.fn"]),
    "functions:",
    len(np.unique(rz["identity.fn"])),
)
print("fn sample:", rz["identity.fn"][:10], "occ sample:", rz["identity.occ"][:10])
pz_path = next(P.rglob("pointer_items.npz"), None)
if pz_path is not None:
    pz = np.load(pz_path)
    pk = list(pz.keys())
    print("pointer keys:", len(pk))
    print(sorted(pk)[:120])
