"""The recency test, every model: what the order of two adjacent last uses does to A and D.

Reads <RUNS>/<name>/recency_items.npz (recency_move.py), pools the seeds of each model as in
answers2_analysis.py and resamples functions (the same function in every seed counts once) for
the 95% intervals. Writes recency_numbers.json.

  swap        A and D where a was used last minus where b was: the same lines, the two adjacent
              statements in the two orders (the causal effect of the order);
  closer      A where the earlier line was moved next to the later one, its order kept, minus the
              original code (pairs whose lines were apart): b's line moved closer to the decision
              (b more recent, still before a), or a's line moved closer;
  observed    in the original code of the same pairs, A where a was used last minus where b was
              (different pairs: the association, as in A3);
  order/cost  the swap effect with its two directions weighted equally, and half their difference
              (the cost of putting the two lines out of their written order);
  control     recency_placebo_items.npz, when present: two other adjacent statements swapped.
Also writes recency_by_distance.json: the order effect by the lines between the pair and the
decision, for the main sample and the control's.
"""

import os
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else f"/scratch/{os.environ['USER']}/om_runs/recency"
)
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "recency_numbers.json")
EXTRA = Path(__file__).resolve().parent.parent / "answers2" / "answers2_extra.json"
BOOT = 1000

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
TEXTS = ("orig", "keep", "swap")


def load(names, stem="recency"):
    parts = []
    for s, name in enumerate(names):
        path = RUNS / name / (stem + "_items.npz")
        if path.exists():
            z = dict(np.load(path))
            z["seed"] = np.full(len(z["f"]), s, dtype=np.int16)
            parts.append(z)
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def terms(z):
    A, D, P = {}, {}, {}
    for t in TEXTS + (("plac",) if "plac.z_a" in z else ()):
        p = z[t + ".z_a"] - z[t + ".z_b"]
        px = z[t + "_x.z_a"] - z[t + "_x.z_b"]
        A[t], D[t], P[t] = (p + px) / 2, (p - px) / 2, p
    return A, D, P


class Boot:
    """Means and 95% intervals, resampling functions."""

    def __init__(self, f, seed=0):
        self.fns = np.unique(f)
        self.index = {g: np.flatnonzero(f == g) for g in self.fns}
        rng = np.random.default_rng(seed)
        self.draws = [
            np.concatenate([self.index[g] for g in rng.choice(self.fns, len(self.fns))])
            for _ in range(BOOT)
        ]

    def mean(self, x, where=None):
        x = np.asarray(x, float)
        keep = np.ones(len(x), bool) if where is None else np.asarray(where, bool)
        if not keep.any():
            return None
        values = []
        for pick in self.draws:
            sel = pick[keep[pick]]
            if len(sel):
                values.append(float(np.mean(x[sel])))
        return dict(
            value=float(np.mean(x[keep])),
            lo=float(np.percentile(values, 2.5)),
            hi=float(np.percentile(values, 97.5)),
            n=int(keep.sum()),
        )

    def diff(self, x, y, wx, wy):
        """Mean of x over wx minus mean of y over wy (unpaired), resampled."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        values = []
        for pick in self.draws:
            sx, sy = pick[wx[pick]], pick[wy[pick]]
            if len(sx) and len(sy):
                values.append(float(np.mean(x[sx]) - np.mean(y[sy])))
        return dict(
            value=float(np.mean(x[wx]) - np.mean(y[wy])),
            lo=float(np.percentile(values, 2.5)),
            hi=float(np.percentile(values, 97.5)),
            n=int(wx.sum() + wy.sum()),
        )


def half(boot, x, wx, wy, sign):
    """(mean of x over wx + sign * mean of x over wy) / 2, the two subsets weighted equally;
    resampled by function."""
    x = np.asarray(x, float)
    values = []
    for pick in boot.draws:
        sx, sy = pick[wx[pick]], pick[wy[pick]]
        if len(sx) and len(sy):
            values.append(float((np.mean(x[sx]) + sign * np.mean(x[sy])) / 2))
    return dict(
        value=float((np.mean(x[wx]) + sign * np.mean(x[wy])) / 2),
        lo=float(np.percentile(values, 2.5)),
        hi=float(np.percentile(values, 97.5)),
        n=int(wx.sum() + wy.sum()),
    )


Boot.half = half


def directions(out, boot, A, D, moved_a, moved_b, prefix=""):
    """The swap effect in each direction, and the two directions combined. The swap puts the two
    lines out of their written order in one direction and back into it in the other: when b's line
    was written first (moved b), the text where a was used last is the written one. With a cost c
    of the reordering itself, the effect is r + c for moved b and r - c for moved a: their mean is
    the order effect r, and half their difference the cost c."""
    pick = lambda d: (
        np.where(moved_b, d["keep"], d["swap"]),
        np.where(moved_b, d["swap"], d["keep"]),
    )
    for term, d in (("A", A), ("D", D)):
        alast, blast = pick(d)
        eff = alast - blast
        out[prefix + "order_" + term] = boot.half(eff, moved_a, moved_b, +1)
        out[prefix + "cost_" + term] = boot.half(eff, moved_b, moved_a, -1)
        out[prefix + "swap_%s_moved_a" % term] = boot.mean(eff, moved_a)
        out[prefix + "swap_%s_moved_b" % term] = boot.mean(eff, moved_b)


def control(z):
    """The control run: the same kind of pairs (every pair of a function), kept when two other
    adjacent statements could be swapped. Their swap against the original code, near and far from
    the decision, and the swap of the lines of a and b on the same pairs."""
    A, D, _ = terms(z)
    moved_b = z["moved"] == "b"
    moved_a = ~moved_b
    boot = Boot(z["f"])
    near = z["plac_dist"] <= 3
    out = dict(
        pairs=int(len(z["f"])), functions=int(len(boot.fns)), near=int(near.sum())
    )
    for term, d in (("A", A), ("D", D)):
        diff = d["plac"] - d["orig"]
        out["control_" + term] = boot.mean(diff)
        out["control_%s_near" % term] = boot.mean(diff, near)
        out["control_%s_far" % term] = boot.mean(diff, ~near)
    directions(out, boot, A, D, moved_a, moved_b, prefix="same_")
    out["A_orig"] = boot.mean(A["orig"])
    return out


def agreement(main, ctl):
    """The original code is scored in both runs: largest difference of z(a) on the pairs both
    have (same seed, function, decision and b)."""
    key = lambda z, i: (
        int(z["seed"][i]),
        int(z["f"][i]),
        int(z["oi"][i]),
        str(z["b"][i]),
    )
    index = {key(main, i): i for i in range(len(main["f"]))}
    both = [
        (index[key(ctl, j)], j) for j in range(len(ctl["f"])) if key(ctl, j) in index
    ]
    if not both:
        return None
    i, j = map(np.array, zip(*both))
    return dict(
        pairs=len(both),
        max_dz=float(np.max(np.abs(main["orig.z_a"][i] - ctl["orig.z_a"][j]))),
    )


def by_distance(z):
    """The order effect on A (the two directions weighted equally) by the number of lines between
    the later of the two lines and the decision line: none (to_dec 1), one, two or more."""
    A, _, _ = terms(z)
    moved_b = z["moved"] == "b"
    moved_a = ~moved_b
    eff = np.where(moved_b, A["keep"] - A["swap"], A["swap"] - A["keep"])
    boot = Boot(z["f"])
    bins = (z["to_dec"] == 1, z["to_dec"] == 2, z["to_dec"] >= 3)
    return [boot.half(eff, moved_a & w, moved_b & w, +1) for w in bins], [
        float(np.mean(w)) for w in bins
    ]


def analyse(z):
    A, D, P = terms(z)
    moved_b = z["moved"] == "b"
    moved_a = ~moved_b
    pick = lambda d: (
        np.where(moved_b, d["keep"], d["swap"]),
        np.where(moved_b, d["swap"], d["keep"]),
    )
    A_alast, A_blast = pick(A)
    D_alast, D_blast = pick(D)
    P_alast, P_blast = pick(P)
    among = {t: z[t + ".among"] for t in TEXTS}
    am_alast, am_blast = (
        np.where(moved_b, among["keep"], among["swap"]),
        np.where(moved_b, among["swap"], among["keep"]),
    )
    apart = z["gap"] > 0
    boot = Boot(z["f"])
    out = dict(
        pairs=int(len(z["f"])),
        functions=int(len(boot.fns)),
        apart=int(apart.sum()),
        moved_a=int(moved_a.sum()),
        moved_b=int(moved_b.sum()),
    )
    out["A_orig"] = boot.mean(A["orig"])
    out["D_orig"] = boot.mean(D["orig"])
    out["swap_A"] = boot.mean(A_alast - A_blast)
    out["swap_D"] = boot.mean(D_alast - D_blast)
    out["swap_A_moved_a"] = boot.mean(A_alast - A_blast, moved_a)
    out["swap_A_moved_b"] = boot.mean(A_alast - A_blast, moved_b)
    out["swap_A_adjacent"] = boot.mean(A_alast - A_blast, ~apart)
    out["swap_A_apart"] = boot.mean(A_alast - A_blast, apart)
    out["swap_p"] = boot.mean(P_alast - P_blast)
    out["a_preferred_alast"] = boot.mean(P_alast > 0)
    out["a_preferred_blast"] = boot.mean(P_blast > 0)
    out["among_alast"] = boot.mean(am_alast)
    out["among_blast"] = boot.mean(am_blast)
    # Moving the earlier line next to the later one, the order kept.
    out["closer_A_b_moved"] = boot.mean(A["keep"] - A["orig"], apart & moved_b)
    out["closer_A_a_moved"] = boot.mean(A["keep"] - A["orig"], apart & moved_a)
    out["closer_D_b_moved"] = boot.mean(D["keep"] - D["orig"], apart & moved_b)
    out["closer_D_a_moved"] = boot.mean(D["keep"] - D["orig"], apart & moved_a)
    # Closer by distance (a's line closer minus b's line closer, halved) and the cost of moving a
    # line at all (minus their mean).
    closer = A["keep"] - A["orig"]
    out["distance_A"] = boot.half(closer, apart & moved_a, apart & moved_b, -1)
    out["move_cost_A"] = boot.half(-closer, apart & moved_a, apart & moved_b, +1)
    directions(out, boot, A, D, moved_a, moved_b)
    # The association in the original code of the same pairs.
    out["observed_A"] = boot.diff(A["orig"], A["orig"], moved_b, moved_a)
    out["observed_D"] = boot.diff(D["orig"], D["orig"], moved_b, moved_a)
    return out


def main():
    extra = json.load(open(EXTRA))["content"] if EXTRA.exists() else {}
    result, distance = {}, {}
    print(
        "%-24s %6s %5s | %-24s %-24s | %-22s %-22s | %s"
        % (
            "model",
            "pairs",
            "fns",
            "swap A",
            "swap D",
            "closer A (b moved)",
            "closer A (a moved)",
            "A3 association",
        )
    )
    for label, names, kind in GROUPS:
        z = load(names)
        if z is None:
            continue
        r = analyse(z)
        r["kind"] = kind
        r["seeds"] = int(len(np.unique(z["seed"])))
        if label in extra:
            r["a3_recency_A"] = extra[label]["A_recency"]
            r["a3_recency_D"] = extra[label]["D_recency"]
        zc = load(names, "recency_placebo")
        if zc is not None:
            r["control"] = control(zc)
            r["control"]["agreement"] = agreement(z, zc)
        cells, share = by_distance(z)
        distance[label] = dict(main=cells, main_share=share)
        if zc is not None:
            cells, share = by_distance(zc)
            distance[label].update(ctl=cells, ctl_share=share)
        result[label] = r
        fmt = lambda c: (
            "%+.2f [%+.2f, %+.2f]" % (c["value"], c["lo"], c["hi"]) if c else "-"
        )
        print(
            "%-24s %6d %5d | %-24s %-24s | %-22s %-22s | %s"
            % (
                label,
                r["pairs"],
                r["functions"],
                fmt(r["swap_A"]),
                fmt(r["swap_D"]),
                fmt(r["closer_A_b_moved"]),
                fmt(r["closer_A_a_moved"]),
                "%+.2f" % r["a3_recency_A"]["value"] if "a3_recency_A" in r else "-",
            )
        )
    fmt = lambda c: (
        "%+.2f [%+.2f, %+.2f]" % (c["value"], c["lo"], c["hi"]) if c else "-"
    )
    print()
    print(
        "%-24s | %-22s %-22s %-22s | %-22s %-22s"
        % (
            "model",
            "order A",
            "cost A (a/b lines)",
            "order D",
            "distance A",
            "move cost A",
        )
    )
    for label, r in result.items():
        print(
            "%-24s | %-22s %-22s %-22s | %-22s %-22s"
            % (
                label,
                fmt(r["order_A"]),
                fmt(r["cost_A"]),
                fmt(r["order_D"]),
                fmt(r["distance_A"]),
                fmt(r["move_cost_A"]),
            )
        )
    if any("control" in r for r in result.values()):
        print()
        print(
            "%-24s %5s | %-22s %-22s %-22s %-22s | %-22s %-22s | %s"
            % (
                "model",
                "pairs",
                "control A",
                "control A near",
                "control A far",
                "control D",
                "same pairs: order A",
                "cost A",
                "orig agreement",
            )
        )
        for label, r in result.items():
            c = r.get("control")
            if not c:
                continue
            g = c["agreement"]
            print(
                "%-24s %5d | %-22s %-22s %-22s %-22s | %-22s %-22s | %s"
                % (
                    label,
                    c["pairs"],
                    fmt(c["control_A"]),
                    fmt(c["control_A_near"]),
                    fmt(c["control_A_far"]),
                    fmt(c["control_D"]),
                    fmt(c["same_order_A"]),
                    fmt(c["same_cost_A"]),
                    "%d pairs, max |dz| %.1e" % (g["pairs"], g["max_dz"]) if g else "-",
                )
            )
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=1)
    near = OUT.with_name(OUT.stem.replace("numbers", "by_distance") + OUT.suffix)
    with open(near, "w") as fh:
        json.dump(distance, fh, indent=1)
    print("wrote", OUT, "and", near)


if __name__ == "__main__":
    main()
