"""Figures, tables and numbers of answers2.tex, the fourth version of the summary: the two terms
renamed (name-agnostic A, name-dependent D), the tests renamed (A1, A2, A3, D1; the old P3
removed), and a new section on why larger and high-diversity models are more robust.

A copy of make_answers_summary_v3.py. Only the figures whose labels name the terms are drawn
again; the others are those of the third version (figures_answers_summary_v3). New:
  content.pdf          3.4  A3: recency and use count, each with the other held fixed
  robustness.pdf       3.5  per model: A', sigma, D; the right variable preferred, measured and predicted
  interventions.pdf    3.5  the trainings that change D, and those that change A'/sigma
  robustness.tex       3.5  rows of the robustness table
The new numbers come from answers2_analysis.py and answers2_extra.py (answers2_numbers.json,
answers2_extra.json in ../answers2), computed from the same stored results.

Run: python make_answers2.py <output folder> [figure ...]
"""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RUNS = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments")
RUNS2 = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments-v2")
RUNS3 = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments-v3")
TRACER = Path(f"/scratch/{os.environ['USER']}/tt_runs/results")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures_answers2")
A2 = Path(__file__).resolve().parent.parent / "answers2"
ONLY = set(sys.argv[2:])
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW = OUT / "preview"
PREVIEW.mkdir(exist_ok=True)
REPO = (
    Path(__file__).resolve().parents[4]
    / "originals/other_models/experiments/robustness_to_variable_renaming"
)
sys.path.insert(0, str(REPO))
import routes_analysis as RA  # noqa: E402
from pointer_analysis import Items  # noqa: E402

BASE = "starcoder-codeparrot-lr3e-4"
BASELINE = {1: BASE + "-s1", 2: BASE, 3: BASE + "-s3", 4: BASE + "-s4"}
DIVERSE = {
    2: "starcoder-codeparrot-halfvar-s2",
    3: "starcoder-codeparrot-halfvar-s3",
    4: "starcoder-codeparrot-halfvar-s4",
}
# Every model of the summary: (label, folders (one per seed), trained here or published).
GROUPS = [
    ("StarCoder 17.5M", list(BASELINE.values()), "trained"),
    ("StarCoder 17.5M HD", list(DIVERSE.values()), "trained"),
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
WIDTH = 6.3
ORIGINAL, UNSEEN, SEEN, STABLE = "#9b9b97", "#eb6834", "#2a78d6", "#6250d6"
STRUCT, NAME = "#008300", "#e87ba4"
FIRST, SECOND = "#9a6ad6", "#1baf7a"  # before the name and after its first token
INK, MUTED, GRID, SOFT = "#1f1f1e", "#6b6a66", "#e6e5e1", "#d4d3ce"
MARK = {1: "o", 2: "s", 3: "^", 4: "D"}
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 7,
        "axes.labelsize": 8,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "legend.handlelength": 1.2,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)
NUMBERS = {"missing": {}}


def note(key, value):
    """Record a number for the text, rounded, and print it."""
    if isinstance(value, dict):
        value = {
            k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
            for k, v in value.items()
        }
    elif isinstance(value, (float, np.floating)):
        value = round(float(value), 4)
    NUMBERS[key] = value
    print("%-60s %s" % (key, value))


def missing(what, names):
    if names:
        NUMBERS["missing"][what] = sorted(
            set(NUMBERS["missing"].get(what, [])) | set(names)
        )
        print("missing for %s: %s" % (what, " ".join(names)))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.tick_params(axis="x" if axis == "y" else "y", length=0)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        PREVIEW / (Path(name).stem + ".png"),
        bbox_inches="tight",
        pad_inches=0.04,
        dpi=160,
    )
    plt.close(fig)
    print("wrote", name)


def bar(ax, x, values, color, width=0.62, fmt="{:.2f}", fontsize=7.0, horizontal=False):
    """A bar at the mean over seeds, one dot per seed, the mean printed past the bar."""
    seeds = sorted(values)
    vals = [values[s] for s in seeds]
    mean = float(np.mean(vals))
    if horizontal:
        ax.barh(x, mean, height=width, color=color, lw=0, zorder=2)
    else:
        ax.bar(x, mean, width=width, color=color, lw=0, zorder=2)
    for k, s in enumerate(seeds):
        off = (k - (len(seeds) - 1) / 2) * width * 0.24
        xy = (values[s], x + off) if horizontal else (x + off, values[s])
        ax.plot(*xy, MARK.get(s, "o"), ms=2.8, mfc=INK, mec="white", mew=0.45, zorder=4)
    span_ = ax.get_xlim() if horizontal else ax.get_ylim()
    pad = 0.025 * (span_[1] - span_[0])
    if horizontal:
        ax.text(
            max(vals) + pad,
            x,
            fmt.format(mean),
            va="center",
            ha="left",
            fontsize=fontsize,
            color=INK,
        )
    else:
        ax.text(
            x,
            max(vals) + pad,
            fmt.format(mean),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=INK,
        )
    return mean


def seed_legend(fig, seeds, **kw):
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=MARK[s],
            ms=3.6,
            mfc=INK,
            mec="white",
            mew=0.5,
            label="seed %d" % s,
        )
        for s in seeds
    ]
    fig.legend(handles=handles, **kw)


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def span(values):
    """'a-b' over seeds, for the text."""
    values = [v for v in values if v is not None]
    return dict(lo=min(values), hi=max(values), mean=float(np.mean(values)))


def short(label):
    return label.replace(" ", "_").replace(".", "")


# ----------------------------------------------------------------------------------------------
# One row per model, the seeds averaged: the layout of the figures over every model.


def available(test, what):
    """The groups with at least one seed for which test(name) holds, with those seeds."""
    out, lost = [], []
    for label, names, kind in GROUPS:
        have = [n for n in names if test(n)]
        lost += [n for n in names if n not in have]
        if have:
            out.append((label, have, kind))
    missing(what, lost)
    return out


def row_positions(groups):
    """y of each row, with a gap between the models trained here and the published ones."""
    ys, y, previous = [], 0.0, None
    for _, _, kind in groups:
        if previous is not None and kind != previous:
            y += 0.8
        ys.append(y)
        y += 1.0
        previous = kind
    return ys


def row_labels(ax, groups, ys, fontsize=6.6):
    ax.set_yticks(ys, [label for label, _, _ in groups], fontsize=fontsize)
    ax.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
    ax.tick_params(axis="y", length=0)


def dot(ax, x, y, color, open_=False, marker="o", ms=4.6, z=3):
    ax.plot(
        x,
        y,
        marker,
        ms=ms,
        mfc="white" if open_ else color,
        mec=color if open_ else "white",
        mew=0.9 if open_ else 0.6,
        zorder=z,
    )


def tick(ax, x, y, color=MUTED, height=0.56):
    ax.plot(
        [x, x],
        [y - height / 2, y + height / 2],
        color=color,
        lw=1.1,
        solid_capstyle="butt",
        zorder=2,
    )


def link(ax, a, b, y):
    ax.plot([a, b], [y, y], color=SOFT, lw=2.0, zorder=1, solid_capstyle="round")


def below(ax, points):
    """The axes-fraction y that lies the given number of points under the axes, so that a legend
    keeps its distance from the axis labels whatever the number of rows."""
    height = ax.get_position().height * ax.figure.get_figheight() * 72
    return -points / height


# ----------------------------------------------------------------------------------------------
# 3.3 The first token is chosen; the second is found


def continuation(name):
    return load_json(RUNS / name / "continuation/results/continuation.json")


def place_value(c, view, place, key):
    """key: accuracy, or first_choice / copy_score / share of the heads ranked for that place."""
    cell = c["views"][view][place]
    return cell["accuracy"] if key == "accuracy" else cell["heads"][place][key]


def second():
    groups = available(lambda n: continuation(n) is not None, "continuation")
    ys = row_positions(groups)
    panels = (
        ("(a) Copy score of\nthe best head", "copy_score"),
        ("(b) The heads' first\nchoice is right", "first_choice"),
        ("(c) The model\nis right", "accuracy"),
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 0.26 * len(groups) + 1.25),
        sharey=True,
        gridspec_kw=dict(wspace=0.12),
    )
    for ax, (title, key) in zip(axes, panels):
        for y, (label, names, _) in zip(ys, groups):
            per = {
                place: [
                    place_value(continuation(n), "samelen", place, key) for n in names
                ]
                for place in ("first", "second")
            }
            a, b = float(np.mean(per["first"])), float(np.mean(per["second"]))
            link(ax, a, b, y)
            dot(ax, a, y, FIRST)
            dot(ax, b, y, SECOND)
            note(
                "second.%s.%s" % (key, short(label)),
                dict(
                    first=a,
                    second=b,
                    first_lo=min(per["first"]),
                    first_hi=max(per["first"]),
                    second_lo=min(per["second"]),
                    second_hi=max(per["second"]),
                    seeds=len(names),
                ),
            )
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        ax.set_title(title, fontsize=7.4)
        grid(ax, "x")
    for label, names, _ in groups:
        # The heads' share of their attention on the candidates that goes to the right variable.
        per = {
            place: [
                place_value(continuation(n), "samelen", place, "share") for n in names
            ]
            for place in ("first", "second")
        }
        note(
            "second.share.%s" % short(label),
            dict(
                first=float(np.mean(per["first"])),
                second=float(np.mean(per["second"])),
                second_lo=min(per["second"]),
                second_hi=max(per["second"]),
            ),
        )
    row_labels(axes[0], groups, ys)
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc=FIRST,
            mec="white",
            label="before the name (first token)",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc=SECOND,
            mec="white",
            label="after its first token (second token)",
        ),
    ]
    axes[1].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, below(axes[1], 16)),
        ncol=2,
        borderaxespad=0,
    )
    save(fig, "second.pdf")


POINTER_CACHE = {}


def decision_measures(name, view="samelen", k=3):
    """At the decision (the token before a variable), from the pointer records of a model: the
    attention of its k copy heads (mean over the heads) on the earlier occurrences of every
    variable, at control positions (before a token that is not a variable) and under uniform
    attention; its division among the variables; and the accuracy under edits of that attention.
    Items with at least two variables."""
    key = (name, view, k)
    if key in POINTER_CACHE:
        return POINTER_CACHE[key]
    path = RUNS / name / "pointer/results/pointer_items.npz"
    if not path.exists():
        POINTER_CACHE[key] = None
        return None
    z = np.load(path)
    heads = [tuple(int(v) for v in h) for h in z["heads"][:k]]
    names = [str(v) for v in z["interventions"]]
    ks = [int(v) for v in z["ks"]]
    it = Items(z, view)
    att = it["c_att"].astype(np.float32)
    a = np.mean([att[:, l, h] for l, h in heads], 0)
    on = np.bincount(it.item_of, weights=a, minlength=it.n)
    occ = np.bincount(it.item_of, weights=it["c_n_occ"], minlength=it.n)
    base = occ / (it["q"] + 1)
    xa = z[view + ".x_var_att"].astype(np.float32)
    ctl = np.mean([xa[:, l, h] for l, h in heads], 0)
    multi = it.n_cand >= 2
    A = it.padded(a, np.nan)
    S = A / np.nansum(A, 1)[:, None]
    rows = np.arange(it.n)
    gold = S[rows, it.gold_c]
    other = S.copy()
    other[rows, it.gold_c] = np.nan
    best_other = np.nanmax(np.where(np.isnan(other), -1, other), 1)
    srt = -np.sort(-np.nan_to_num(S, nan=-1), 1)
    top = np.nanargmax(np.nan_to_num(A, nan=-1), 1)
    L = it.padded(it["c_logit"].astype(np.float32), -np.inf)
    choice = np.argmax(L, 1)
    ki = ks.index(k)
    edits = {
        nm: float(it["int_right"][multi, ki, i].mean()) for i, nm in enumerate(names)
    }
    out = dict(
        n=int(multi.sum()),
        n_control=int(len(ctl)),
        on_vars=float(on[multi].mean()),
        control=float(ctl.mean()),
        uniform_context=float(base[multi].mean()),
        right=float(gold[multi].mean()),
        best_other=float(best_other[multi].mean()),
        even=float((1 / it.n_cand[multi]).mean()),
        ratio_top2=float((srt[:, 1] / srt[:, 0])[multi].mean()),
        heads_top_right=float((top == it.gold_c)[multi].mean()),
        heads_top_is_choice=float((top == choice)[multi].mean()),
        right_among=float((choice == it.gold_c)[multi].mean()),
        accuracy=float(it["right"][multi].mean()),
        **{"edit_" + nm: v for nm, v in edits.items()},
    )
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 999)):
        g = multi & (it.n_cand >= lo) & (it.n_cand <= hi)
        if g.sum():
            out["by_n.%d-%d" % (lo, hi)] = dict(
                n=int(g.sum()),
                right=float(gold[g].mean()),
                best_other=float(best_other[g].mean()),
                even=float((1 / it.n_cand[g]).mean()),
            )
    POINTER_CACHE[key] = out
    return out


def decision():
    groups = available(lambda n: decision_measures(n) is not None, "pointer")
    ys = row_positions(groups)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 0.26 * len(groups) + 1.5),
        sharey=True,
        gridspec_kw=dict(wspace=0.1),
    )
    a, b, c = axes
    for y, (label, names, _) in zip(ys, groups):
        per = [decision_measures(n) for n in names]
        m = {
            key: float(np.mean([p[key] for p in per]))
            for key in per[0]
            if not key.startswith("by_n")
        }
        for view in ("identity",):
            orig = [decision_measures(n, view) for n in names]
            m.update(
                {
                    "identity." + key: float(np.mean([p[key] for p in orig]))
                    for key in (
                        "on_vars",
                        "control",
                        "uniform_context",
                        "right",
                        "best_other",
                        "even",
                        "ratio_top2",
                        "heads_top_right",
                        "accuracy",
                        "edit_varsonly",
                        "edit_mix25",
                        "edit_oracle",
                    )
                }
            )
        note(
            "decision.%s" % short(label),
            dict(
                m,
                seeds=len(names),
                **{
                    "%s_lo" % k: min(p[k] for p in per)
                    for k in (
                        "on_vars",
                        "control",
                        "right",
                        "best_other",
                        "accuracy",
                        "edit_mix25",
                        "edit_varsonly",
                        "edit_oracle",
                    )
                },
                **{
                    "%s_hi" % k: max(p[k] for p in per)
                    for k in (
                        "on_vars",
                        "control",
                        "right",
                        "best_other",
                        "accuracy",
                        "edit_mix25",
                        "edit_varsonly",
                        "edit_oracle",
                    )
                },
            ),
        )
        per12 = [decision_measures(n, k=12) for n in names]
        note(
            "decision12.%s" % short(label),
            {
                key: float(np.mean([p[key] for p in per12]))
                for key in (
                    "on_vars",
                    "right",
                    "best_other",
                    "accuracy",
                    "edit_varsonly",
                    "edit_mix25",
                    "edit_mix50",
                    "edit_oracle",
                )
            },
        )
        for p, n in zip(per, names):
            note(
                "decision.by_n.%s" % n,
                {
                    k: "%.2f/%.2f/%.2f n=%d"
                    % (v["right"], v["best_other"], v["even"], v["n"])
                    for k, v in p.items()
                    if k.startswith("by_n")
                },
            )
        # (a) on the variables: at the decision, at control positions, under uniform attention.
        tick(a, m["uniform_context"], y)
        link(a, m["control"], m["on_vars"], y)
        dot(a, m["control"], y, ORIGINAL)
        dot(a, m["on_vars"], y, FIRST)
        # (b) its division among the variables.
        tick(b, m["even"], y)
        link(b, m["best_other"], m["right"], y)
        dot(b, m["best_other"], y, FIRST, open_=True)
        dot(b, m["right"], y, FIRST)
        # (c) accuracy as is, without the attention outside the variables, and with a quarter of
        # the attention moved onto the right variable.
        link(c, m["accuracy"], m["edit_mix25"], y)
        dot(c, m["accuracy"], y, ORIGINAL)
        dot(c, m["edit_varsonly"], y, INK, open_=True, marker="D", ms=3.4, z=4)
        dot(c, m["edit_mix25"], y, FIRST)
    titles = (
        ("(a) Attention on\nthe variables", "attention of the copy heads"),
        ("(b) How it is divided\namong them", "share of that attention"),
        ("(c) The model is right,\nafter an edit", "share of the items"),
    )
    for ax, (title, xlabel) in zip(axes, titles):
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel(xlabel, fontsize=6.8, labelpad=2)
        grid(ax, "x")
    row_labels(a, groups, ys)
    legends = (
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=FIRST,
                mec="white",
                label="before a variable",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=ORIGINAL,
                mec="white",
                label="before another token",
            ),
            Line2D(
                [],
                [],
                color=MUTED,
                lw=1.1,
                marker="|",
                ms=0,
                label="uniform over the context",
            ),
        ],
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=FIRST,
                mec="white",
                label="the right variable",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc="white",
                mec=FIRST,
                mew=0.9,
                label="the best other one",
            ),
            Line2D([], [], color=MUTED, lw=1.1, label="an even split"),
        ],
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=ORIGINAL,
                mec="white",
                label="as is",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="D",
                ms=3.4,
                mfc="white",
                mec=INK,
                mew=0.9,
                label="only on the variables",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=FIRST,
                mec="white",
                label="a quarter moved to\nthe right variable",
            ),
        ],
    )
    for ax, handles in zip(axes, legends):
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(-0.02, below(ax, 30)),
            fontsize=6.2,
            ncol=1,
            handlelength=1.0,
            borderaxespad=0,
        )
    save(fig, "decision.pdf")


# ----------------------------------------------------------------------------------------------
# 2 The paper's protocol on every model


def fmt(values, digits=2, scale=1.0, percent=False):
    """A value or a range over seeds, for a LaTeX table."""
    values = [scale * v for v in values if v is not None]
    if not values:
        return "--"
    f = "%%.%df" % digits
    lo, hi = min(values), max(values)
    text = f % lo if f % lo == f % hi else (f % lo) + "--" + (f % hi)
    return text.replace("--", "--") + ("\\%" if percent else "")


def suite_cell(name):
    root = RUNS / name / "suite"
    first = load_json(root / "firsterror/results/metrics.json")
    force = load_json(root / "force/results/metrics.json")
    mean = load_json(root / "mean/results/metrics.json")
    detail = load_json(root / "mean/results/meanablate.json")
    if not (first and force and mean and detail):
        return None
    kmax = max(
        int(k[6:].split("_")[0])
        for k in mean
        if k.startswith("mean_k") and k.endswith("_ood") and "random" not in k
    )
    # The forcing control of the paper's protocol takes the other heads of the copy heads' layers;
    # record their rank among the copy heads (in models with three heads per layer they are often
    # the next copy heads, which write as well when forced).
    detail_force = load_json(root / "force/results/force.json")
    rank = {
        (r["layer"], r["head"]): i + 1
        for i, r in enumerate(detail_force["ranked_top16"])
    }
    other = [rank.get(tuple(h)) for h in detail_force["by_k"]["3"]["random_heads"]]
    return dict(
        original=detail["base_acc_id"],
        unseen=detail["base_acc_ood"],
        first=first["first_error_start_share"],
        c2i=first["c2i"],
        force_copy=force["force_3_copy_this_rescue"],
        force_random=force["force_3_random_this_rescue"],
        force_random_ranks=str(other),
        force12_copy=force["force_12_copy_this_rescue"],
        force12_random=force["force_12_random_this_rescue"],
        failures=force["force_failures"],
        mean3=mean["mean_k3_ood"],
        mean3_random=mean["mean_k3_random_ood"],
        kmax=kmax,
        meanmax=mean["mean_k%d_ood" % kmax],
        meanmax_random=mean["mean_k%d_random_ood" % kmax],
    )


def suite():
    groups = available(lambda n: suite_cell(n) is not None, "suite")
    lines = []
    previous = None
    for label, names, kind in groups:
        cells = [suite_cell(n) for n in names]
        get = lambda key: [c[key] for c in cells]  # noqa: E731
        note(
            "suite.%s" % short(label),
            {
                k: (span(get(k)) if isinstance(cells[0][k], float) else cells[0][k])
                for k in cells[0]
            },
        )
        if previous is not None and kind != previous:
            lines.append("\\midrule")
        previous = kind
        kmax = cells[0]["kmax"]
        lines.append(
            " & ".join(
                [
                    label.replace("_", "\\_"),
                    fmt(get("original")),
                    fmt(get("unseen")),
                    fmt(get("first"), 0, 100, True),
                    fmt(get("force_copy"), 0, 100, True),
                    fmt(get("mean3")),
                    fmt(get("mean3_random")),
                    fmt(get("meanmax"), 3) + ("" if kmax == 15 else " (%d)" % kmax),
                ]
            )
            + " \\\\"
        )
    (OUT / "suite.tex").write_text("\n".join(lines) + "\n")
    print("wrote suite.tex")


# ----------------------------------------------------------------------------------------------
# 3.1 Seen and unseen names

BANDS = (
    (0, 1e4, "<10$^4$"),
    (1e4, 1e5, "10$^4$"),
    (1e5, 1e6, "10$^5$"),
    (1e6, 1e7, "10$^6$"),
    (1e7, 1e13, "$\\geq$10$^7$"),
)
VIEWS = (
    ("identity", "original names", ORIGINAL),
    ("id_to_id", "seen names", SEEN),
    ("samelen", "unseen names", UNSEEN),
)


def items(name):
    data = load_json(RUNS / name / "items/results/rolematch.json")
    if data is None:
        return None
    rows = data["rows"]
    out = {}
    for view, _, _ in VIEWS:
        out[view, "right"] = np.array([r[view]["right"] for r in rows], dtype=float)
        out[view, "token_count"] = np.array(
            [r[view]["token_count"] for r in rows], dtype=float
        )
        out[view, "name_count"] = np.array(
            [r[view]["name_count"] for r in rows], dtype=float
        )
    return out


ITEMS_CACHE = {}


def cached_items(name):
    if name not in ITEMS_CACHE:
        ITEMS_CACHE[name] = items(name)
    return ITEMS_CACHE[name]


def matched_gap(d, view, ref="samelen", minimum=50):
    """Accuracy of a naming minus that of unseen names, within groups of items whose name starts
    with a token of the same training frequency (weighted by the items of the group)."""
    num = den = 0.0
    for lo, hi, _ in BANDS:
        mv = (d[view, "token_count"] >= lo) & (d[view, "token_count"] < hi)
        mr = (d[ref, "token_count"] >= lo) & (d[ref, "token_count"] < hi)
        if mv.sum() >= minimum and mr.sum() >= minimum:
            w = mv.sum() + mr.sum()
            num += w * (d[view, "right"][mv].mean() - d[ref, "right"][mr].mean())
            den += w
    return num / den if den else float("nan")


def seen_unseen():
    groups = available(lambda n: cached_items(n) is not None, "items")
    if not groups:
        return
    ys = row_positions(groups)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH * 0.86, 0.26 * len(groups) + 1.3),
        sharey=True,
        gridspec_kw=dict(wspace=0.12, width_ratios=[1.0, 0.9]),
    )
    for y, (label, names, _) in zip(ys, groups):
        per = {
            view: [cached_items(n)[view, "right"].mean() for n in names]
            for view, _, _ in VIEWS
        }
        means = {view: float(np.mean(v)) for view, v in per.items()}
        link(a, min(means.values()), max(means.values()), y)
        dot(a, means["identity"], y, ORIGINAL)
        dot(a, means["samelen"], y, UNSEEN)
        # Seen names as a ring, so that it shows when it falls on the unseen names.
        a.plot(
            means["id_to_id"], y, "o", ms=6.4, mfc="none", mec=SEEN, mew=1.0, zorder=4
        )
        gaps = {
            view: [matched_gap(cached_items(n), view) for n in names]
            for view in ("identity", "id_to_id")
        }
        plain = {
            view: [
                cached_items(n)[view, "right"].mean()
                - cached_items(n)["samelen", "right"].mean()
                for n in names
            ]
            for view in ("identity", "id_to_id")
        }
        g = {view: float(np.nanmean(v)) for view, v in gaps.items()}
        link(b, min(0, *g.values()), max(0, *g.values()), y)
        dot(b, g["identity"], y, ORIGINAL)
        dot(b, g["id_to_id"], y, SEEN)
        top = {}
        for n in names:
            d = cached_items(n)
            m = d["id_to_id", "name_count"] >= 1e4
            top[n] = dict(
                share=float(m.mean()),
                right=float(d["id_to_id", "right"][m].mean()) if m.any() else None,
            )
        note(
            "seen.%s" % short(label),
            dict(
                seeds=len(names),
                n=int(len(cached_items(names[0])["samelen", "right"])),
                **{"%s" % v: means[v] for v in means},
                **{"%s_lo" % v: min(per[v]) for v in per},
                **{"%s_hi" % v: max(per[v]) for v in per},
                matched_original=g["identity"],
                matched_seen=g["id_to_id"],
                matched_original_lo=min(gaps["identity"]),
                matched_original_hi=max(gaps["identity"]),
                matched_seen_lo=min(gaps["id_to_id"]),
                matched_seen_hi=max(gaps["id_to_id"]),
                plain_original=float(np.mean(plain["identity"])),
                plain_seen=float(np.mean(plain["id_to_id"])),
                common_share=float(np.mean([t["share"] for t in top.values()])),
                common_right=float(
                    np.mean(
                        [t["right"] for t in top.values() if t["right"] is not None]
                    )
                )
                if any(t["right"] is not None for t in top.values())
                else None,
            ),
        )
        for n in names:
            d = cached_items(n)
            note(
                "seen.bands.%s" % n,
                {
                    label_.replace("$", "").replace("\\geq", ">="): "%s/%s/%s"
                    % tuple(
                        (
                            "%.2f(%d)"
                            % (
                                d[v, "right"][
                                    (d[v, "token_count"] >= lo)
                                    & (d[v, "token_count"] < hi)
                                ].mean(),
                                (
                                    (d[v, "token_count"] >= lo)
                                    & (d[v, "token_count"] < hi)
                                ).sum(),
                            )
                            if (
                                (d[v, "token_count"] >= lo) & (d[v, "token_count"] < hi)
                            ).sum()
                            else "-"
                        )
                        for v, _, _ in VIEWS
                    )
                    for lo, hi, label_ in BANDS
                },
            )
    a.set_xlim(0, 1.0)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    a.set_title("(a) Accuracy at the first token", fontsize=7.4)
    a.set_xlabel("share of the items right", fontsize=6.8, labelpad=2)
    grid(a, "x")
    b.axvline(0, color=MUTED, lw=0.6, zorder=1)
    b.set_xlim(-0.11, 0.32)
    b.set_xticks([-0.1, 0, 0.1, 0.2, 0.3], ["−0.1", "0", "0.1", "0.2", "0.3"])
    b.set_title(
        "(b) Above unseen names, at the\nsame first-token frequency", fontsize=7.4
    )
    b.set_xlabel("difference in accuracy", fontsize=6.8, labelpad=2)
    grid(b, "x")
    row_labels(a, groups, ys)
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc=ORIGINAL,
            mec="white",
            label="original names",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=6.4,
            mfc="none",
            mec=SEEN,
            mew=1.0,
            label="seen names",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc=UNSEEN,
            mec="white",
            label="unseen names",
        ),
    ]
    a.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.02, below(a, 30)),
        fontsize=6.4,
        ncol=3,
        borderaxespad=0,
        columnspacing=1.0,
    )
    save(fig, "seen_unseen.pdf")


# ----------------------------------------------------------------------------------------------
# 3.2 Finding and writing


def stabletok(name):
    return load_json(RUNS / name / "stabletok/results/stabletok.json")


def forcing():
    groups = available(lambda n: stabletok(n) is not None, "stabletok")
    if not groups:
        return
    ys = row_positions(groups)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH * 0.86, 0.26 * len(groups) + 1.3),
        sharey=True,
        gridspec_kw=dict(wspace=0.12, width_ratios=[1.0, 0.7]),
    )
    for y, (label, names, _) in zip(ys, groups):
        st = [stabletok(n) for n in names]
        val = lambda view, key: [s["views"][view]["repair"]["3"][key] for s in st]  # noqa: E731
        m = {
            (view, key): float(np.mean(val(view, key)))
            for view in ("samelen", "stable")
            for key in ("copy", "random")
        }
        absent = {
            view: [1 - s["views"][view]["same_token_share"]["failure"] for s in st]
            for view in ("samelen", "stable")
        }
        link(a, m["samelen", "random"], m["stable", "copy"], y)
        dot(a, m["samelen", "random"], y, UNSEEN, open_=True)
        dot(a, m["stable", "random"], y, STABLE, open_=True, marker="D", ms=3.6)
        dot(a, m["samelen", "copy"], y, UNSEEN)
        dot(a, m["stable", "copy"], y, STABLE, marker="D", ms=4.0)
        am = {view: float(np.mean(v)) for view, v in absent.items()}
        link(b, am["stable"], am["samelen"], y)
        dot(b, am["samelen"], y, UNSEEN)
        dot(b, am["stable"], y, STABLE, marker="D", ms=4.0)
        note(
            "forcing.%s" % short(label),
            dict(
                seeds=len(names),
                **{"%s_%s" % k: v for k, v in m.items()},
                **{
                    "%s_%s_lo" % (view, key): min(val(view, key))
                    for view in ("samelen", "stable")
                    for key in ("copy", "random")
                },
                **{
                    "%s_%s_hi" % (view, key): max(val(view, key))
                    for view in ("samelen", "stable")
                    for key in ("copy", "random")
                },
                absent_unseen=am["samelen"],
                absent_stable=am["stable"],
                absent_unseen_lo=min(absent["samelen"]),
                absent_unseen_hi=max(absent["samelen"]),
                failures=[s["views"]["samelen"]["groups"]["failure"]["n"] for s in st],
                failures_stable=[
                    s["views"]["stable"]["groups"]["failure"]["n"] for s in st
                ],
                repair12_copy=float(
                    np.mean([s["views"]["samelen"]["repair"]["12"]["copy"] for s in st])
                ),
                repair12_random=float(
                    np.mean(
                        [s["views"]["samelen"]["repair"]["12"]["random"] for s in st]
                    )
                ),
            ),
        )
    a.set_xlim(-0.02, 1.02)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    a.set_title(
        "(a) Failures repaired by forcing\nthree heads onto the name", fontsize=7.4
    )
    a.set_xlabel("share of the failures", fontsize=6.8, labelpad=2)
    grid(a, "x")
    b.set_xlim(-0.02, 0.5)
    b.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "", "0.2", "", "0.4"])
    b.set_title("(b) Right token absent\nfrom the earlier occurrences", fontsize=7.4)
    b.set_xlabel("share of the failures", fontsize=6.8, labelpad=2)
    grid(b, "x")
    row_labels(a, groups, ys)
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc=UNSEEN,
            mec="white",
            label="copy heads, unseen names",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="D",
            ms=4.0,
            mfc=STABLE,
            mec="white",
            label="copy heads, stable tokens",
        ),
        # The paper's control: other heads of the copy heads' layers (circuits.random_controls).
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4.6,
            mfc="white",
            mec=UNSEEN,
            mew=0.9,
            label="other heads of their layers, unseen names",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="D",
            ms=3.6,
            mfc="white",
            mec=STABLE,
            mew=0.9,
            label="other heads of their layers, stable tokens",
        ),
    ]
    a.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.02, below(a, 30)),
        fontsize=6.4,
        ncol=2,
        borderaxespad=0,
        columnspacing=1.0,
    )
    save(fig, "forcing.pdf")


# ----------------------------------------------------------------------------------------------
# 3.4 Two routes


def routes_items(name):
    """The routes records of a model: the run with the sharper tests (experiments-v3) when it
    exists, else the first run."""
    for root in (RUNS3, RUNS):
        path = root / name / "routes/results/routes_items.npz"
        if path.exists():
            return dict(np.load(path))
    return None


UNITS_CACHE = {}


def pooled_units(names):
    key = tuple(names)
    if key in UNITS_CACHE:
        return UNITS_CACHE[key]
    parts = []
    for k, name in enumerate(names):
        z = routes_items(name)
        if z is None:
            continue
        u = RA.units(z)
        u["model"] = np.full(len(u["S"]), k)
        u["fn"] = u["fn"] + 100000 * k
        parts.append(u)
    out = (
        {key_: np.concatenate([p[key_] for p in parts]) for key_ in parts[0]}
        if parts
        else None
    )
    UNITS_CACHE[key] = out
    return out


def route_groups():
    return available(
        lambda n: (
            (RUNS3 / n / "routes/results/routes_items.npz").exists()
            or (RUNS / n / "routes/results/routes_items.npz").exists()
        ),
        "routes",
    )


def routes():
    groups = route_groups()
    if not groups:
        print("routes: no results yet")
        return
    fig, b = plt.subplots(figsize=(WIDTH * 0.62, 0.26 * len(groups) + 1.4))
    main = pooled_units(list(BASELINE.values()))
    if main is not None:
        for k, c in enumerate(RA.by_bins(main, "d_context")):
            note(
                "routes.bins.%d" % k,
                dict(
                    lo=c["lo"],
                    hi=c["hi"],
                    n=c["n"],
                    b_exch=c["exchanged"]["b"],
                    b_orig=c["orig"]["b"],
                    a_exch=c["exchanged"]["a"],
                    a_orig=c["orig"]["a"],
                    N=c["N"],
                    S=c["S"],
                ),
            )
    ys = row_positions(groups)
    for y, (label, names, _) in zip(ys, groups):
        u = pooled_units(names)
        fn = u["fn"]
        S, N = RA.cluster_mean(u["S"], fn), RA.cluster_mean(u["N"], fn)
        Sa, Na = RA.cluster_mean(u["S_att"], fn), RA.cluster_mean(u["N_att"], fn)
        b.barh(y - 0.2, S["mean"], height=0.36, color=STRUCT, lw=0, zorder=2)
        b.barh(
            y - 0.2, N["mean"], height=0.36, left=S["mean"], color=NAME, lw=0, zorder=2
        )
        b.barh(
            y + 0.2, Sa["mean"], height=0.36, color=STRUCT, lw=0, alpha=0.45, zorder=2
        )
        b.barh(
            y + 0.2,
            Na["mean"],
            height=0.36,
            left=Sa["mean"],
            color=NAME,
            lw=0,
            alpha=0.45,
            zorder=2,
        )
        b.text(
            S["mean"] + N["mean"] + 0.1,
            y - 0.2,
            "%.1f + %.1f" % (S["mean"], N["mean"]),
            va="center",
            fontsize=5.8,
            color=INK,
        )
        b.text(
            Sa["mean"] + Na["mean"] + 0.1,
            y + 0.2,
            "%.1f + %.1f" % (Sa["mean"], Na["mean"]),
            va="center",
            fontsize=5.8,
            color=MUTED,
        )
        per_seed = [
            RA.cluster_mean(pooled_units([n])["S"], pooled_units([n])["fn"])["mean"]
            for n in names
        ]
        per_seed_N = [
            RA.cluster_mean(pooled_units([n])["N"], pooled_units([n])["fn"])["mean"]
            for n in names
        ]
        note(
            "routes.terms.%s" % short(label),
            dict(
                n=int(len(u["S"])),
                S=S["mean"],
                S_lo=S["lo"],
                S_hi=S["hi"],
                N=N["mean"],
                N_lo=N["lo"],
                N_hi=N["hi"],
                S_seed_lo=min(per_seed),
                S_seed_hi=max(per_seed),
                N_seed_lo=min(per_seed_N),
                N_seed_hi=max(per_seed_N),
                S_att=Sa["mean"],
                N_att=Na["mean"],
                name_share=N["mean"] / (S["mean"] + N["mean"]),
                name_share_att=Na["mean"] / (Sa["mean"] + Na["mean"])
                if Sa["mean"] + Na["mean"]
                else None,
                b_orig=float((u["choice_orig"] == 1).mean()),
                b_exch=float((u["choice_exch"] == 1).mean()),
                a_orig=float((u["choice_orig"] == 0).mean()),
                a_exch=float((u["choice_exch"] == 0).mean()),
                a_unseen=float((u["choice_unseen"] == 0).mean()),
                corr_S_unseen=RA.corr(u["S"], u["d_unseen"]),
                corr_N_context=RA.corr(u["N"], u["d_context"]),
                same_len=float(u["same_len"].mean()),
            ),
        )
    b.set_yticks(ys, [g[0] for g in groups], fontsize=6.6)
    b.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
    b.tick_params(axis="y", length=0)
    b.axvline(0, color=MUTED, lw=0.6)
    b.set_xlabel("preference for a over b: name-agnostic A + name-dependent D")
    b.set_title("The two terms, per model")
    b.legend(
        handles=[
            Patch(facecolor=STRUCT, lw=0, label="name-agnostic term A"),
            Patch(facecolor=NAME, lw=0, label="name-dependent term D"),
            Patch(facecolor=MUTED, lw=0, alpha=0.9, label="upper bar: output (logits)"),
            Patch(
                facecolor=MUTED,
                lw=0,
                alpha=0.35,
                label="lower bar: copy heads (log attention)",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.35, below(b, 30)),
        fontsize=6.2,
        ncol=2,
    )
    grid(b, "x")
    save(fig, "routes.pdf")


def binned(ax, x, y, color, label, bins=12):
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    mx = [x[(x >= lo) & (x <= hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    my = [y[(x >= lo) & (x <= hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    ax.plot(mx, my, color=color, lw=1.5, marker="o", ms=2.6, label=label, zorder=3)
    return mx, my


def test_numbers(units, prefix):
    """The tests of the definition on pooled units, in logits."""
    fn = units["fn"]
    out = dict(
        n=int(len(units["S"])),
        S=float(np.nanmean(units["S"])),
        N=float(np.nanmean(units["N"])),
        S_rand=float(np.nanmean(units["S_rand"]))
        if np.isfinite(units["S_rand"]).any()
        else None,
        invariance=RA.corr(units["S"], units["S_rand"]),
        invariance_slope=RA.slope(units["S"], units["S_rand"]),
        invariance2=RA.corr(units["S"], units["S_rerand"]),
        invariance_mean=RA.corr(units["S"], (units["S_rand"] + units["S_rerand"]) / 2),
        retest=RA.corr(units["S_rand"], units["S_rerand"]),
        unseen=RA.corr(units["S"], units["d_unseen"]),
        context_all=RA.corr(units["N"], units["d_context"]),
        context_pair=RA.corr(units["N"], units["d_pair_hidden"]),
        context_pair_slope=RA.slope(units["d_pair_hidden"], units["N"]),
        context_rand=RA.corr(units["N_rand"], units["d_rand_hidden"]),
        context_rand_slope=RA.slope(units["d_rand_hidden"], units["N_rand"]),
        N_rand=float(np.nanmean(units["N_rand"]))
        if np.isfinite(units["N_rand"]).any()
        else None,
        N_rand_sd=float(np.nanstd(units["N_rand"]))
        if np.isfinite(units["N_rand"]).any()
        else None,
        N_sd=float(np.nanstd(units["N"])),
        n_rand=int(np.isfinite(units["S_rand"]).sum()),
        S_ci=RA.cluster_mean(units["S"], fn),
        S_rand_ci=RA.cluster_mean(units["S_rand"], fn),
        invariance_att=RA.corr(units["S_att"], units["S_att_rand"]),
        invariance_att_slope=RA.slope(units["S_att"], units["S_att_rand"]),
        retest_att=RA.corr(units["S_att_rand"], units["S_att_rerand"]),
        S_att=float(np.nanmean(units["S_att"])),
        N_att=float(np.nanmean(units["N_att"])),
        absent=RA.corr(units["N"], units["e_absent"]),
        absent_slope=RA.slope(units["e_absent"], units["N"]),
        absent_mean=RA.corr(units["N"], units["e_absent_mean"]),
        absent_mean_slope=RA.slope(units["e_absent_mean"], units["N"]),
        absent_rand=RA.corr(units["N_rand"], units["e_rand_absent"]),
        absent_rand_slope=RA.slope(units["e_rand_absent"], units["N_rand"]),
        absent_rerand=RA.corr(units["N_rerand"], units["e_rerand_absent"]),
        absent_retest=RA.corr(units["e_absent"], units["e_absent_re"]),
        absent_vs_hidden=RA.corr(units["e_absent"], units["d_pair_hidden"]),
        base=RA.corr(units["N"], units["base"]),
        n_absent=int((np.isfinite(units["N"]) & np.isfinite(units["e_absent"])).sum()),
        same_len_share=float(units["same_len"].mean()),
        same_len_invariance=RA.corr(
            units["S"][units["same_len"]], units["S_rand"][units["same_len"]]
        ),
        same_len_pair=RA.corr(
            units["N"][units["same_len"]], units["d_pair_hidden"][units["same_len"]]
        ),
    )
    gain = out["absent_slope"]
    out["renaming_gain"] = gain
    out["renaming"] = (
        RA.corr(units["d_rand"], units["S"] + gain * units["e_rand_absent"])
        if gain
        else None
    )
    out["renaming_S"] = RA.corr(units["d_rand"], units["S"])
    have = np.isfinite(units["d_rand"]) & np.isfinite(units["e_rand_absent"])
    out["renaming_sign"] = (
        float(
            (
                np.sign(units["d_rand"][have])
                == np.sign((units["S"] + (gain or 0) * units["e_rand_absent"])[have])
            ).mean()
        )
        if have.any()
        else None
    )
    out["renaming_sign_S"] = (
        float((np.sign(units["d_rand"][have]) == np.sign(units["S"][have])).mean())
        if have.any()
        else None
    )
    for k in (3, 12):
        if "S_u%d" % k in units:
            out["S_u%d" % k] = float(np.nanmean(units["S_u%d" % k]))
            out["N_u%d" % k] = float(np.nanmean(units["N_u%d" % k]))
            out["carry%d" % k] = 1 - out["S_u%d" % k] / out["S"]
    for label, lo, hi in (("low", 0.0, 0.3), ("mid", 0.3, 0.8), ("high", 0.8, np.inf)):
        m = (units["w_pair"] >= lo) & (units["w_pair"] < hi)
        out["pair_%s" % label] = RA.corr(units["N"][m], units["d_pair_hidden"][m])
        out["pair_%s_slope" % label] = RA.slope(
            units["d_pair_hidden"][m], units["N"][m]
        )
        out["pair_%s_share" % label] = float(m.mean())
        out["rand_%s" % label] = RA.corr(units["N_rand"][m], units["d_rand_hidden"][m])
        out["absent_%s" % label] = RA.corr(units["N"][m], units["e_absent"][m])
        out["absent_%s_slope" % label] = RA.slope(units["e_absent"][m], units["N"][m])
        out["absent_rand_%s" % label] = RA.corr(
            units["N_rand"][m], units["e_rand_absent"][m]
        )
    note(prefix, {k: v for k, v in out.items() if not isinstance(v, dict)})
    return out


def models_table():
    """The tests of the two terms in every model, as rows of a LaTeX table."""
    lines, previous = [], None
    for label, names, kind in route_groups():
        units = pooled_units(names)
        if units is None or "S_rand" not in units:
            continue
        t = test_numbers(units, "routes.tests.%s" % short(label))
        if previous is not None and kind != previous:
            lines.append("\\midrule")
        previous = kind
        carry = (
            ("%.0f\\%%" % (100 * t["carry12"]))
            if t.get("carry12") is not None
            else "--"
        )
        lines.append(
            " & ".join(
                [
                    label.replace("_", "\\_"),
                    "{:,}".format(t["n"]),
                    "%.1f + %.1f" % (t["S"], t["N"]),
                    "%.2f" % t["invariance"],
                    "%.2f" % t["retest"],
                    "%.2f" % t["invariance_att"],
                    "%.2f" % t["retest_att"],
                    "%.2f" % t["context_pair"],
                    carry,
                ]
            )
            + " \\\\"
        )
    (OUT / "models.tex").write_text("\n".join(lines) + "\n")
    print("wrote models.tex")


def routes_check():
    main = pooled_units(list(BASELINE.values()))
    if main is None:
        return
    for seed, name in BASELINE.items():
        z = routes_items(name)
        if z is not None:
            test_numbers(RA.units(z), "routes.tests.seed%d" % seed)
    t = test_numbers(main, "routes.tests.pooled")
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 4.6), gridspec_kw=dict(wspace=0.42, hspace=0.62)
    )
    # Panels in the order of the text: A1 and A2 above, D1 and the renaming predicted below.
    (a, d), (b, c) = axes
    # Reference lines of equality are drawn solid and light, never dashed.
    mx, my = binned(a, main["S"], main["S_rand"], STRUCT, "StarCoder 17.5M")
    lim = (min(mx + my) - 0.5, max(mx + my) + 0.5)
    a.plot(lim, lim, color=SOFT, lw=0.9, zorder=1)
    a.set_xlabel("name-agnostic term A, original names (logits)")
    a.set_ylabel("A of the same two variables,\nwith random strings (logits)")
    a.set_title("(a) A1: names do not change A")
    a.text(
        0.04,
        0.96,
        "r = %.2f (two sets of random\nstrings agree at r = %.2f)"
        % (t["invariance"], t["retest"]),
        transform=a.transAxes,
        va="top",
        fontsize=6.2,
    )
    grid(a)
    low = main["w_pair"] < 0.3
    mx, my = binned(b, main["d_pair_hidden"], main["N"], NAME, "all pairs")
    lx, ly = binned(
        b,
        main["d_pair_hidden"][low],
        main["N"][low],
        NAME,
        "copy heads attend < 0.3 to a and b",
        bins=8,
    )
    b.lines[-1].set_alpha(0.45)
    lim = (min(mx + my + lx + ly) - 0.5, max(mx + my + lx + ly) + 0.5)
    b.plot(lim, lim, color=SOFT, lw=0.9, zorder=1)
    b.set_xlabel(
        "preference of the code for the name of a,\nwith a and b hidden (logits)"
    )
    b.set_ylabel("name-dependent term D (logits)")
    b.set_title("(c) D1: D is what the code expects")
    b.text(
        0.04,
        0.96,
        "all pairs r = %.2f\nheads attend < 0.3: r = %.2f"
        % (t["context_pair"], t["pair_low"]),
        transform=b.transAxes,
        va="top",
        fontsize=6.2,
    )
    b.legend(loc="lower right", fontsize=5.8)
    grid(b)
    pred = main["S"] + t["renaming_gain"] * main["e_rand_absent"]
    have = np.isfinite(pred) & np.isfinite(main["d_rand"])
    rng = np.random.default_rng(0)
    pick = rng.choice(
        np.nonzero(have)[0], size=min(3000, int(have.sum())), replace=False
    )
    c.scatter(
        pred[pick],
        main["d_rand"][pick],
        s=1.2,
        color=INK,
        alpha=0.12,
        lw=0,
        zorder=1,
        rasterized=True,
    )
    binned(c, pred[have], main["d_rand"][have], INK, "means")
    lim = (np.percentile(pred[have], 1), np.percentile(pred[have], 99))
    c.plot(lim, lim, color=SOFT, lw=0.9, zorder=1)
    c.set_xlim(lim)
    c.set_ylim(
        np.percentile(main["d_rand"][have], 1), np.percentile(main["d_rand"][have], 99)
    )
    c.set_xlabel(
        "predicted from the original code: A + %.2f x\nfit of the two random strings there (logits)"
        % t["renaming_gain"]
    )
    c.set_ylabel("preference for a over b,\na and b renamed (logits)")
    c.set_title("(d) Renaming, predicted")
    c.text(
        0.04,
        0.96,
        "r = %.2f\n(name-agnostic term alone: %.2f)" % (t["renaming"], t["renaming_S"]),
        transform=c.transAxes,
        va="top",
        fontsize=6.2,
    )
    grid(c)
    for k, cell in enumerate(RA.by_bins(main, "S")):
        note(
            "routes.check.by_S.%d" % k,
            dict(
                lo=cell["lo"],
                hi=cell["hi"],
                n=cell["n"],
                a_unseen=cell["unseen"]["a"],
                a_orig=cell["orig"]["a"],
                a_exch=cell["exchanged"]["a"],
            ),
        )
    note("routes.check.corr_S_unseen", RA.corr(main["S"], main["d_unseen"]))
    note("routes.check.corr_N_context", RA.corr(main["N"], main["d_context"]))
    same = main["same_len"]
    note(
        "routes.check.same_len",
        dict(
            share=float(same.mean()),
            S=float(main["S"][same].mean()),
            N=float(main["N"][same].mean()),
        ),
    )
    shift = np.abs(main["d_context"] + main["d_context_exch"])
    note(
        "routes.check.context_shift",
        dict(
            mean=float(np.nanmean(shift)), same_len_mean=float(np.nanmean(shift[same]))
        ),
    )
    rows = [("as is", main["S"], main["N"])]
    for k in (3, 12):
        if "S_u%d" % k in main:
            rows.append(("%d" % k, main["S_u%d" % k], main["N_u%d" % k]))
            note(
                "routes.spread.k%d" % k,
                dict(
                    S=float(np.nanmean(main["S_u%d" % k])),
                    N=float(np.nanmean(main["N_u%d" % k])),
                    S_plain=float(main["S"].mean()),
                    N_plain=float(main["N"].mean()),
                ),
            )
    for i, (label, S, N) in enumerate(rows):
        for j, (values, color) in enumerate(((S, STRUCT), (N, NAME))):
            mean = float(np.nanmean(values))
            d.bar(i + (j - 0.5) * 0.36, mean, width=0.32, color=color, lw=0, zorder=2)
            d.text(
                i + (j - 0.5) * 0.36,
                mean + 0.06,
                "%.1f" % mean,
                ha="center",
                va="bottom",
                fontsize=6.2,
            )
    d.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    d.set_xlabel("copy heads spread")
    d.set_ylabel("logits")
    d.set_title("(b) A2: copy heads carry A")
    d.legend(
        handles=[
            Patch(facecolor=STRUCT, lw=0, label="A"),
            Patch(facecolor=NAME, lw=0, label="D"),
        ],
        loc="upper right",
        fontsize=6.4,
    )
    grid(d)
    save(fig, "routes_check.pdf")


# ----------------------------------------------------------------------------------------------
# 3.5 Why high diversity works (as in the second version)

CONDITIONS = (
    ("plain", "original\nnames", ORIGINAL),
    ("random", "random\nstrings", UNSEEN),
    ("familiar", "frequent names,\nrandom roles", SEEN),
    ("exchange", "the function's\nown names, moved", STABLE),
)


def view_summary(name):
    """The routes summary of a model, from the run with the sharper tests when it exists."""
    for root in (RUNS3, RUNS):
        out = load_json(root / name / "routes/results/routes.json")
        if out:
            return out["summary"]
    return None


def diversity_rows():
    rows = [("start", "starting\nmodel", INK, {2: BASELINE[2], 3: BASELINE[3]})]
    rows += [
        (mode, label, color, {s: "ft-names-%s-s%d" % (mode, s) for s in (2, 3)})
        for mode, label, color in CONDITIONS
    ]
    rows += [("scratch", "high diversity\nfrom the start", UNSEEN, dict(DIVERSE))]
    return [
        (k, l, c, {s: n for s, n in m.items() if view_summary(n)})
        for k, l, c, m in rows
    ]


def diversity():
    rows = [r for r in diversity_rows() if r[3]]
    if not rows:
        return
    fig, grid2 = plt.subplots(
        2, 2, figsize=(WIDTH, 5.0), gridspec_kw=dict(wspace=0.3, hspace=0.95)
    )
    axes = grid2.ravel()
    for ax, (view, title) in zip(
        axes[:2], (("samelen", "(a) Unseen names"), ("familiar", "(b) Seen names"))
    ):
        for i, (key, label, color, models) in enumerate(rows):
            values = {
                s: view_summary(n)["views"][view]["among"] for s, n in models.items()
            }
            bar(ax, i, values, color, 0.62, fontsize=5.8)
            note("diversity.%s.%s.among" % (view, key), span(values.values()))
            acc = {
                s: view_summary(n)["views"][view]["accuracy"] for s, n in models.items()
            }
            note("diversity.%s.%s.accuracy" % (view, key), span(acc.values()))
            orig = {
                s: view_summary(n)["views"]["identity"]["among"]
                for s, n in models.items()
            }
            note("diversity.identity.%s.among" % key, span(orig.values()))
        ax.set_ylim(0.3, 0.72)
        ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=5.2, rotation=90)
        ax.set_title(title, fontsize=7.6)
        grid(ax)
    axes[0].set_ylabel("right among the variables")
    c, e = axes[2], axes[3]
    for i, (key, label, color, models) in enumerate(rows):
        d = {s: view_summary(n)["decomposition"] for s, n in models.items()}
        logit_tests = {s: v.get("tests", {}).get("logits", {}) for s, v in d.items()}
        terms = dict(
            S={s: v["S"]["mean"] for s, v in d.items()},
            N={s: v["N"]["mean"] for s, v in d.items()},
            U={s: v["S_vs_unseen"]["unseen"]["mean"] for s, v in d.items()},
            R={s: t.get("S_rand") for s, t in logit_tests.items()},
            noise={s: t.get("N_rand_sd") for s, t in logit_tests.items()},
            noise_nat={s: t.get("N_sd") for s, t in logit_tests.items()},
        )
        have = lambda k: [v for v in terms[k].values() if v is not None]  # noqa: E731
        for j, (k, col) in enumerate((("S", STRUCT), ("R", UNSEEN), ("N", NAME))):
            if have(k):
                c.bar(
                    i + (j - 1) * 0.27,
                    float(np.mean(have(k))),
                    width=0.25,
                    color=col,
                    lw=0,
                    zorder=2,
                )
        if have("noise"):
            bar(
                e,
                i,
                {s: v for s, v in terms["noise"].items() if v is not None},
                color,
                0.62,
                fontsize=5.8,
            )
        note(
            "diversity.terms.%s" % key,
            dict(
                S=float(np.mean(have("S"))),
                N=float(np.mean(have("N"))),
                unseen=float(np.mean(have("U"))),
                S_rand=float(np.mean(have("R"))) if have("R") else None,
                noise=float(np.mean(have("noise"))) if have("noise") else None,
                noise_natural=float(np.mean(have("noise_nat")))
                if have("noise_nat")
                else None,
                S_seeds=have("S"),
                N_seeds=have("N"),
                S_rand_seeds=have("R"),
                noise_seeds=have("noise"),
            ),
        )
    c.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=5.2, rotation=90)
    c.set_ylabel("logits")
    c.set_title("(c) The two terms", fontsize=7.6)
    c.set_ylim(0, 5.8)
    c.legend(
        handles=[
            Patch(facecolor=STRUCT, lw=0, label="name-agnostic A, original names"),
            Patch(facecolor=UNSEEN, lw=0, label="name-agnostic A', random strings"),
            Patch(facecolor=NAME, lw=0, label="name-dependent D, original names"),
        ],
        loc="upper left",
        fontsize=5.6,
        ncol=1,
        handlelength=1.0,
    )
    grid(c)
    e.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=5.2, rotation=90)
    e.set_ylabel("standard deviation (logits)")
    e.set_title("(d) $\\sigma$: spread of random strings' D", fontsize=7.6)
    grid(e)
    save(fig, "diversity.pdf")


def readout_offsets(z):
    """Per unit, the difference of the random strings' first tokens' constant readout offsets
    (what the readout prefers with no context), in the order of RA.units."""
    _, start = RA.offsets(z, "identity")
    rows = []
    for p in [str(v) for v in z["views"] if str(v).startswith("pair")]:
        k = p[len("pair") :]
        partner = z[p + ".partner"].astype(int)
        items = np.nonzero(partner >= 0)[0]
        ia = start[items] + z["identity.gold_c"][items]
        ib = start[items] + partner[items]
        ok = np.ones(len(items), bool)
        for view in ("identity", p):
            ta, tb = z[view + ".c_tok"][ia], z[view + ".c_tok"][ib]
            ok &= (ta >= 0) & (tb >= 0) & (ta != tb)
        off = z["rand" + k + ".c_off"].astype(float)
        rows.append((off[ia] - off[ib])[ok])
    return np.concatenate(rows)


def signature(name):
    """The signature of random strings in training, for one model, on the units whose two random
    views are clean: structure term with natural names and with random strings, the random strings'
    noise, its dependence on the readout offsets, and how often the right variable wins once a and b
    carry random strings; with the right-among-the-variables of the routes summary."""
    z = routes_items(name)
    summary = view_summary(name)
    if z is None or summary is None:
        return None
    u = RA.units(z)
    base = readout_offsets(z)
    m = (
        np.isfinite(u["S_rand"])
        & np.isfinite(u["N_rand"])
        & np.isfinite(u["S_rand_raw"])
    )
    out = dict(
        S=float(u["S"][m].mean()),
        S_rand=float(u["S_rand"][m].mean()),
        noise=float(u["N_rand"][m].std()),
        wins=float((u["d_rand"][m] > 0).mean()),
        pairs=int(m.sum()),
        among_unseen=summary["views"]["samelen"]["among"],
        among_seen=summary["views"]["familiar"]["among"],
        among_original=summary["views"]["identity"]["among"],
        accuracy_unseen=summary["views"]["samelen"]["accuracy"],
        N=float(np.nanmean(u["N"][m])),
    )
    out["rise"] = out["S_rand"] / out["S"] - 1
    out["offset"] = RA.slope(base[m], u["N_rand"][m]) if base[m].std() > 0 else None
    return out


SIGNATURE_CACHE = {}


def cached_signature(name):
    if name not in SIGNATURE_CACHE:
        SIGNATURE_CACHE[name] = signature(name)
    return SIGNATURE_CACHE[name]


def diversity_table():
    """The signature of random strings per architecture: natural names against high diversity from
    the start, and the four conditions of the continued training, as rows of a LaTeX table."""
    CONT = (
        ("plain", "more training alone"),
        ("random", "random strings"),
        ("familiar", "frequent names, random roles"),
        ("exchange", "own names, moved"),
    )
    blocks = [
        (
            "StarCoder 17.5M",
            ["StarCoder 17.5M", "\\quad seeds 2--4"],
            [
                ("natural names", [BASE, BASE + "-s3", BASE + "-s4"]),
                ("high diversity", list(DIVERSE.values())),
            ],
        ),
        (
            "Llama 18.3M",
            ["Llama 18.3M", "\\quad seeds 2, 3"],
            [
                (
                    "natural names",
                    ["llama-codeparrot-lr3e-4-s2", "llama-codeparrot-lr3e-4-s3"],
                ),
                (
                    "high diversity",
                    [
                        "llama-codeparrot-lr3e-4-halfvar-s2",
                        "llama-codeparrot-lr3e-4-halfvar-s3",
                    ],
                ),
            ],
        ),
        (
            "StarCoder 37.4M",
            ["StarCoder 37.4M", "\\quad seed 2"],
            [
                ("natural names", ["starcoder-w320-codeparrot-lr3e-4-s2"]),
                ("high diversity", ["starcoder-w320-codeparrot-lr3e-4-halfvar-s2"]),
            ],
        ),
        (
            "StarCoder 17.5M, +3,000 steps",
            ["StarCoder 17.5M,", "\\quad 3,000 more steps,", "\\quad seeds 2, 3"],
            [
                (label, ["ft-names-%s-s2" % mode, "ft-names-%s-s3" % mode])
                for mode, label in CONT
            ],
        ),
        (
            "Llama 18.3M, +3,000 steps",
            ["Llama 18.3M,", "\\quad 3,000 more steps,", "\\quad seed 2"],
            [(label, ["ft-names-%s-llama-s2" % mode]) for mode, label in CONT],
        ),
        (
            "StarCoder 37.4M, +3,000 steps",
            ["StarCoder 37.4M,", "\\quad 3,000 more steps,", "\\quad seed 2"],
            [(label, ["ft-names-%s-w320-s2" % mode]) for mode, label in CONT],
        ),
    ]
    lines, lost = [], []
    for k, (model, heading, conditions) in enumerate(blocks):
        if k == 3:
            lines.append("\\midrule")
        elif k > 3 and any(
            cached_signature(n) for _, names in conditions for n in names
        ):
            lines.append("\\addlinespace")
        row = 0
        for label, names in conditions:
            have = [n for n in names if cached_signature(n)]
            lost += [n for n in names if n not in have]
            if not have:
                continue
            sig = [cached_signature(n) for n in have]
            get = lambda key: [s[key] for s in sig if s[key] is not None]  # noqa: E731
            note(
                "diversity.signature.%s.%s" % (short(model), short(label)),
                {key: span(get(key)) for key in sig[0] if get(key) and key != "pairs"},
            )
            rise = fmt([100 * v for v in get("rise")], 0)
            lines.append(
                " & ".join(
                    [
                        heading[row] if row < len(heading) else "",
                        label,
                        fmt(get("among_unseen")),
                        fmt(get("S"), 1),
                        "%s (+%s\\%%)" % (fmt(get("S_rand"), 1), rise),
                        fmt(get("noise"), 1),
                        fmt(get("offset"), 1) if get("offset") else "--",
                        fmt(get("wins"), 0, 100, True),
                    ]
                )
                + " \\\\"
            )
            row += 1
    missing("diversity signature", lost)
    (OUT / "diversity.tex").write_text("\n".join(lines) + "\n")
    print("wrote diversity.tex")


# ----------------------------------------------------------------------------------------------
# 4 The tiny tracer: why its names fail at the end
# Teacher-forced name decisions (05_xai/name_decisions.py), the memorisation trap and the paper's
# free-running failure analysis, per diversity (seeds averaged).

TT_PCTS = ("0.5", "1", "10", "20", "40", "70")
# The models trained for this summary: three seeds at 0.5%, the first seed elsewhere (TT_SEEDS
# overrides, e.g. for a test on other checkpoints).
TT_SEEDS = tuple(os.environ.get("TT_SEEDS", "2345 97346 4089576").split())
TT_PLAN = (
    {pct: TT_SEEDS for pct in TT_PCTS}
    if "TT_SEEDS" in os.environ
    else {pct: (TT_SEEDS if pct == "0.5" else TT_SEEDS[:1]) for pct in TT_PCTS}
)
TT_DECISIONS = Path(os.environ.get("TT_DECISIONS", str(TRACER / "xai/decisions")))
TT_TRAP = TRACER / "xai/trap"
TT_REF = (
    Path(__file__).resolve().parents[4]
    / "originals/dry_framework_new/reference_results"
)
# Unseen names in orange throughout; diversity as the lightness of that hue (darkest: 0.5%).
TT_RAMP = {
    "0.5": "#7f2d0a",
    "1": "#b5440f",
    "10": "#eb6834",
    "20": "#f28f61",
    "40": "#f6b38f",
    "70": "#f9d3bd",
}
LETTER = "#bdbcb7"  # a later letter of the name


def tt_summary(pct, seed):
    return load_json(
        TT_DECISIONS / ("decisions_pct%s_seed%s_summary.json" % (pct, seed))
    )


def tt_rows():
    """(label, pct, summaries over seeds) for every diversity with an analysed model."""
    rows, lost = [], []
    for pct in TT_PCTS:
        have = [s for s in (tt_summary(pct, seed) for seed in TT_PLAN[pct]) if s]
        lost += [
            "pct%s_seed%s" % (pct, seed)
            for seed in TT_PLAN[pct]
            if not tt_summary(pct, seed)
        ]
        if have:
            rows.append(("%s%%" % pct, pct, have))
    missing("tracer decisions", lost)
    return rows


def tt_get(summary, *path):
    value = summary
    for key in path:
        if not isinstance(value, dict) or value.get(key) is None:
            return None
        value = value[key]
    return float(value)


def tt_mean(summaries, *path):
    values = [v for v in (tt_get(s, *path) for s in summaries) if v is not None]
    return float(np.mean(values)) if values else None


def tt_span(summaries, *path):
    values = [v for v in (tt_get(s, *path) for s in summaries) if v is not None]
    return (
        dict(
            mean=float(np.mean(values)),
            lo=min(values),
            hi=max(values),
            seeds=len(values),
        )
        if values
        else None
    )


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def tt_failures():
    """The paper's failure localisation (free-running greedy traces, Sec. 4.2): the runs made here
    when their summary exists, and the original runs of the paper."""
    out = {}
    for source, path in (
        ("here", TRACER / "failures/failures_summary.csv"),
        ("paper", TT_REF / "failures_summary.csv"),
    ):
        rows = read_csv(path)
        for pct in TT_PCTS:
            for version in ("ID", "OOD"):
                cell = [r for r in rows if r["pct"] == pct and r["set"] == version]
                if not cell:
                    continue
                analysed = np.array([float(r["analysed"]) for r in cell])
                weights = (
                    analysed / analysed.sum()
                    if analysed.sum()
                    else np.ones(len(cell)) / len(cell)
                )
                out[source, pct, version] = dict(
                    seeds=len(cell),
                    accuracy=float(
                        np.mean(
                            [1 - float(r["failures"]) / float(r["n"]) for r in cell]
                        )
                    ),
                    failures=int(analysed.sum()),
                    name_end=float(
                        np.dot(weights, [float(r["pct_name_end"]) for r in cell])
                    )
                    / 100,
                    name_end_first_reprint=float(
                        np.dot(weights, [float(r["pct_name_end_k1"]) for r in cell])
                    )
                    / 100,
                    first_step=float(
                        np.dot(weights, [float(r["pct_step0"]) for r in cell])
                    )
                    / 100,
                )
    for (source, pct, version), v in sorted(out.items()):
        note("tracer.free.%s.%s.%s" % (source, pct, version), v)
    return out


def tt_trap():
    """Memorisation trap, first re-print of a name with '=' expected, pooled renamings: per
    (pct, length, bait) the overrun rate and what an overrun writes, with chance rates. The runs
    made here where they exist, else the original runs of the paper."""
    out = {}
    keys = (
        "overrun_rate",
        "gen_in_ID_rate",
        "chance_gen_in_ID",
        "gen_in_OOD_rate",
        "chance_gen_in_OOD",
    )
    for pct in TT_PCTS:
        rows = []
        for seed in TT_PLAN[pct]:
            rows += [
                r
                for r in read_csv(
                    TT_TRAP / ("trap_pct%s_seed%s_summary.csv" % (pct, seed))
                )
                if r["arm"] == "all"
                and r["draw"] == "-1"
                and r["k_cut"] == "k1"
                and r["delim_cut"] == "delim_eq"
            ]
        source = "here"
        if not rows:
            source = "paper"
            rows = [
                dict(r, **{k: r.get(k + "_mean", "") for k in keys})
                for r in read_csv(TT_REF / "memorisation_trap/trap_headline.csv")
                if float(r["model_pct"]) == float(pct)
                and r["k_cut"] == "k1"
                and r["delim_cut"] == "delim_eq"
            ]
        for length in ("2", "3", "4", "5"):
            for bait in ("True", "False"):
                cell = [r for r in rows if r["L"] == length and r["is_bait"] == bait]
                if not cell:
                    continue
                value = {
                    k: float(
                        np.nanmean(
                            [
                                float(r[k])
                                if r.get(k) not in (None, "", "nan")
                                else np.nan
                                for r in cell
                            ]
                        )
                    )
                    for k in keys
                }
                value.update(
                    source=source, probes=int(sum(float(r["n_probes"]) for r in cell))
                )
                out[pct, int(length), bait == "True"] = value
                note(
                    "tracer.trap.%s.L%s.%s"
                    % (pct, length, "bait" if bait == "True" else "nobait"),
                    value,
                )
    return out


def tt_notes(rows):
    """Every tracer number the text uses, per diversity: means and ranges over seeds."""
    for label, pct, ss in rows:
        for version in ("ID", "OOD"):
            for group in ("prompt", "prompt_new", "trace", "state", "trace_all"):
                cell = {
                    k: tt_span(ss, version, group, k)
                    for k in (
                        "n",
                        "names_right",
                        "start_right",
                        "letters_right",
                        "end_right",
                        "p_start",
                        "cand_mass",
                        "start_margin",
                        "p_stop",
                        "end_p_letter",
                        "end_margin",
                        "end_errors_overrun",
                        "early_stop",
                    )
                }
                cell.update(
                    {
                        "first_error_" + k: tt_span(
                            ss, version, group, "first_error", k
                        )
                        for k in ("start", "letter", "end")
                    }
                )
                note(
                    "tracer.%s.%s.%s" % (pct, version, group),
                    {
                        k: (
                            round(v["mean"], 4)
                            if k == "n" or v["lo"] == v["hi"]
                            else "%.3f (%.3f-%.3f)" % (v["mean"], v["lo"], v["hi"])
                        )
                        for k, v in cell.items()
                        if v
                    },
                )
                lengths = {}
                for n_ in ("2", "3", "4", "5"):
                    c = {
                        k: tt_mean(ss, version, group, "by_length", n_, k)
                        for k in ("n", "start_right", "end_right", "p_stop", "overrun")
                    }
                    if c["n"]:
                        lengths[n_] = (
                            "n=%d start %.3f end %.3f stop %.3f overrun %.3f"
                            % (
                                c["n"],
                                c["start_right"] or 0,
                                c["end_right"] or 0,
                                c["p_stop"] or 0,
                                c["overrun"] or 0,
                            )
                        )
                if lengths:
                    note("tracer.%s.%s.%s.by_length" % (pct, version, group), lengths)
            for flag in ("bait", "nobait", "prefix_of_longer", "not_prefix"):
                c = {
                    k: tt_mean(ss, version, "trace_all", flag, k)
                    for k in ("n", "end_right", "p_stop", "overrun")
                }
                if c["n"]:
                    note("tracer.%s.%s.trace_all.%s" % (pct, version, flag), c)
            lex = {
                k: tt_mean(ss, version, "trace_all", "letters_by_lexicon", k, "right")
                for k in ("consistent", "conflict")
            }
            if any(v is not None for v in lex.values()):
                note("tracer.%s.%s.trace_all.letters_by_lexicon" % (pct, version), lex)
            for group in ("prompt", "trace"):
                note(
                    "tracer.%s.%s.attention.%s" % (pct, version, group),
                    {
                        k: tt_mean(ss, version, "attention", group, k)
                        for k in (
                            "n",
                            "with_two_or_more",
                            "on_candidates",
                            "right_share",
                            "best_other_share",
                            "uniform",
                            "right_share_median",
                            "start_heads",
                            "end_heads",
                        )
                    },
                )
            for group in ("prompt", "trace", "state"):
                c = {
                    k: tt_mean(ss, version, "exchange", group, k)
                    for k in (
                        "n",
                        "S",
                        "N",
                        "N_abs",
                        "S_positive",
                        "right",
                        "right_after",
                    )
                }
                if c["n"]:
                    note("tracer.%s.%s.exchange.%s" % (pct, version, group), c)
            for group in ("prompt", "trace_all"):
                c = {
                    k: tt_mean(ss, version, "hidden", group, k)
                    for k in (
                        "n",
                        "start_right",
                        "start_right_full",
                        "end_right",
                        "end_right_full",
                        "p_stop",
                        "p_stop_full",
                        "overrun",
                        "end_margin",
                        "end_margin_full",
                    )
                }
                if c["n"]:
                    note("tracer.%s.%s.hidden.%s" % (pct, version, group), c)
                lengths = {}
                for n_ in ("2", "3", "4", "5"):
                    c = {
                        k: tt_span(ss, version, "hidden", group, "by_length", n_, k)
                        for k in (
                            "n",
                            "end_right",
                            "end_right_full",
                            "p_stop",
                            "overrun",
                        )
                    }
                    if c["n"]:
                        lengths[n_] = " ".join(
                            "%s %.3f (%.3f-%.3f)" % (k, v["mean"], v["lo"], v["hi"])
                            for k, v in c.items()
                            if v and k != "n"
                        )
                if lengths:
                    note(
                        "tracer.%s.%s.hidden.%s.by_length" % (pct, version, group),
                        lengths,
                    )
                for flag in ("prefix_of_training_name", "not_prefix"):
                    c = {
                        k: tt_mean(ss, version, "hidden", group, flag, k)
                        for k in ("n", "end_right", "end_right_full", "overrun")
                    }
                    if c["n"]:
                        note(
                            "tracer.%s.%s.hidden.%s.%s" % (pct, version, group, flag), c
                        )
        note(
            "tracer.%s.heads" % pct, {k: " ".join(v) for k, v in ss[0]["heads"].items()}
        )


def tracer_where():
    """Where the tracer's names go wrong: the first error of a failing unseen name, and each name
    right at its first letter and at its end, training (ID) against unseen (OOD) names."""
    rows = tt_rows()
    tt_failures()
    if not rows:
        print("tracer: no decisions yet")
        return
    tt_notes(rows)
    ys = list(range(len(rows)))
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 0.3 * len(rows) + 1.55),
        sharey=True,
        gridspec_kw=dict(wspace=0.12, width_ratios=[1.15, 1.0, 1.0]),
    )
    for y, (label, pct, ss) in zip(ys, rows):
        shares = [
            tt_mean(ss, "OOD", "trace_all", "first_error", k) or 0.0
            for k in ("start", "letter", "end")
        ]
        left = 0.0
        for share, color in zip(shares, (FIRST, LETTER, INK)):
            a.barh(
                y,
                share,
                left=left,
                height=0.58,
                color=color,
                edgecolor="white",
                lw=0.8,
                zorder=2,
            )
            left += share
        # How many names fail, per model: from 20% on the shares rest on a few dozen names.
        wrong = tt_mean(ss, "OOD", "trace_all", "wrong")
        if wrong is not None:
            a.text(
                0.5,
                y,
                "{:,} names".format(int(round(wrong))),
                ha="center",
                va="center",
                fontsize=5.8,
                color="white",
                zorder=3,
            )
        for ax, key in ((b, "start_right"), (c, "end_right")):
            i, o = (
                tt_mean(ss, "ID", "trace_all", key),
                tt_mean(ss, "OOD", "trace_all", key),
            )
            link(ax, o, i, y)
            dot(ax, i, y, ORIGINAL)
            dot(ax, o, y, UNSEEN)
    a.set_xlim(0, 1.0)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    a.set_title("(a) Where a failing unseen\nname first goes wrong", fontsize=7.4)
    a.set_xlabel("share of the failing names", fontsize=6.8, labelpad=2)
    for ax, title in (
        (b, "(b) Right at its\nfirst letter"),
        (c, "(c) Right at its end\n(the delimiter after it)"),
    ):
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel("share of the names", fontsize=6.8, labelpad=2)
        grid(ax, "x")
    a.set_yticks(ys, [r[0] for r in rows], fontsize=6.8)
    a.set_ylim(max(ys) + 0.6, min(ys) - 0.6)
    a.tick_params(axis="y", length=0)
    a.set_ylabel("diversity of the training names", fontsize=6.8)
    a.legend(
        handles=[
            Patch(facecolor=FIRST, lw=0, label="first letter"),
            Patch(facecolor=LETTER, lw=0, label="a later letter"),
            Patch(facecolor=INK, lw=0, label="end (no stop, or the\nwrong delimiter)"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, below(a, 30)),
        fontsize=6.0,
        ncol=1,
        handlelength=1.0,
        borderaxespad=0,
    )
    b.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=ORIGINAL,
                mec="white",
                label="training names (ID)",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=UNSEEN,
                mec="white",
                label="unseen names (OOD)",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, below(b, 30)),
        fontsize=6.0,
        ncol=1,
        handlelength=1.0,
        borderaxespad=0,
    )
    save(fig, "tracer_where.pdf")


def code_terms():
    """S and N of the small StarCoder, for the comparison with the tracer."""
    units = pooled_units(list(BASELINE.values()))
    if units is None:
        return None
    return (
        RA.cluster_mean(units["S"], units["fn"])["mean"],
        RA.cluster_mean(units["N"], units["fn"])["mean"],
    )


def tracer_start():
    """At the first letter: a choice in the program, a copy in the trace. The start heads' attention
    over the variables written before, and the two terms of an exchange of two names."""
    rows = tt_rows()
    if not rows:
        return
    ys = list(range(len(rows)))
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 0.3 * (len(rows) + 1.6) + 1.55),
        sharey=False,
        gridspec_kw=dict(wspace=0.12),
    )
    for y, (label, pct, ss) in zip(ys, rows):
        for ax, group in ((a, "prompt"), (b, "trace")):
            right = tt_mean(ss, "OOD", "attention", group, "right_share")
            other = tt_mean(ss, "OOD", "attention", group, "best_other_share")
            even = tt_mean(ss, "OOD", "attention", group, "uniform")
            if right is None:
                continue
            tick(ax, even, y)
            link(ax, other, right, y)
            dot(ax, other, y, FIRST, open_=True)
            dot(ax, right, y, FIRST)
        # The tracer's own (training) names, as the code model's own names below.
        S = tt_mean(ss, "ID", "exchange", "trace", "S")
        N = tt_mean(ss, "ID", "exchange", "trace", "N")
        if S is not None:
            c.barh(y - 0.18, S, height=0.34, color=STRUCT, lw=0, zorder=2)
            c.barh(y + 0.18, N, height=0.34, color=NAME, lw=0, zorder=2)
            c.text(
                max(S, 0) + 0.12,
                y - 0.18,
                "%.1f" % S,
                va="center",
                fontsize=5.8,
                color=INK,
            )
            # A name term of a few hundredths of a logit is printed as 0.0, not -0.0.
            c.text(
                max(N, 0) + 0.12,
                y + 0.18,
                "%.1f" % (N if abs(N) >= 0.05 else 0.0),
                va="center",
                fontsize=5.8,
                color=INK,
            )
    labels = [r[0] for r in rows]
    yc = list(ys)
    terms = code_terms()
    if terms is not None:
        y = len(rows) + 0.8
        c.barh(y - 0.18, terms[0], height=0.34, color=STRUCT, lw=0, zorder=2)
        c.barh(y + 0.18, terms[1], height=0.34, color=NAME, lw=0, zorder=2)
        c.text(
            terms[0] + 0.12,
            y - 0.18,
            "%.1f" % terms[0],
            va="center",
            fontsize=5.8,
            color=INK,
        )
        c.text(
            terms[1] + 0.12,
            y + 0.18,
            "%.1f" % terms[1],
            va="center",
            fontsize=5.8,
            color=INK,
        )
        yc.append(y)
        labels.append("StarCoder 17.5M\n(code)")
        c.text(
            0.04,
            y - 0.62,
            "StarCoder 17.5M, code (its own names)",
            fontsize=5.8,
            color=MUTED,
            va="center",
        )
        note("tracer.code_terms", dict(S=terms[0], N=terms[1]))
    for ax, title in (
        (a, "(a) In the program: the next\nvariable is drawn at random"),
        (b, "(b) In the trace: it is fixed\nby the previous step"),
    ):
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel(
            "share of the start heads' attention\non the variables",
            fontsize=6.6,
            labelpad=2,
        )
        ax.set_yticks(
            ys, [r[0] for r in rows] if ax is a else [""] * len(rows), fontsize=6.8
        )
        ax.set_ylim(len(rows) + 1.4, -0.6)
        ax.tick_params(axis="y", length=0)
        grid(ax, "x")
    a.set_ylabel("diversity of the training names", fontsize=6.8)
    c.set_yticks(yc, [""] * len(yc))
    c.set_ylim(len(rows) + 1.4, -0.6)
    c.tick_params(axis="y", length=0)
    c.axvline(0, color=MUTED, lw=0.6)
    c.set_title("(c) Exchanging two training\nnames, in the trace", fontsize=7.4)
    c.set_xlabel(
        "preference for the right\nvariable (logits)", fontsize=6.6, labelpad=2
    )
    grid(c, "x")
    a.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=FIRST,
                mec="white",
                label="the right variable",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc="white",
                mec=FIRST,
                mew=0.9,
                label="the best other one",
            ),
            Line2D([], [], color=MUTED, lw=1.1, label="an even split"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, below(a, 34)),
        fontsize=6.0,
        ncol=1,
        handlelength=1.0,
        borderaxespad=0,
    )
    c.legend(
        handles=[
            Patch(facecolor=STRUCT, lw=0, label="name-agnostic term A"),
            Patch(facecolor=NAME, lw=0, label="name-dependent term D"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, below(c, 34)),
        fontsize=6.0,
        ncol=1,
        handlelength=1.0,
        borderaxespad=0,
    )
    save(fig, "tracer_start.pdf")


def pending_note(ax):
    """Mark a panel whose runs have not finished."""
    ax.text(
        0.5,
        0.5,
        "runs not finished",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.8,
        color=MUTED,
    )


def tracer_end():
    """At the end of an unseen name: the shorter the name and the lower the diversity, the more it
    overruns; an overrun writes a training name; with the earlier occurrences hidden, training
    names still end right at low diversity."""
    rows = tt_rows()
    trap = tt_trap()
    if not rows and not trap:
        return
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 2.55),
        gridspec_kw=dict(wspace=0.66, width_ratios=[0.9, 1.0, 1.0]),
    )
    # (a) overrun of unseen names in the trace, by length, one line per diversity.
    for label, pct, ss in rows:
        xs, vs = [], []
        for n_ in ("2", "3", "4", "5"):
            v = tt_mean(ss, "OOD", "trace_all", "by_length", n_, "overrun")
            if v is not None:
                xs.append(int(n_))
                vs.append(v)
        a.plot(
            xs,
            vs,
            color=TT_RAMP[pct],
            lw=1.5,
            marker="o",
            ms=3.0,
            mec="white",
            mew=0.4,
            label=label,
            zorder=3,
        )
    # (a) and (c) share one scale: no share in either passes one half.
    for ax in (a, c):
        ax.set_xticks([2, 3, 4, 5])
        ax.set_xlim(1.8, 5.2)
        ax.set_ylim(-0.015, 0.5)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_ylabel("share of the names that overrun", fontsize=6.8)
        grid(ax)
    a.set_xlabel("letters in the unseen name", fontsize=6.8, labelpad=2)
    a.set_title("(a) Unseen names,\nas they are", fontsize=7.4)
    if rows:
        a.legend(
            loc="upper right",
            fontsize=5.8,
            ncol=1,
            handlelength=1.2,
            title="diversity",
            title_fontsize=5.8,
        )
    else:
        pending_note(a)
    # (b) what an overrun writes (trap, names that start a training name).
    cells = [
        (pct, length)
        for pct in ("0.5", "1", "10")
        for length in (2, 3, 4)
        if (pct, length, True) in trap
        and trap[pct, length, True]["overrun_rate"] >= 0.02
        and np.isfinite(trap[pct, length, True]["gen_in_ID_rate"])
    ]
    yb = list(range(len(cells)))
    for y, (pct, length) in zip(yb, cells):
        t = trap[pct, length, True]
        tick(b, t["chance_gen_in_ID"], y)
        link(b, t["chance_gen_in_ID"], t["gen_in_ID_rate"], y)
        dot(b, t["gen_in_ID_rate"], y, TT_RAMP[pct])
        b.text(
            1.04,
            y,
            "%.0f%%" % (100 * t["overrun_rate"]),
            va="center",
            fontsize=5.8,
            color=MUTED,
        )
    b.set_yticks(yb, ["%s%%, %d letters" % (p, l) for p, l in cells], fontsize=6.2)
    b.set_ylim(len(cells) - 0.4, -0.6)
    b.tick_params(axis="y", length=0)
    b.set_xlim(0, 1.0)
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "1"])
    b.set_xlabel("share of the overruns", fontsize=6.8, labelpad=2)
    b.set_title("(b) An overrun writes\na training name", fontsize=7.4)
    grid(b, "x")
    b.text(1.04, -0.95, "overrun", fontsize=5.6, color=MUTED, ha="left")
    b.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=TT_RAMP["0.5"],
                mec="white",
                label="writes a training name",
            ),
            Line2D([], [], color=MUTED, lw=1.1, label="random letters would"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.02, below(b, 30)),
        fontsize=6.0,
        ncol=1,
        handlelength=1.0,
        borderaxespad=0,
    )
    # (c) training names with every earlier occurrence hidden, so that nothing can be copied: the
    # share that overrun, by length, one line per diversity (as is, none does).
    for label, pct, ss in rows:
        xs, vs = [], []
        for n_ in ("2", "3", "4", "5"):
            v = tt_mean(ss, "ID", "hidden", "trace_all", "by_length", n_, "overrun")
            if v is not None:
                xs.append(int(n_))
                vs.append(v)
        c.plot(
            xs,
            vs,
            color=TT_RAMP[pct],
            lw=1.5,
            marker="o",
            ms=3.0,
            mec="white",
            mew=0.4,
            zorder=3,
        )
    c.set_xlabel("letters in the training name", fontsize=6.8, labelpad=2)
    c.set_title("(c) Training names, with\nnothing to copy", fontsize=7.4)
    if not rows:
        pending_note(c)
    save(fig, "tracer_end.pdf")


# ----------------------------------------------------------------------------------------------
# answers2: what the name-agnostic term holds (A3), and why larger and high-diversity models are
# more robust (Section 3.5). From answers2_numbers.json and answers2_extra.json, which
# answers2_analysis.py and answers2_extra.py computed from the same stored results.

ROB = load_json(A2 / "answers2_numbers.json") or {}
EXTRA = load_json(A2 / "answers2_extra.json") or {}
ARCHS = (("StarCoder 17.5M", "o"), ("Llama 18.3M", "s"), ("StarCoder 37.4M", "^"))
TREATMENTS = (
    ("random strings", "random strings", UNSEEN, False),
    ("frequent names, random roles", "frequent names, random roles", SEEN, False),
    ("own names, moved", "the function's own names, moved", STABLE, False),
    ("HD", "high diversity from the start", UNSEEN, True),
)


def legend_below(ax, handles, points=30, ncol=1, x=-0.02):
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(x, below(ax, points)),
        fontsize=6.0,
        ncol=ncol,
        handlelength=1.1,
        borderaxespad=0,
    )


def content():
    """A3: how recently and how often a and b were used, against A and against D (the control),
    each with the other held fixed; 95% intervals over resampled functions."""
    cells = EXTRA.get("content", {})
    groups = [g for g in GROUPS if g[0] in cells]
    if not groups:
        print("content: no results")
        return
    ys = row_positions(groups)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 0.22 * len(groups) + 1.6),
        sharey=True,
        gridspec_kw=dict(wspace=0.1),
    )
    ends = []
    for ax, key, title, xlabel in (
        (
            a,
            "recency",
            "(a) Recency, use counts held fixed",
            "a used last, minus b used last (logits)",
        ),
        (
            b,
            "uses",
            "(b) Use count, recency held fixed",
            "a used more often, minus less often (logits)",
        ),
    ):
        for y, (label, _, _) in zip(ys, groups):
            c = cells[label]
            for off, term, color in ((-0.17, "A", STRUCT), (0.17, "D", NAME)):
                v = c["%s_%s" % (term, key)]
                ax.plot(
                    [v["lo"], v["hi"]],
                    [y + off, y + off],
                    color=color,
                    lw=1.0,
                    alpha=0.75,
                    solid_capstyle="butt",
                    zorder=2,
                )
                dot(ax, v["value"], y + off, color, ms=4.0)
                ends += [v["lo"], v["hi"]]
                note("content.%s.%s.%s" % (key, term, short(label)), v)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_title(title, fontsize=7.4)
        ax.set_xlabel(xlabel, fontsize=6.8)
        grid(ax, "x")
    lim = (min(ends) - 0.15, max(ends) + 0.15)
    for ax in (a, b):
        ax.set_xlim(lim)
    row_labels(a, groups, ys)
    b.tick_params(axis="y", length=0)
    legend_below(
        a,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.0,
                mfc=STRUCT,
                mec="white",
                label="name-agnostic term A",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.0,
                mfc=NAME,
                mec="white",
                label="name-dependent term D",
            ),
            Line2D(
                [], [], color=MUTED, lw=1.0, label="95% interval (functions resampled)"
            ),
        ],
        points=32,
        ncol=3,
    )
    save(fig, "content.pdf")


def robustness():
    """Per model: A' (the name-agnostic term with random strings), sigma (the spread of the random
    strings' name-dependent terms) and the original names' D; and the share of the pairs whose right
    variable a is preferred to b: with the original names, every variable renamed (measured), and
    predicted from A' and sigma alone (mean of Phi(A'_i / sigma))."""
    groups = [g for g in GROUPS if g[0] in ROB]
    if not groups:
        print("robustness: no results")
        return
    ys = row_positions(groups)
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 0.22 * len(groups) + 1.6),
        sharey=True,
        gridspec_kw=dict(wspace=0.07),
    )
    for y, (label, _, _) in zip(ys, groups):
        r = ROB[label]["robust"]
        link(
            a,
            min(r["A_rand"], r["sigma"], r["D"]),
            max(r["A_rand"], r["sigma"], r["D"]),
            y,
        )
        dot(a, r["D"], y, NAME)
        dot(a, r["sigma"], y, UNSEEN, marker="D", ms=3.8)
        dot(a, r["A_rand"], y, STRUCT)
        link(b, r["wins_unseen"], r["wins_orig"], y)
        dot(b, r["wins_orig"], y, ORIGINAL)
        dot(b, r["wins_unseen"], y, UNSEEN)
        tick(b, r["pred_rand"], y, color=INK, height=0.62)
        b.lines[-1].set_zorder(4)
        note(
            "robustness.%s" % short(label),
            {
                k: r[k]
                for k in (
                    "A",
                    "A_rand",
                    "D",
                    "D_share",
                    "sigma",
                    "ratio_rand",
                    "wins_orig",
                    "wins_unseen",
                    "wins_rand",
                    "pred_rand",
                )
            },
        )
    a.set_xlim(0, max(ROB[g[0]]["robust"]["A_rand"] for g in groups) + 0.5)
    a.set_title("(a) The terms, per model", fontsize=7.4)
    a.set_xlabel("logits", fontsize=7)
    b.set_xlim(0.68, 1.0)
    b.set_xticks([0.7, 0.8, 0.9, 1.0], ["0.7", "0.8", "0.9", "1"])
    b.set_title("(b) The right variable is preferred to b", fontsize=7.4)
    b.set_xlabel("share of the pairs", fontsize=7)
    for ax in (a, b):
        grid(ax, "x")
    row_labels(a, groups, ys)
    b.tick_params(axis="y", length=0)
    legend_below(
        a,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=STRUCT,
                mec="white",
                label="A': name-agnostic term, random strings",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="D",
                ms=3.8,
                mfc=UNSEEN,
                mec="white",
                label="$\\sigma$: spread of the random strings' D",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=NAME,
                mec="white",
                label="D: name-dependent term, original names",
            ),
        ],
    )
    legend_below(
        b,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=ORIGINAL,
                mec="white",
                label="original names",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4.6,
                mfc=UNSEEN,
                mec="white",
                label="every variable renamed (measured)",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="|",
                ms=8,
                mew=1.2,
                color=INK,
                label="predicted from A' and $\\sigma$",
            ),
        ],
        x=0.0,
    )
    save(fig, "robustness.pdf")


def intervention_cells():
    """Each training change against its control: the continued trainings against more training
    alone (same starting model, same steps), the high-diversity models against the natural ones."""
    out = []
    for arch, marker in ARCHS:
        for key, label, color, scratch in TREATMENTS:
            if scratch:
                treated, control = arch + " HD", arch
            else:
                treated = "%s +3,000 steps, %s" % (arch, key)
                control = "%s +3,000 steps, more training alone" % arch
            if treated not in ROB or control not in ROB:
                continue
            t, c = ROB[treated]["robust"], ROB[control]["robust"]
            cell = dict(
                arch=arch,
                marker=marker,
                key=key,
                label=label,
                color=color,
                scratch=scratch,
                D=100 * (t["D"] / c["D"] - 1),
                sigma=100 * (t["sigma"] / c["sigma"] - 1),
                A=100 * (t["A"] / c["A"] - 1),
                A_rand=100 * (t["A_rand"] / c["A_rand"] - 1),
                ratio=100 * (t["ratio_rand"] / c["ratio_rand"] - 1),
                wins=100 * (t["wins_unseen"] - c["wins_unseen"]),
                pred=100 * (t["pred_rand"] - c["pred_rand"]),
                wins_rand=100 * (t["wins_rand"] - c["wins_rand"]),
            )
            out.append(cell)
            note(
                "interventions.%s.%s" % (short(arch), short(key)),
                {k: v for k, v in cell.items() if isinstance(v, float)},
            )
    return out


def interventions():
    cells = intervention_cells()
    if not cells:
        print("interventions: no results")
        return
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08)
    )
    for ax, key in ((a, "D"), (b, "ratio")):
        for c in cells:
            ax.plot(
                c[key],
                c["wins"],
                c["marker"],
                ms=5.2 if c["marker"] != "^" else 5.8,
                mfc="white" if c["scratch"] else c["color"],
                mec=c["color"] if c["scratch"] else "white",
                mew=1.0 if c["scratch"] else 0.6,
                zorder=3,
            )
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        grid(ax, "both")
    a.set_xlim(-42, 5)
    b.set_xlim(-8, 95)
    a.set_ylim(-0.5, 7.5)
    a.set_title("(a) Lowering the original names' D", fontsize=7.4)
    a.set_xlabel("change in D, original names (%)", fontsize=7)
    a.set_ylabel(
        "change in the share preferred,\nevery variable renamed (points)", fontsize=7
    )
    b.set_title("(b) Raising A' against $\\sigma$", fontsize=7.4)
    b.set_xlabel("change in A'/$\\sigma$ (%)", fontsize=7)
    handles = [
        Line2D([], [], ls="", marker="o", ms=5.0, mfc=c, mec="white", label=l)
        for _, l, c, s in TREATMENTS
        if not s
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=5.0,
            mfc="white",
            mec=UNSEEN,
            mew=1.0,
            label="high diversity from the start",
        )
    )
    legend_below(a, handles, points=34, ncol=1)
    legend_below(
        b,
        [
            Line2D([], [], ls="", marker=m, ms=5.0, mfc=INK, mec="white", label=arch)
            for arch, m in ARCHS
        ],
        points=34,
        ncol=1,
        x=0.0,
    )
    save(fig, "interventions.pdf")


def robustness_table():
    """Rows of the robustness table: the thirteen models, then the continued trainings; shares in
    percent of the pairs. Also the agreement of the prediction over every row."""
    lines, previous, pred, meas = [], None, [], []
    continued = [label for label in ROB if ROB[label]["kind"] == "continued"]
    order = [(g[0], g[2]) for g in GROUPS if g[0] in ROB] + [
        (label, "continued") for label in continued
    ]
    arch_seen = None
    for label, kind in order:
        r = ROB[label]["robust"]
        if previous is not None and kind != previous:
            lines.append("\\midrule")
        previous = kind
        name = label.replace("_", "\\_")
        if kind == "continued":
            arch, cond = label.split(" +3,000 steps, ")
            if arch != arch_seen:
                if arch_seen is not None:
                    lines.append("\\addlinespace")
                lines.append(
                    "\\multicolumn{10}{@{}l}{\\emph{%s, 3,000 more steps, half of the local variables "
                    "renamed to:}} \\\\" % arch
                )
                arch_seen = arch
            name = (
                "\\quad "
                + {
                    "more training alone": "none (more training alone)",
                    "random strings": "random strings",
                    "frequent names, random roles": "frequent names, random roles",
                    "own names, moved": "the function's own names, moved",
                }[cond]
            )
        lines.append(
            " & ".join(
                [
                    name,
                    "%.1f" % r["A"],
                    "%.1f" % r["D"],
                    "%.1f" % r["A_rand"],
                    "%.1f" % r["sigma"],
                    "%.1f" % r["ratio_rand"],
                    "%.1f" % (100 * r["wins_orig"]),
                    "%.1f" % (100 * r["pred_rand"]),
                    "%.1f" % (100 * r["wins_unseen"]),
                    "%.1f" % (100 * (r["wins_orig"] - r["wins_unseen"])),
                ]
            )
            + " \\\\"
        )
        pred.append(r["pred_rand"])
        meas.append(r["wins_unseen"])
    (OUT / "robustness.tex").write_text("\n".join(lines) + "\n")
    pred, meas = np.array(pred), np.array(meas)
    diff = 100 * (meas - pred)
    note(
        "robustness.agreement",
        dict(
            n=int(len(pred)),
            r=float(np.corrcoef(pred, meas)[0, 1]),
            diff_mean=float(diff.mean()),
            diff_lo=float(diff.min()),
            diff_hi=float(diff.max()),
            abs_mean=float(np.abs(diff).mean()),
        ),
    )
    print("wrote robustness.tex")


REC = (
    load_json(Path(__file__).resolve().parent.parent / "recency/recency_numbers.json")
    or {}
)
REC_DIST = (
    load_json(
        Path(__file__).resolve().parent.parent / "recency/recency_by_distance.json"
    )
    or {}
)


def recency_test():
    """A3 tested by moving code (recency_move.py), every model. (a) The last-use lines of a and b,
    two adjacent statements, in both orders: A and D where a was used last minus where b was, the
    two directions (a's line or b's line written first) weighted equally; open: the association of
    A3 on the code as written (Figure content a). (b) The same effect on A by the number of lines
    between the two lines and the decision line. (c) What putting code out of its written order does
    to A: the lines of a and b (half the difference of the two directions) and two other adjacent
    statements that hold neither (the control run). 95% intervals over resampled functions."""
    groups = [g for g in GROUPS if g[0] in REC]
    if not groups:
        print("recency_test: no results")
        return
    ys = row_positions(groups)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(WIDTH, 0.23 * len(groups) + 2.0),
        sharey=True,
        gridspec_kw=dict(wspace=0.16),
    )
    a, b, c = axes

    def interval(ax, v, y, color, marker="o", open_=False, alpha=0.75, ms=3.8):
        ax.plot(
            [v["lo"], v["hi"]],
            [y, y],
            color=color,
            lw=0.9,
            alpha=alpha,
            solid_capstyle="butt",
            zorder=2,
        )
        dot(ax, v["value"], y, color, open_=open_, marker=marker, ms=ms)
        return [v["lo"], v["hi"]]

    def neg(v):
        return dict(value=-v["value"], lo=-v["hi"], hi=-v["lo"])

    near, mid, far = STRUCT, "#5aa95a", "#a6cfa6"
    ends = {ax: [0.0] for ax in axes}
    for y, (label, _, _) in zip(ys, groups):
        r = REC[label]
        ends[a] += interval(a, r["order_A"], y - 0.24, STRUCT)
        if r.get("a3_recency_A"):
            ends[a] += interval(a, r["a3_recency_A"], y, STRUCT, open_=True, alpha=0.4)
        ends[a] += interval(a, r["order_D"], y + 0.24, NAME)
        d = REC_DIST.get(label)
        if d:
            for off, cell, color, marker in (
                (-0.26, d["main"][0], near, "o"),
                (0.0, d["main"][1], mid, "^"),
                (0.26, d["main"][2], far, "s"),
            ):
                ends[b] += interval(b, cell, y + off, color, marker=marker, ms=3.4)
        ends[c] += interval(c, neg(r["cost_A"]), y - 0.15, STRUCT)
        k = r.get("control")
        if k:
            ends[c] += interval(
                c, k["control_A"], y + 0.15, STRUCT, open_=True, alpha=0.45
            )
        note(
            "recency_test.%s" % short(label),
            dict(
                order_A=r["order_A"],
                order_D=r["order_D"],
                cost_A=r["cost_A"],
                control_A=k["control_A"] if k else None,
                association=r.get("a3_recency_A"),
                by_distance=d["main"] if d else None,
            ),
        )
    for ax, title, xlabel in (
        (a, "(a) Which was used last", "a last minus b last (logits)"),
        (b, "(b) By distance", "a last minus b last (logits)"),
        (c, "(c) Code reordered", "change in A (logits)"),
    ):
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        lo, hi = min(ends[ax]), max(ends[ax])
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=7.2)
        ax.set_xlabel(xlabel, fontsize=6.6)
        ax.tick_params(axis="x", labelsize=6.6)
        grid(ax, "x")
    row_labels(a, groups, ys, fontsize=6.4)
    for ax in (b, c):
        ax.tick_params(axis="y", length=0)
    legend_below(
        a,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.8,
                mfc=STRUCT,
                mec="white",
                label="A, lines swapped",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.8,
                mfc="white",
                mec=STRUCT,
                mew=0.9,
                label="A, association (Fig. 8a)",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.8,
                mfc=NAME,
                mec="white",
                label="D, lines swapped",
            ),
        ],
        points=30,
        ncol=1,
    )
    legend_below(
        b,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.4,
                mfc=near,
                mec="white",
                label="the next line is the decision",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="^",
                ms=3.4,
                mfc=mid,
                mec="white",
                label="one line between",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="s",
                ms=3.4,
                mfc=far,
                mec="white",
                label="two or more lines between",
            ),
        ],
        points=30,
        ncol=1,
    )
    legend_below(
        c,
        [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.8,
                mfc=STRUCT,
                mec="white",
                label="the lines of a and b",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3.8,
                mfc="white",
                mec=STRUCT,
                mew=0.9,
                label="two other lines (control)",
            ),
            Line2D([], [], color=MUTED, lw=0.9, label="95% interval"),
        ],
        points=30,
        ncol=1,
    )
    save(fig, "recency_test.pdf")


JOBS = [
    routes,
    routes_check,
    diversity,
    tracer_start,
    content,
    robustness,
    interventions,
    robustness_table,
    recency_test,
]
for job in JOBS:
    if ONLY and job.__name__ not in ONLY:
        continue
    try:
        job()
    except Exception as error:  # a missing result must not stop the other figures
        import traceback

        traceback.print_exc()
        print("FAILED", job.__name__, repr(error))
(
    OUT / ("numbers_answers2%s.json" % ("_" + "_".join(sorted(ONLY)) if ONLY else ""))
).write_text(json.dumps(NUMBERS, indent=1))
