"""Figures for answers3.tex (the fifth version), from stored numbers only, no model run:
  lead_curve.json         this folder (lead_curve.py, from answers2's routes_items.npz)
  answers2_numbers.json   ../answers2 (answers2_analysis.py)
  numbers_summary_v3.json this folder (a copy of the third version's numbers: A2, the 12 heads)

  python make_answers3.py <output folder> [figure ...]   (margin ceiling table lead_curve content)

margin.pdf      what renaming does to a pair with the model's mean lead (A', sigma of answers2)
ceiling.pdf     per model: right with the original names, the ceiling (share of the pairs whose lead
                A points to the right variable), right once renamed; and each change (size, high
                diversity, the continued trainings) as a change of the ceiling and of the gap
ceiling.tex     the rows of the table of the same numbers
lead_curve.pdf  where the pairs' leads sit, in units of the noise, and how often each kind survives
content.pdf     the lead by recency, what simple cues explain of it, what the 12 best heads carry
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW = OUT / "preview"
PREVIEW.mkdir(exist_ok=True)
HERE = Path(__file__).resolve().parent
LC = (
    json.loads((HERE / "lead_curve.json").read_text())
    if (HERE / "lead_curve.json").exists()
    else None
)
A2N = json.loads(
    (
        Path(__file__).resolve().parent.parent / "answers2/answers2_numbers.json"
    ).read_text()
)
V3 = json.loads((HERE / "numbers_summary_v3.json").read_text())

WIDTH = 6.3
ORIGINAL, UNSEEN, SEEN, STABLE = "#9b9b97", "#eb6834", "#2a78d6", "#6250d6"
STRUCT, NAME, CUT = "#008300", "#e87ba4", "#b3261e"
INK, MUTED, GRID, SOFT = "#1f1f1e", "#6b6a66", "#e6e5e1", "#d4d3ce"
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
MODELS = [
    "StarCoder 17.5M",
    "StarCoder 17.5M HD",
    "Llama 18.3M",
    "Llama 18.3M HD",
    "StarCoder 37.4M",
    "StarCoder 37.4M HD",
    "tiny_starcoder_py 164M",
    "Qwen2.5-Coder 0.5B",
    "DeepSeek-Coder 1.3B",
    "Qwen2.5-Coder 1.5B",
    "Qwen2.5-Coder 3B",
    "CodeLlama 7B",
    "Qwen2.5-Coder 7B",
]
V3_KEY = {
    "StarCoder 17.5M": "StarCoder_175M",
    "StarCoder 17.5M HD": "StarCoder_175M_HD",
    "Llama 18.3M": "Llama_183M",
    "Llama 18.3M HD": "Llama_183M_HD",
    "StarCoder 37.4M": "StarCoder_374M",
    "StarCoder 37.4M HD": "StarCoder_374M_HD",
    "tiny_starcoder_py 164M": "tiny_starcoder_py_164M",
    "Qwen2.5-Coder 0.5B": "Qwen25-Coder_05B",
    "DeepSeek-Coder 1.3B": "DeepSeek-Coder_13B",
    "Qwen2.5-Coder 1.5B": "Qwen25-Coder_15B",
    "Qwen2.5-Coder 3B": "Qwen25-Coder_3B",
    "CodeLlama 7B": "CodeLlama_7B",
    "Qwen2.5-Coder 7B": "Qwen25-Coder_7B",
}
NUMBERS = {}


def note(key, value):
    NUMBERS[key] = value
    print("%-55s %s" % (key, value))


def rows():
    """y positions: the six models trained here, a gap, the seven published ones (top to bottom)."""
    y, out = 0.0, []
    for i, _ in enumerate(MODELS):
        if i == 6:
            y += 0.8
        out.append(y)
        y += 1.0
    return np.array(out)


def model_axis(ax, labels=True):
    y = rows()
    ax.set_yticks(y)
    ax.set_yticklabels(MODELS if labels else [])
    ax.set_ylim(y[-1] + 0.7, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    return y


def below(fig, ax, pad=0.075):
    """A figure-relative y just below the axes' tick labels, for a legend."""
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
        ax.transAxes.inverted()
    )
    return box.y0 - pad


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


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------------------------------------------------------------------------------------------
def fig_margin():
    """One pair with the model's mean lead A': its preference once renamed is A' + noise."""
    show = ["StarCoder 17.5M", "StarCoder 17.5M HD", "Qwen2.5-Coder 7B"]
    fig, axes = plt.subplots(
        len(show),
        1,
        figsize=(WIDTH * 0.84, 4.1),
        sharex=True,
        gridspec_kw=dict(hspace=0.62),
    )
    xs = np.linspace(-7.5, 11.0, 1200)
    for ax, label in zip(axes, show):
        r = A2N[label]["robust"]
        lead, s = r["A_rand"], r["sigma"]
        dens = np.exp(-0.5 * ((xs - lead) / s) ** 2) / (s * math.sqrt(2 * math.pi))
        top = dens.max()
        left, right = xs <= 0, xs >= 0
        ax.fill_between(xs[right], dens[right], color=NAME, alpha=0.22, lw=0)
        ax.fill_between(xs[left], dens[left], color=CUT, alpha=0.9, lw=0)
        ax.plot(xs, dens, color=NAME, lw=1.3)
        ax.axvline(0, color=INK, lw=0.9)
        # The lead: from zero to A', above the curve.
        ya = top * 1.18
        ax.annotate(
            "",
            xy=(lead, ya),
            xytext=(0, ya),
            arrowprops=dict(
                arrowstyle="-|>",
                color=STRUCT,
                lw=1.5,
                mutation_scale=9,
                shrinkA=0,
                shrinkB=0,
            ),
        )
        ax.text(
            lead + 0.25,
            ya,
            "lead $A'$ = %.1f" % lead,
            color=STRUCT,
            ha="left",
            va="center",
            fontsize=7.5,
        )
        # The noise: plus and minus one sigma at the curve's height there.
        ys = top * math.exp(-0.5)
        ax.annotate(
            "",
            xy=(lead + s, ys),
            xytext=(lead - s, ys),
            arrowprops=dict(
                arrowstyle="<|-|>",
                color=INK,
                lw=0.8,
                mutation_scale=7,
                shrinkA=0,
                shrinkB=0,
            ),
        )
        ax.text(
            lead + s + 0.25,
            ys,
            "noise $\\sigma$ = %.1f" % s,
            color=INK,
            ha="left",
            va="center",
            fontsize=7.5,
        )
        lost = phi(-lead / s)
        ax.text(
            -7.3,
            top * 0.95,
            "renaming flips it:\n%.0f%% of the time" % (100 * lost)
            if lost >= 0.005
            else "renaming flips it:\nalmost never",
            color=CUT,
            ha="left",
            va="top",
            fontsize=7.5,
        )
        ax.set_ylim(0, top * 1.42)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title("%s: $A'/\\sigma$ = %.1f" % (label, lead / s))
        note(
            "margin.%s" % label,
            dict(
                lead=round(lead, 3),
                sigma=round(s, 3),
                ratio=round(lead / s, 3),
                flipped=round(lost, 4),
            ),
        )
    axes[-1].set_xlabel(
        "preference for the right variable once both are renamed (logits)"
    )
    axes[-1].set_xlim(-7.5, 11.0)
    save(fig, "margin.pdf")


# ---------------------------------------------------------------------------------------------
GROUP_STYLE = [
    ("natural", "trained here, natural names", SEEN, "o"),
    ("diverse", "trained here, high diversity", UNSEEN, "s"),
    ("published", "published models", STABLE, "D"),
]
WHERE_LABELS = [
    "$A' \\leq 0$: points the wrong way",
    "0 to 1 $\\sigma$",
    "1 to 2 $\\sigma$",
    "2 to 3 $\\sigma$",
    "more than 3 $\\sigma$",
]
WHERE_COLORS = [CUT, "#c4e3c4", "#86c486", "#3f9f3f", "#006b00"]


def fig_lead_curve():
    fig = plt.figure(figsize=(WIDTH, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.42)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])

    # (a) Where the pairs' leads sit, model by model.
    y = model_axis(a)
    a.set_ylim(y[-1] + 0.7, -1.5)
    for yy, label in zip(y, MODELS):
        cell = LC["models"][label]
        shares = cell["where"]
        left = 0.0
        for share, color in zip(shares, WHERE_COLORS):
            a.barh(
                yy,
                share,
                left=left,
                height=0.62,
                color=color,
                edgecolor="white",
                linewidth=1.0,
            )
            left += share
        a.text(
            1.03,
            yy,
            "%.0f%%" % (100 * cell["obs"]),
            va="center",
            ha="left",
            fontsize=7.5,
            color=INK,
            transform=a.get_yaxis_transform(),
        )
        note(
            "where.%s" % label,
            dict(
                shares=[round(v, 3) for v in shares],
                obs=round(cell["obs"], 4),
                shares_A=[round(v, 3) for v in cell["where_A"]],
            ),
        )
    a.text(
        1.03,
        -1.0,
        "kept",
        va="center",
        ha="left",
        fontsize=7.5,
        color=MUTED,
        transform=a.get_yaxis_transform(),
    )
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    a.set_xlabel("share of the pairs")
    a.set_title("(a) Where the leads $A'$ sit")
    handles = [
        Patch(facecolor=c, edgecolor="white", label=t)
        for c, t in zip(WHERE_COLORS, WHERE_LABELS)
    ]
    a.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.62, below(fig, a)),
        ncol=2,
        bbox_transform=a.transAxes,
        fontsize=7.2,
    )

    # (b) How often the right variable is still preferred, by the lead in units of the noise.
    grid_x = np.linspace(-2.6, 7.6, 400)
    b.plot(grid_x, [phi(v) for v in grid_x], color=INK, lw=1.0, zorder=1)
    b.grid(color=GRID, lw=0.6)
    offsets = {"natural": -0.07, "diverse": 0.0, "published": 0.07}
    for key, text, color, marker in GROUP_STYLE:
        g = LC["groups"].get(key)
        if g is None:
            continue
        lo, hi = g["ci"]["bins"]
        xs, ys, el, eh = [], [], [], []
        for j, cell in enumerate(g["bins"]):
            if not cell["n"] or cell["n"] < 50:
                continue
            xs.append(cell["x"] + offsets[key])
            ys.append(cell["obs"])
            el.append(max(cell["obs"] - lo[j], 0))
            eh.append(max(hi[j] - cell["obs"], 0))
        b.errorbar(
            xs,
            ys,
            yerr=[el, eh],
            fmt=marker,
            color=color,
            ms=4.2,
            mec="white",
            mew=0.6,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
            label=text,
        )
        note(
            "curve.%s" % key,
            dict(
                n=g["n"],
                obs=round(g["obs"], 4),
                pred=round(g["pred"], 4),
                probit=[round(v, 3) for v in g["probit"]],
                probit_ci=[[round(v, 3) for v in row] for row in g["ci"]["probit"]],
                probit_eff=[round(v, 3) for v in g["probit_eff"]],
                bins=[
                    (
                        round(c["x"], 2),
                        int(c["n"]),
                        round(c["obs"], 3),
                        round(c["pred"], 3),
                    )
                    for c in g["bins"]
                    if c["n"]
                ],
            ),
        )
    b.set_xlim(-2.6, 7.6)
    b.set_ylim(-0.02, 1.04)
    b.set_xlabel("lead of the pair, $A'/\\sigma$")
    b.set_ylabel("share preferred once renamed")
    b.set_title("(b) Kept once renamed, by the lead")
    handles, labels = b.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK, lw=1.0))
    labels.append("$\\Phi(A'/\\sigma)$, the account (no parameter fitted)")
    b.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(-0.02, below(fig, b)),
        ncol=1,
        bbox_transform=b.transAxes,
        fontsize=7.2,
    )
    save(fig, "lead_curve.pdf")


# ---------------------------------------------------------------------------------------------
def fig_content():
    fig = plt.figure(figsize=(WIDTH, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.3)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    c = fig.add_subplot(gs[2])
    y = model_axis(a)
    model_axis(b, labels=False)
    model_axis(c, labels=False)
    for yy, label in zip(y, MODELS):
        cues = A2N[label]["cues"]
        rec, nrec = cues["S_recent"], cues["S_not_recent"]
        a.plot(
            [nrec, rec], [yy, yy], color=SOFT, lw=3.2, solid_capstyle="round", zorder=1
        )
        a.plot(nrec, yy, "o", ms=5.2, mfc="white", mec=STRUCT, mew=1.2, zorder=3)
        a.plot(rec, yy, "o", ms=5.2, color=STRUCT, mec="white", mew=0.6, zorder=3)
        r2 = cues["S_position"]
        b.barh(yy, r2, height=0.6, color=STRUCT, alpha=0.75)
        carry = V3["routes.tests.%s" % V3_KEY[label]]["carry12"]
        c.barh(yy, carry, height=0.6, color=STRUCT, alpha=0.75)
        c.text(
            carry + 0.03,
            yy,
            "%.0f%%" % (100 * carry),
            va="center",
            ha="left",
            fontsize=7,
            color=INK,
        )
        note(
            "content.%s" % label,
            dict(
                S_recent=round(rec, 3),
                S_not_recent=round(nrec, 3),
                gap=round(rec - nrec, 3),
                R2_position=round(r2, 3),
                carry12=round(carry, 3),
            ),
        )
    a.set_xlim(0, 7.6)
    a.set_xlabel("$A$ (logits)")
    a.set_title("(a) The lead $A$, by recency")
    a.grid(axis="x", color=GRID, lw=0.6)
    b.axvline(0, color=MUTED, lw=0.6)
    b.set_xlim(-0.08, 0.25)
    b.set_xticks([0, 0.1, 0.2])
    b.set_xticklabels(["0", "0.1", "0.2"])
    b.set_xlabel("$R^2$ of $A$, cross-validated")
    b.set_title("(b) Simple cues")
    b.grid(axis="x", color=GRID, lw=0.6)
    c.set_xlim(0, 1.18)
    c.set_xticks([0, 0.5, 1])
    c.set_xticklabels(["0", "50%", "100%"])
    c.set_xlabel("share of $A$ they carry")
    c.set_title("(c) The 12 best heads")
    c.grid(axis="x", color=GRID, lw=0.6)
    handles = [
        Line2D([], [], marker="o", ls="", ms=5.2, color=STRUCT, mec="white"),
        Line2D([], [], marker="o", ls="", ms=5.2, mfc="white", mec=STRUCT, mew=1.2),
    ]
    a.legend(
        handles,
        ["$a$ used more recently than $b$", "$b$ used more recently than $a$"],
        loc="upper left",
        bbox_to_anchor=(-0.55, below(fig, a)),
        ncol=2,
        bbox_transform=a.transAxes,
        fontsize=7.2,
    )
    save(fig, "content.pdf")


# ---------------------------------------------------------------------------------------------
def shares(label):
    r = A2N[label]["robust"]
    ceiling, renamed, original = (
        100 * r["A_positive"],
        100 * r["wins_unseen"],
        100 * r["wins_orig"],
    )
    return dict(
        ceiling=ceiling, renamed=renamed, original=original, gap=ceiling - renamed
    )


CONT = {
    arch: {
        cond: "%s +3,000 steps, %s" % (arch, text)
        for cond, text in (
            ("plain", "more training alone"),
            ("random", "random strings"),
            ("familiar", "frequent names, random roles"),
            ("exchange", "own names, moved"),
        )
    }
    for arch in ("StarCoder 17.5M", "Llama 18.3M", "StarCoder 37.4M")
}


def comparisons():
    """(kind, label, model, control): the change of the ceiling and of the gap, model against control."""
    out = []
    for m in MODELS[6:]:
        out.append(("size", "%s vs StarCoder 17.5M" % m, m, "StarCoder 17.5M"))
    out.append(
        ("size_ours", "StarCoder 37.4M vs 17.5M", "StarCoder 37.4M", "StarCoder 17.5M")
    )
    for arch in ("StarCoder 17.5M", "Llama 18.3M", "StarCoder 37.4M"):
        out.append(("hd", "%s HD vs natural" % arch, arch + " HD", arch))
        for cond in ("random", "familiar", "exchange"):
            out.append(
                (
                    cond,
                    "%s: %s vs more training" % (arch, cond),
                    CONT[arch][cond],
                    CONT[arch]["plain"],
                )
            )
    return out


COMP_STYLE = {
    "size": ("published model vs StarCoder 17.5M", INK, "D", True),
    "size_ours": ("StarCoder 37.4M vs 17.5M", INK, "D", False),
    "hd": ("high diversity vs natural names", UNSEEN, "o", False),
    "random": ("continued: random strings", UNSEEN, "o", True),
    "familiar": ("continued: frequent names, random roles", SEEN, "s", True),
    "exchange": ("continued: own names, moved", STABLE, "^", True),
}


def fig_ceiling():
    fig = plt.figure(figsize=(WIDTH, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.5)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])

    # (a) Per model: original, ceiling, renamed.
    y = model_axis(a)
    a.set_ylim(y[-1] + 0.7, -1.5)
    for yy, label in zip(y, MODELS):
        s = shares(label)
        a.plot(
            [s["renamed"] / 100, s["ceiling"] / 100],
            [yy, yy],
            color=SOFT,
            lw=3.4,
            solid_capstyle="round",
            zorder=1,
        )
        a.plot(
            s["original"] / 100,
            yy,
            "o",
            ms=4.6,
            color=ORIGINAL,
            mec="white",
            mew=0.6,
            zorder=2,
        )
        a.plot(
            s["ceiling"] / 100,
            yy,
            "D",
            ms=4.8,
            color=STRUCT,
            mec="white",
            mew=0.6,
            zorder=3,
        )
        a.plot(
            s["renamed"] / 100,
            yy,
            "o",
            ms=5.0,
            color=UNSEEN,
            mec="white",
            mew=0.6,
            zorder=4,
        )
        a.text(
            1.005,
            yy,
            "%.0f" % s["gap"],
            va="center",
            ha="left",
            fontsize=7.2,
            color=INK,
            transform=a.get_yaxis_transform(),
        )
        note("ceiling.%s" % label, {k: round(v, 2) for k, v in s.items()})
    a.text(
        1.005,
        -1.0,
        "gap",
        va="center",
        ha="left",
        fontsize=7.2,
        color=MUTED,
        transform=a.get_yaxis_transform(),
    )
    a.set_xlim(0.7, 1.0)
    a.set_xticks([0.7, 0.8, 0.9, 1.0])
    a.set_xticklabels(["0.7", "0.8", "0.9", "1"])
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_xlabel("share of the pairs")
    a.set_title("(a) Ceiling and gap")
    handles = [
        Line2D([], [], marker="o", ls="", ms=4.6, color=ORIGINAL, mec="white"),
        Line2D([], [], marker="D", ls="", ms=4.8, color=STRUCT, mec="white"),
        Line2D([], [], marker="o", ls="", ms=5.0, color=UNSEEN, mec="white"),
    ]
    a.legend(
        handles,
        [
            "right with the original names",
            "ceiling: the lead $A$ points to $a$",
            "right once every variable is renamed",
        ],
        loc="upper left",
        bbox_to_anchor=(-0.7, below(fig, a)),
        ncol=1,
        bbox_transform=a.transAxes,
        fontsize=7.2,
    )

    # (b) Each change against its control: the ceiling and the gap.
    top, bottom, right = 10.5, -2.0, 16.0
    for total in (5, 10, 15, 20, 25):
        xs = np.linspace(-2, right, 50)
        b.plot(xs, total - xs, color=SOFT, lw=0.8, ls=(0, (3, 2)), zorder=0)
        if (
            total - bottom <= right - 0.6
        ):  # the line meets the bottom edge: label to its right
            b.text(
                total - bottom + 0.3,
                bottom + 0.15,
                "+%d" % total,
                fontsize=6.8,
                color=MUTED,
                ha="left",
                va="bottom",
            )
        else:  # it meets the right edge: label just above it
            b.text(
                right - 0.15,
                total - right + 0.3,
                "+%d" % total,
                fontsize=6.8,
                color=MUTED,
                ha="right",
                va="bottom",
            )
    b.axhline(0, color=MUTED, lw=0.6)
    b.axvline(0, color=MUTED, lw=0.6)
    seen = set()
    for kind, text, model, control in comparisons():
        s, c = shares(model), shares(control)
        dx, dy = s["ceiling"] - c["ceiling"], c["gap"] - s["gap"]
        name, color, marker, filled = COMP_STYLE[kind]
        b.plot(
            dx,
            dy,
            marker,
            ms=5.0 if marker != "D" else 4.6,
            color=color if filled else "white",
            mec=color,
            mew=1.0 if not filled else 0.6,
            ls="",
            zorder=3,
            label=None if kind in seen else name,
        )
        seen.add(kind)
        note(
            "change.%s" % text,
            dict(
                ceiling=round(dx, 2),
                gap_reduction=round(dy, 2),
                renamed=round(dx + dy, 2),
            ),
        )
    b.set_xlim(-2, 16)
    b.set_ylim(bottom, top)
    b.set_xlabel("change of the ceiling (points)")
    b.set_ylabel("reduction of the gap (points)")
    b.set_title("(b) What size and the names change")
    b.legend(
        loc="upper left",
        bbox_to_anchor=(-0.3, below(fig, b)),
        ncol=1,
        bbox_transform=b.transAxes,
        fontsize=7.2,
    )
    save(fig, "ceiling.pdf")


def table_ceiling():
    """Rows of the ceiling table: the 13 models, then the continued trainings."""

    def row(label, shown):
        r = A2N[label]["robust"]
        s = shares(label)
        return (
            " & ".join(
                [
                    shown,
                    "%.1f" % r["A"],
                    "%.1f" % r["D"],
                    "%.1f" % r["A_rand"],
                    "%.1f" % r["sigma"],
                    "%.1f" % r["ratio_rand"],
                    "%.1f" % s["original"],
                    "%.1f" % s["ceiling"],
                    "%.1f" % s["renamed"],
                    "%.1f" % s["gap"],
                ]
            )
            + " \\\\"
        )

    lines = []
    for i, label in enumerate(MODELS):
        if i == 6:
            lines.append("\\midrule")
        lines.append(row(label, label.replace("_", "\\_")))
    lines.append("\\midrule")
    for arch in ("StarCoder 17.5M", "Llama 18.3M", "StarCoder 37.4M"):
        for cond, text in (
            ("plain", "more training"),
            ("random", "random strings"),
            ("familiar", "frequent names"),
            ("exchange", "own names, moved"),
        ):
            lines.append(row(CONT[arch][cond], "%s, %s" % (arch, text)))
    (OUT / "ceiling.tex").write_text("\n".join(lines) + "\n")
    print("wrote ceiling.tex")


if __name__ == "__main__":
    ALL = dict(
        margin=fig_margin,
        ceiling=fig_ceiling,
        table=table_ceiling,
        lead_curve=fig_lead_curve,
        content=fig_content,
    )
    chosen = sys.argv[2:] or list(ALL)
    for name in chosen:
        ALL[name]()
    stem = "numbers_answers3" + ("" if not sys.argv[2:] else "_" + "_".join(chosen))
    (OUT / (stem + ".json")).write_text(json.dumps(NUMBERS, indent=1))
    print("wrote %s.json" % stem)
