"""The paper's mechanism figure (fig_mechanism.pdf), from stored numbers only; no model is run.

  answers2_numbers.json                   ../answers2 (answers2_analysis.py): the pairs' terms,
                                          the share predicted by the account and the share measured
  numbers_summary_v3_forcing_suite.json   this folder (a copy of the third summary's numbers):
                                          forced attention with any unseen names and with stable names
  158M values                             the paper, Appendix E.2: three copy heads repair 70% (low
                                          diversity) and 76% (high diversity) of the failures

  python make_paper_fig.py <output folder>

(A) forced attention with unseen names and with stable unseen names, three copy heads;
(B) the share of the pairs kept once every variable is renamed, predicted against measured (25);
(C) per model: right with the original names, the ceiling, right once renamed.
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

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
A2N = json.loads(
    (
        Path(__file__).resolve().parent.parent / "answers2/answers2_numbers.json"
    ).read_text()
)
FORCE = json.loads((HERE / "numbers_summary_v3_forcing_suite.json").read_text())

ORIGINAL, UNSEEN, SEEN, STABLE = "#9b9b97", "#eb6834", "#2a78d6", "#6250d6"
STRUCT = "#008300"
INK, MUTED, GRID, SOFT = "#1f1f1e", "#6b6a66", "#e6e5e1", "#d4d3ce"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 5,
        "axes.labelsize": 7,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "legend.frameon": False,
        "legend.fontsize": 6.3,
        "legend.handlelength": 1.0,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
    }
)

TRAINED = [
    "StarCoder 17.5M",
    "StarCoder 17.5M HD",
    "Llama 18.3M",
    "Llama 18.3M HD",
    "StarCoder 37.4M",
    "StarCoder 37.4M HD",
]
PUBLISHED = [
    "tiny_starcoder_py 164M",
    "Qwen2.5-Coder 0.5B",
    "DeepSeek-Coder 1.3B",
    "Qwen2.5-Coder 1.5B",
    "Qwen2.5-Coder 3B",
    "CodeLlama 7B",
    "Qwen2.5-Coder 7B",
]
FORCE_KEY = {
    "StarCoder 17.5M": "StarCoder_175M",
    "StarCoder 17.5M HD": "StarCoder_175M_HD",
    "Llama 18.3M": "Llama_183M",
    "Llama 18.3M HD": "Llama_183M_HD",
    "StarCoder 37.4M": "StarCoder_374M",
    "StarCoder 37.4M HD": "StarCoder_374M_HD",
}
M158 = {
    "low diversity": 0.70,
    "high diversity": 0.76,
}  # the paper, Appendix E.2, three copy heads
NUMBERS = {}


def note(key, value):
    NUMBERS[key] = value
    print("%-58s %s" % (key, value))


def group(label):
    if "+3,000 steps" in label:
        return "continued"
    if label in PUBLISHED:
        return "published"
    return "diverse" if label.endswith("HD") else "natural"


W, H = 5.5, 2.0
fig = plt.figure(figsize=(W, H))
BOT, AXH = 0.40, 1.28  # axes bottom and height, inches


def axes_at(x0, w):
    return fig.add_axes([x0 / W, BOT / H, w / W, AXH / H])


a = axes_at(0.43, 0.76)
b = axes_at(1.60, AXH)  # square
c = axes_at(3.98, 1.30)
TITLE_Y = (BOT + AXH + 0.17) / H
for x0, text in (
    (0.02, "A. Forced attention"),
    (1.31, "B. Renaming, predicted"),
    (3.06, "C. Ceiling and gap"),
):
    fig.text(
        x0 / W,
        TITLE_Y,
        text,
        fontsize=7.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
    )

# (A) Forced attention: any unseen names, and unseen names that split into the same tokens everywhere.
any_names = [FORCE["forcing." + FORCE_KEY[m]]["samelen_copy"] for m in TRAINED]
stable = [FORCE["forcing." + FORCE_KEY[m]]["stable_copy"] for m in TRAINED]
absent = [FORCE["forcing." + FORCE_KEY[m]]["absent_unseen"] for m in TRAINED]
for m, x, y, z in zip(TRAINED, any_names, stable, absent):
    note("force.%s" % m, dict(any=round(x, 4), stable=round(y, 4), absent=round(z, 4)))
xs = np.array([0.0, 1.0])
means = [float(np.mean(any_names)), float(np.mean(stable))]
a.bar(
    xs,
    means,
    width=0.66,
    color=[UNSEEN, STABLE],
    alpha=0.25,
    edgecolor=[UNSEEN, STABLE],
    lw=0.8,
    zorder=1,
)
jit = np.linspace(-0.19, 0.19, len(TRAINED))
for j, (x, y, m) in enumerate(zip(any_names, stable, TRAINED)):
    hd = m.endswith("HD")
    for xx, v, col in ((xs[0], x, UNSEEN), (xs[1], y, STABLE)):
        a.plot(
            xx + jit[j],
            v,
            "o",
            ms=3.2,
            color=col,
            mfc="white" if hd else col,
            mec=col,
            mew=0.8,
            zorder=3,
        )
for x, v in zip(xs, means):
    a.text(
        x, 1.03, "%.0f%%" % (100 * v), ha="center", va="bottom", fontsize=6.5, color=INK
    )
note(
    "force.mean",
    dict(
        any=round(means[0], 4),
        stable=round(means[1], 4),
        absent_range=(round(min(absent), 4), round(max(absent), 4)),
    ),
)
a.set_xticks(xs)
a.set_xticklabels(["any", "stable"])
a.set_xlabel("unseen names", labelpad=2)
a.set_xlim(-0.55, 1.55)
a.set_ylim(0, 1.1)
a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a.set_yticklabels(["0", "25", "50", "75", "100"])
a.set_ylabel("failures repaired (%)", labelpad=2)
a.grid(axis="y", color=GRID, lw=0.6)

# (B) The account's prediction against the measurement, 25 models and trainings.
STYLE = {
    "natural": ("ours", SEEN, "o", 3.4, None),
    "diverse": ("ours, HD", UNSEEN, "o", 3.4, "white"),
    "continued": ("ours, continued", ORIGINAL, "s", 2.6, None),
    "published": ("released", STABLE, "D", 3.2, None),
}
lo, hi = 0.69, 0.99
b.plot([lo, hi], [lo, hi], color=SOFT, lw=0.9, ls=(0, (3, 2)), zorder=0)
dev = []
for label, v in A2N.items():
    r = v["robust"]
    g = group(label)
    name, color, marker, ms, face = STYLE[g]
    b.plot(
        r["pred_rand"],
        r["wins_unseen"],
        marker,
        ms=ms,
        color=color,
        mfc=face or color,
        mec=color,
        mew=0.8 if face else 0.4,
        zorder=3 if g != "continued" else 2,
    )
    dev.append(abs(r["pred_rand"] - r["wins_unseen"]))
note(
    "law",
    dict(
        n=len(dev),
        max_dev_points=round(100 * max(dev), 2),
        mean_dev_points=round(100 * float(np.mean(dev)), 2),
        r=round(
            float(
                np.corrcoef(
                    [v["robust"]["pred_rand"] for v in A2N.values()],
                    [v["robust"]["wins_unseen"] for v in A2N.values()],
                )[0, 1]
            ),
            4,
        ),
    ),
)
b.set_xlim(lo, hi)
b.set_ylim(lo, hi)
ticks = [0.7, 0.8, 0.9]
b.set_xticks(ticks)
b.set_yticks(ticks)
b.set_xticklabels(["70", "80", "90"])
b.set_yticklabels(["70", "80", "90"])
b.grid(color=GRID, lw=0.6)
b.set_xlabel(r"predicted (%)", labelpad=2)
b.set_ylabel("measured (%)", labelpad=2)
b.legend(
    [
        Line2D(
            [],
            [],
            marker=STYLE[g][2],
            ls="",
            ms=STYLE[g][3],
            color=STYLE[g][1],
            mfc=STYLE[g][4] or STYLE[g][1],
        )
        for g in ("natural", "diverse", "continued", "published")
    ],
    [STYLE[g][0] for g in ("natural", "diverse", "continued", "published")],
    loc="upper left",
    bbox_to_anchor=(-0.02, 1.02),
    fontsize=5.9,
    handletextpad=0.3,
    labelspacing=0.22,
)

# (C) Per model: right with the original names, the ceiling, right once every variable is renamed.
models = TRAINED + PUBLISHED
SHORT = {
    "tiny_starcoder_py 164M": "tiny_starcoder_py",
    "Qwen2.5-Coder 0.5B": "Qwen 0.5B",
    "DeepSeek-Coder 1.3B": "DeepSeek 1.3B",
    "Qwen2.5-Coder 1.5B": "Qwen 1.5B",
    "Qwen2.5-Coder 3B": "Qwen 3B",
    "CodeLlama 7B": "CodeLlama 7B",
    "Qwen2.5-Coder 7B": "Qwen 7B",
}
y, pos = 0.0, []
for i, _ in enumerate(models):
    if i == len(TRAINED):
        y += 0.6
    pos.append(y)
    y += 1.0
pos = np.array(pos)
for yy, m in zip(pos, models):
    r = A2N[m]["robust"]
    ceiling, renamed, original = r["A_positive"], r["wins_unseen"], r["wins_orig"]
    c.plot(
        [renamed, ceiling],
        [yy, yy],
        color=SOFT,
        lw=2.4,
        solid_capstyle="round",
        zorder=1,
    )
    c.plot(original, yy, "|", ms=4.6, mew=1.0, color=ORIGINAL, zorder=2)
    c.plot(ceiling, yy, "D", ms=3.3, color=STRUCT, mec="white", mew=0.4, zorder=3)
    c.plot(renamed, yy, "o", ms=3.5, color=UNSEEN, mec="white", mew=0.4, zorder=4)
    c.text(
        1.015,
        yy,
        "%.0f" % (100 * (ceiling - renamed)),
        va="center",
        ha="left",
        fontsize=6.0,
        color=INK,
        transform=c.get_yaxis_transform(),
    )
    note(
        "ceiling.%s" % m,
        dict(
            original=round(100 * original, 1),
            ceiling=round(100 * ceiling, 1),
            renamed=round(100 * renamed, 1),
            gap=round(100 * (ceiling - renamed), 1),
        ),
    )
c.text(
    1.015,
    -1.25,
    "gap",
    va="center",
    ha="left",
    fontsize=6.0,
    color=MUTED,
    transform=c.get_yaxis_transform(),
)
c.set_yticks(pos)
c.set_yticklabels([SHORT.get(m, m) for m in models], fontsize=6.0)
c.set_ylim(pos[-1] + 0.6, -1.7)
c.tick_params(axis="y", length=0, pad=2)
c.spines["left"].set_visible(False)
c.set_xlim(0.7, 1.0)
c.set_xticks([0.7, 0.8, 0.9, 1.0])
c.set_xticklabels(["70", "80", "90", "100"])
c.grid(axis="x", color=GRID, lw=0.6)
c.set_xlabel("right variable preferred (%)", labelpad=2)
c.legend(
    [
        Line2D([], [], marker="|", ls="", ms=4.6, mew=1.0, color=ORIGINAL),
        Line2D([], [], marker="D", ls="", ms=3.3, color=STRUCT, mec="white"),
        Line2D([], [], marker="o", ls="", ms=3.5, color=UNSEEN, mec="white"),
    ],
    ["original names", "ceiling", "renamed"],
    loc="lower left",
    bbox_to_anchor=(-0.03, -0.03),
    fontsize=5.9,
    handletextpad=0.3,
    labelspacing=0.22,
)

fig.savefig(OUT / "fig_mechanism.pdf", pad_inches=0.01)
fig.savefig(OUT / "fig_mechanism.png", dpi=220, pad_inches=0.02)
(OUT / "fig_mechanism_numbers.json").write_text(json.dumps(NUMBERS, indent=1))
print("wrote", OUT / "fig_mechanism.pdf")

# Numbers quoted in the text, recomputed here.
r = {m: A2N[m]["robust"] for m in A2N}
for arch in ("StarCoder 17.5M", "Llama 18.3M", "StarCoder 37.4M"):
    n, d = r[arch], r[arch + " HD"]
    note(
        "hd.%s" % arch,
        dict(
            sigma_change=round(d["sigma"] / n["sigma"] - 1, 4),
            ArA_natural=round(n["A_rand"] / n["A"], 3),
            ArA_hd=round(d["A_rand"] / d["A"], 3),
            ceiling_change=round(100 * (d["A_positive"] - n["A_positive"]), 2),
            gap_nat=round(100 * (n["A_positive"] - n["wins_unseen"]), 2),
            gap_hd=round(100 * (d["A_positive"] - d["wins_unseen"]), 2),
            kept_change=round(100 * (d["wins_unseen"] - n["wins_unseen"]), 2),
            D_change=round(d["D"] / n["D"] - 1, 4),
        ),
    )
s, q = r["StarCoder 17.5M"], r["Qwen2.5-Coder 7B"]
note(
    "size.sc17_to_qwen7",
    dict(
        kept=round(100 * (q["wins_unseen"] - s["wins_unseen"]), 2),
        ceiling=round(100 * (q["A_positive"] - s["A_positive"]), 2),
        gap=round(
            100
            * (
                (s["A_positive"] - s["wins_unseen"])
                - (q["A_positive"] - q["wins_unseen"])
            ),
            2,
        ),
        Ar=(round(s["A_rand"], 2), round(q["A_rand"], 2)),
        sigma=(round(s["sigma"], 2), round(q["sigma"], 2)),
        ratio=(round(s["A_rand"] / s["sigma"], 2), round(q["A_rand"] / q["sigma"], 2)),
    ),
)
orig_minus_ceiling = [100 * (v["wins_orig"] - v["A_positive"]) for v in r.values()]
note(
    "original_minus_ceiling",
    (round(min(orig_minus_ceiling), 2), round(max(orig_minus_ceiling), 2)),
)
note(
    "D_share",
    (
        round(min(v["D_share"] for k, v in r.items() if "+3,000" not in k), 3),
        round(max(v["D_share"] for k, v in r.items() if "+3,000" not in k), 3),
    ),
)
(OUT / "fig_mechanism_numbers.json").write_text(json.dumps(NUMBERS, indent=1))
