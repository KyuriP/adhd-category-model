"""Draw the five main figures of the theory paper from saved results.

Reads results/theory_sims.json, results/theory_checks.json,
results/theory_snapshots.json and results/repeated_sensitivity.json.
Writes figures/theory/fig1.pdf to fig5.pdf, with PNG copies.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrow, Polygon, Rectangle
from scipy.stats import norm as N01

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures" / "theory"
CM = 1 / 2.54

INK = "#22313F"      # text and neutral marks
TEAL = "#2F6F7E"     # narrowing
RUST = "#B5432A"     # broadening
OCHRE = "#C8962E"    # balanced selection
SAND = "#E9DFC9"
PAPER = "#F4F0E8"
GREY = "#9A9488"
LIGHT = "#D9D4CA"
QCOL = {0.05: TEAL, 0.5: OCHRE, 0.9: RUST}
BREADTH = LinearSegmentedColormap.from_list("breadth", [TEAL, "#9DB7B5", "#EDE5D3", "#D9A27E", RUST])

plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 7.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Fira Sans",
    "mathtext.it": "Fira Sans:italic", "mathtext.bf": "Fira Sans:bold",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RES / name).read_text())


HEADS = []


def head(ax, letter, title, dx=0.0):
    """Queue a panel heading, placed above the panel by place_heads."""
    HEADS.append((ax, letter, title, dx))


def place_heads(fig, pad=0.012):
    """Put each heading above its panel, level with the other headings in its row."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(r).transformed(inv) for ax, *_ in HEADS]
    rows = [ax.get_subplotspec().rowspan.start for ax, *_ in HEADS]
    top = {row: max(bb.y1 for bb, rw in zip(boxes, rows) if rw == row) for row in set(rows)}
    for (ax, letter, title, dx), bb, row in zip(HEADS, boxes, rows):
        y = top[row] + pad
        fig.text(bb.x0 + dx, y, letter, fontsize=9.5, fontweight="semibold", va="bottom")
        fig.text(bb.x0 + dx + 0.42 / (fig.get_figwidth() * 2.54), y, title, fontsize=8, va="bottom")
    HEADS.clear()


def signed(v):
    """Signed number with a true minus sign."""
    return f"{v:+.1f}".replace("-", "\u2212")


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# Figure 1: the model ---------------------------------------------------------

BOXES = np.array([(-1.9, -1.4), (-1.6, 0.5), (-1.5, 1.5), (-1.1, -0.5), (-1.0, 1.0), (-0.6, -1.5),
                  (-0.6, 0.4), (-0.4, 1.3), (0.0, -0.8), (0.1, 0.2), (0.4, -1.6), (0.5, 0.7),
                  (0.6, 1.6), (0.9, -0.6), (1.0, 1.0), (1.5, 0.9), (1.4, -0.8), (2.0, 0.5),
                  (1.7, 1.8), (-0.2, 1.8), (1.5, -0.2), (-1.3, -1.9), (0.8, -1.95), (-2.0, 0.2)])
BOX1, BOX2 = 20, 19
LIM = 2.4


def space(ax, xlabel=True, ylabel=True):
    ax.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), aspect="equal")
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    for s in ("left", "bottom"):
        ax.spines[s].set_bounds(-LIM, LIM)
    if xlabel:
        ax.set_xlabel("Height score")
    if ylabel:
        ax.set_ylabel("Width score")


def boundary(ax, phi, b, **kw):
    """Draw cos(phi) x + sin(phi) y = b across the panel."""
    c, s = np.cos(phi), np.sin(phi)
    t = np.linspace(-6, 6, 2)
    x0, y0 = b * c, b * s
    ax.plot(x0 - s * t, y0 + c * t, **kw)


def shade(ax, phi, b, color, alpha):
    g = np.linspace(-LIM, LIM, 400)
    X, Y = np.meshgrid(g, g)
    inc = (np.cos(phi) * X + np.sin(phi) * Y > b).astype(float)
    ax.contourf(X, Y, inc, levels=[0.5, 1.5], colors=[color], alpha=alpha)


def judge(phi, b, pts=BOXES):
    return np.cos(phi) * pts[:, 0] + np.sin(phi) * pts[:, 1] > b


def dots(ax, inc, ring=None):
    ax.scatter(*BOXES[~inc].T, s=22, color=LIGHT, edgecolors="white", lw=0.6, zorder=3)
    ax.scatter(*BOXES[inc].T, s=22, color=RUST, edgecolors="white", lw=0.6, zorder=3)
    if ring is not None and ring.any():
        ax.scatter(*BOXES[ring].T, s=70, facecolors="none", edgecolors=INK, lw=0.8, zorder=4)
    for k, lab in ((BOX1, "1"), (BOX2, "2")):
        x, y = BOXES[k]
        ax.text(x + 0.17, y + 0.12, lab, fontsize=8, fontweight="bold", zorder=5)


def fig1():
    fig = plt.figure(figsize=(12.4 * CM, 12.6 * CM))
    gs = fig.add_gridspec(2, 2, wspace=0.18, hspace=0.32)
    phi0, b0 = np.pi / 4, 1.0
    base = judge(phi0, b0)

    def breadth(ax, b):
        ax.text(-2.25, -2.35, f"{100 * (1 - N01.cdf(b)):.0f}% of all cases", fontsize=7, color=RUST, va="bottom")

    ax = fig.add_subplot(gs[0, 0])
    shade(ax, phi0, b0, RUST, 0.08)
    boundary(ax, phi0, b0, color=INK, lw=1.2)
    dots(ax, base)
    space(ax, xlabel=False)
    breadth(ax, b0)
    head(ax, "a", "A rule for large boxes")

    ax = fig.add_subplot(gs[0, 1])
    b1 = 0.3
    low = judge(phi0, b1)
    shade(ax, phi0, b1, RUST, 0.08)
    boundary(ax, phi0, b0, color=GREY, lw=0.9, ls=(0, (3, 2)))
    boundary(ax, phi0, b1, color=INK, lw=1.2)
    dots(ax, low, ring=low & ~base)
    space(ax, xlabel=False, ylabel=False)
    breadth(ax, b1)
    head(ax, "b", "Lower the cutoff")

    ax = fig.add_subplot(gs[1, 0])
    phi2 = np.deg2rad(20)
    tilt = judge(phi2, b0)
    shade(ax, phi2, b0, RUST, 0.08)
    boundary(ax, phi0, b0, color=GREY, lw=0.9, ls=(0, (3, 2)))
    boundary(ax, phi2, b0, color=INK, lw=1.2)
    dots(ax, tilt, ring=tilt != base)
    space(ax)
    breadth(ax, b0)
    head(ax, "c", "Change the weights")

    # (d) One update after a disagreement.
    ax = fig.add_subplot(gs[1, 1])
    eta = 0.28
    pL, bL = np.deg2rad(30), 1.25
    pS, bS = np.deg2rad(60), 0.55
    pN, bN = pL + eta * (pS - pL), bL + eta * (bS - bL)
    case = np.array([0.15, 1.15])
    boundary(ax, pS, bS, color=INK, lw=1.2)
    boundary(ax, pL, bL, color=GREY, lw=0.9, ls=(0, (3, 2)))
    boundary(ax, pN, bN, color=RUST, lw=1.4)
    ax.scatter(*case, s=60, marker="*", color=OCHRE, edgecolors=INK, lw=0.4, zorder=5)
    ax.text(-2.25, 1.45, "source", fontsize=7, color=INK, va="top")
    ax.text(0.28, 2.2, "before", fontsize=7, color=GREY, ha="left")
    ax.text(-0.66, 2.2, "after", fontsize=7, color=RUST, ha="right")
    space(ax, ylabel=False)
    head(ax, "d", "Learning after a disagreement")
    place_heads(fig)
    return fig


# Figure 2: selection sets the direction ---------------------------------------

def fig2(th, chk):
    fig = plt.figure(figsize=(17.8 * CM, 15.0 * CM))
    gs = fig.add_gridspec(2, 2, wspace=0.55, hspace=0.42, width_ratios=[1, 1.15])

    # (a) Two cutoffs on the same weights.
    ax = fig.add_subplot(gs[0, 0])
    bare(ax)
    g = np.linspace(-3.2, 3.2, 300)
    X, Y = np.meshgrid(g, g)
    s = (X + Y) / np.sqrt(2)
    bA, bB = 0.84, 1.28
    ax.contourf(X, Y, (s > bA).astype(float) + (s > bB), levels=[0.5, 1.5, 2.5],
                colors=[RUST, "#C9B79A"], alpha=0.85)
    ax.contour(X, Y, np.exp(-(X ** 2 + Y ** 2) / 2), levels=[0.05, 0.25, 0.55, 0.85],
               colors=INK, linewidths=0.35, alpha=0.45)
    for bb, ls in ((bA, "-"), (bB, (0, (3, 1.5)))):
        ax.plot(g, bb * np.sqrt(2) - g, color=INK, lw=1.0, ls=ls)
    ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal")
    ax.annotate("", xy=(3.1, -3.15), xytext=(-3.1, -3.15),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=7))
    ax.annotate("", xy=(-3.15, 3.1), xytext=(-3.15, -3.1),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=7))
    ax.text(0, -3.5, "height score", ha="center", va="top", color=GREY)
    ax.text(-3.5, 0, "width score", ha="right", va="center", rotation=90, color=GREY)
    ax.text(2.1, 2.45, "both\ninclude", ha="center", fontsize=8, linespacing=1.1)
    ax.annotate("only A includes", xy=(0.95, -0.15), xytext=(1.15, -2.2), fontsize=8,
                color=RUST, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=RUST))
    ax.text(-0.6, 2.5, "A", fontsize=9, fontweight="bold")
    ax.text(0.05, 2.5, "B", fontsize=9, fontweight="bold")
    head(ax, "a", "Two definitions of the same cases")

    # (b) Waffle grids for the 100-case example.
    ax = fig.add_subplot(gs[0, 1])
    bare(ax)
    both, onlyA = range(0, 10), range(10, 20)

    def grid(x0, pool, title, note, sub):
        for k in range(100):
            r, c = divmod(k, 10)
            in_pool = k in pool
            if k in onlyA:
                col = RUST if in_pool else "#E8C7BA"
            elif k in both:
                col = "#C9B79A" if in_pool else "#EEE6D6"
            else:
                col = "#D5D9D6" if in_pool else "#F3F3F0"
            ax.add_patch(Rectangle((x0 + c, 9 - r), 0.86, 0.86, color=col, lw=0))
        ax.text(x0 + 4.9, 10.5, title, ha="center", va="bottom", fontsize=8, linespacing=1.2)
        ax.text(x0 + 4.9, -0.8, note, ha="center", va="top", fontsize=9, fontweight="bold",
                color=RUST if "broadens" in note else TEAL)
        ax.text(x0 + 4.9, -2.55, sub, ha="center", va="top", fontsize=7.5, color=GREY)
    grid(0, set(range(0, 20)), "A shows a case\nA includes", "B broadens", "1 in 2 disputed")
    grid(13, set(range(10, 100)), "B shows a case\nB excludes", "A narrows", "1 in 9 disputed")
    ax.set(xlim=(-0.5, 23.5), ylim=(-4.0, 13.2), aspect="equal")
    head(ax, "b", "Which cases reveal disagreement")

    # (c) One round across starting breadth and q.
    ax = fig.add_subplot(gs[1, 0])
    gr = th["one_round"]
    pis, qs = np.array(gr["pi"]), np.array(gr["q"])
    z = 100 * np.array(gr["change"])                 # rows q, columns starting breadth, points
    ax.add_patch(Polygon([(0, 0), (1, 1), (0, 1)], color=RUST, alpha=0.07, lw=0))
    ax.add_patch(Polygon([(0, 0), (1, 1), (1, 0)], color=TEAL, alpha=0.07, lw=0))
    ax.plot([0, 1], [0, 1], color=INK, lw=0.6, ls=(0, (2, 2)))
    scale = 0.075 / np.abs(z).max()
    for i, q in enumerate(qs):
        for j, p in enumerate(pis):
            dx = z[i, j] * scale
            col = RUST if dx > 0 else TEAL
            ax.add_patch(FancyArrow(p - dx / 2, q, dx, 0, width=0.006, head_width=0.032,
                                    head_length=min(0.025, abs(dx) * 0.6), length_includes_head=True,
                                    color=col, lw=0))
    ax.text(0.2, 0.86, "broadens", color=RUST, fontsize=8.5, ha="center")
    ax.text(0.8, 0.12, "narrows", color=TEAL, fontsize=8.5, ha="center")
    ax.text(0.97, 0.9, r"$q=\pi$", rotation=45, fontsize=8, ha="right")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
           xlabel=r"Starting category breadth, $\pi$", ylabel=r"Chance of an included case, $q$")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    head(ax, "c", "Change after one round")

    # (d) Where narrowing turns into broadening, across settings.
    ax = fig.add_subplot(gs[1, 1])
    labels = {"baseline": "Baseline", "spread of cutoffs 0.1": "Cutoff spread 0.1",
              "spread of cutoffs 0.2": "Cutoff spread 0.2", "spread of cutoffs 0.45": "Cutoff spread 0.45",
              "no angle spread": "Equal weights", "angle spread 30 degrees": "Angle spread 30°",
              "small differences": "Equal weights, spread 0.1", "eta 0.1": r"$\eta=0.1$",
              "eta 0.5": r"$\eta=0.5$", "narrow start": "Narrower start", "broad start": "Broader start",
              "majority category": "Category of most cases"}
    rows = chk["robustness"]
    for k, r in enumerate(rows):
        y = len(rows) - 1 - k
        pi, sw, sc = r["breadth_at_mean_cutoff"], r["switch"], r["switch_cutoff"]
        ax.plot([pi, sw], [y, y], color=LIGHT, lw=2.2, solid_capstyle="butt", zorder=1)
        ax.plot([pi, pi], [y - 0.28, y + 0.28], color=INK, lw=1.0, zorder=2)
        ax.plot(sc, y, "o", ms=4.2, mfc="white", mec=INK, mew=0.8, zorder=3)
        ax.plot(sw, y, "o", ms=4.2, color=OCHRE, mec=INK, mew=0.5, zorder=4)
    ly = len(rows) + 0.25
    ax.plot([0.10, 0.10], [ly - 0.25, ly + 0.25], color=INK, lw=1.0)
    ax.text(0.115, ly, r"$\pi$", va="center", fontsize=8)
    ax.plot(0.22, ly, "o", ms=4.2, mfc="white", mec=INK, mew=0.8)
    ax.text(0.237, ly, "cutoff switch", va="center", fontsize=7.5)
    ax.plot(0.45, ly, "o", ms=4.2, color=OCHRE, mec=INK, mew=0.5)
    ax.text(0.467, ly, "breadth switch", va="center", fontsize=7.5)
    ax.set_yticks([len(rows) - 1 - k for k in range(len(rows))], [labels[r["name"]] for r in rows])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0.05, 0.75), ylim=(-0.7, len(rows) + 0.75),
           xlabel=r"Value of $q$ at which narrowing turns into broadening")
    head(ax, "d", "Where the switch happens", dx=-0.0)
    place_heads(fig)
    return fig


# Figure 3: convergence --------------------------------------------------------

def fig3(rep, th, snap):
    fig = plt.figure(figsize=(17.8 * CM, 12.4 * CM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1], width_ratios=[1, 1, 0.55],
                          hspace=0.55, wspace=0.45)

    # (a) Individual trajectories from one starting crowd, first 60 rounds.
    ax = fig.add_subplot(gs[0, 0:2])
    R = 60
    for q in (0.05, 0.9, 0.5):
        P = 100 * np.array(snap["paths"][str(q)]["paths"])[: R + 1]
        t = np.arange(P.shape[0])
        for k in range(P.shape[1]):
            ax.plot(t, P[:, k], color=QCOL[q], lw=0.45, alpha=0.45)
        end = 100 * np.mean(snap["paths"][str(q)]["final"])
        ax.text(R + 2, end, f"$q={q}$", color=QCOL[q], va="center", fontsize=7.5, clip_on=False)
    ax.set(xlim=(0, R), ylim=(5, 50), xlabel="Round", ylabel="Each person's breadth (%)")
    ax.set_xticks([0, 20, 40, 60])
    head(ax, "a", "One crowd, three shared definitions")

    # (b) Mean breadth when people return towards their own view.
    ax = fig.add_subplot(gs[1, 0])
    acc = th["accounts"]["peer"]
    ret = th["peer_return_0.1"]
    p0 = 100 * acc[0]["start"]
    ax.axvline(p0, color=GREY, lw=0.6, ls=(0, (2, 2)))
    for k, (a, b) in enumerate(zip(acc, ret)):
        ea, eb = 100 * (a["start"] + a["change"]), 100 * (b["start"] + b["change"])
        col = RUST if ea > p0 else TEAL
        ax.annotate("", xy=(ea, k), xytext=(p0, k),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=col, mutation_scale=8, shrinkA=0, shrinkB=0))
        ax.plot(eb, k, "o", ms=3.6, mfc="white", mec=col, mew=0.9)
    ax.set_yticks(range(len(acc)), [f"{r['q']:g}" for r in acc])
    ax.set(xlabel="Mean category breadth (%)", ylabel="$q$", xlim=(14, 32), ylim=(-0.7, len(acc) - 0.3))
    ax.text(p0 + 0.3, len(acc) - 0.5, "start", fontsize=7.5, color=GREY)
    ax.annotate("", xy=(27.0, 1.0), xytext=(24.6, 1.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(27.4, 1.0, r"$\lambda=0.02$", va="center", fontsize=7.5)
    ax.plot(25.8, 0.1, "o", ms=3.6, mfc="white", mec=INK, mew=0.9)
    ax.text(27.4, 0.1, r"$\lambda=0.1$", va="center", fontsize=7.5)
    head(ax, "b", "Holding on to one's own view")

    # (c) Direction under three learning rules.
    ax = fig.add_subplot(gs[1, 1:3])
    bare(ax)
    rules = [("copy", "Partial copying"), ("margin", "Error-scaled"), ("perceptron", "Fixed step")]
    qcols = [0.05, 0.2, 0.5, 0.9]
    vals = {}
    for cs in rep["cases"]:
        s = json.loads(cs["key"])
        if s.get("group") == "drift" and not s["aligned"] and s["lam"] == 0.1:
            vals[(s["rule"], s["q"])] = cs["change_pp"][0]
    vmax = max(abs(v) for v in vals.values())
    for i, (rule, lab) in enumerate(rules):
        y = 2 - i
        ax.text(-0.6, y, lab, ha="right", va="center", fontsize=8)
        for j, q in enumerate(qcols):
            v = vals[(rule, q)]
            h = 0.18 + 0.34 * np.sqrt(abs(v) / vmax)
            w = h * 0.9
            sgn = 1 if v > 0 else -1
            tri = [(j - w / 2, y - sgn * h / 2), (j + w / 2, y - sgn * h / 2), (j, y + sgn * h / 2)]
            ax.add_patch(Polygon(tri, color=RUST if v > 0 else TEAL, lw=0))
            ax.text(j, y - 0.45, signed(v), ha="center", va="center", fontsize=7, color=GREY)
    for j, q in enumerate(qcols):
        ax.text(j, 2.7, f"{q:g}", ha="center", fontsize=8)
    ax.text(1.5, 3.05, "$q$", ha="center", fontsize=8.5)
    ax.text(1.5, -0.98, "change in breadth (points)", ha="center", fontsize=7.5, color=GREY)
    ax.set(xlim=(-3.3, 3.5), ylim=(-1.15, 3.3))
    head(ax, "c", "Same direction without copying")
    place_heads(fig)
    return fig


# Figure 4: predictions --------------------------------------------------------

def fig4(th):
    fig = plt.figure(figsize=(17.8 * CM, 7.2 * CM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.3)

    # (a) Prediction matrix.
    ax = fig.add_subplot(gs[0])
    bare(ax)
    acc = th["accounts"]
    rows = [("peer", "Peer exchange", "people learn from each other"),
            ("teacher", "Common teacher", "everyone learns from one fixed rule"),
            ("rangefreq", "Range-frequency", "")]
    cols = [(0.05, "included\ncases rare", "$q=0.05$"), (0.5, "balanced\n", "$q=0.5$"),
            (0.9, "included\ncases common", "$q=0.9$")]
    vmax = max(abs(r["change"]) for m, _, _ in rows for r in acc[m])
    for i, (mode, name, desc) in enumerate(rows):
        y = 2 - i
        ax.add_patch(Rectangle((-0.5, y - 0.48), 3.0, 0.96, color=PAPER if i % 2 == 0 else "white", lw=0))
        ax.text(-0.62, y, name, ha="right", va="center", fontsize=8)
        for j, (q, lab, ql) in enumerate(cols):
            r = next(r for r in acc[mode] if r["q"] == q)
            v = 100 * r["change"]
            L = 0.78 * abs(r["change"]) / vmax
            col = RUST if v > 0.3 else TEAL if v < -0.3 else GREY
            if abs(v) > 0.3:
                ax.add_patch(FancyArrow(j - 0.12, y - np.sign(v) * L / 2, 0, np.sign(v) * L, width=0.035,
                                        head_width=0.13, head_length=min(0.09, L * 0.6),
                                        length_includes_head=True, color=col, lw=0))
            else:
                ax.plot([j - 0.2, -0.04 + j], [y, y], color=GREY, lw=1.2)
            ax.text(j + 0.1, y, signed(v), ha="left", va="center", fontsize=8, color=col)
    for j, (q, lab, ql) in enumerate(cols):
        ax.text(j, 2.68, lab, ha="center", va="bottom", fontsize=8, linespacing=1.1)
        ax.text(j, 2.58, ql, ha="center", va="top", fontsize=7.5, color=GREY)
    ax.text(1.0, -0.8, "change in mean category breadth after 300 rounds (points)",
            ha="center", fontsize=7.5, color=GREY)
    ax.set(xlim=(-2.3, 2.55), ylim=(-0.92, 3.2))
    head(ax, "a", "Same cases, opposite predictions")

    # (b) Drift needs differences between people.
    ax = fig.add_subplot(gs[1])
    sp = th["spread"]
    for q in (0.05, 0.5, 0.9):
        pts = sorted((r["s_b"], 100 * r["change"]) for r in sp if r["q"] == q)
        s, m = np.array(pts).T
        ax.plot(s, m, color=QCOL[q], lw=1.3)
        ax.plot(s, m, "o", ms=3.4, color=QCOL[q], mec="white", mew=0.5)
        ax.text(s[-1] + 0.025, m[-1], f"$q={q}$", color=QCOL[q], va="center", fontsize=8)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.plot(0, 0, "o", ms=6.5, mfc="white", mec=INK, mew=0.8, zorder=5)
    ax.set(xlabel="Spread of starting cutoffs between people", ylabel="Change in breadth (points)",
           xlim=(-0.03, 0.6), ylim=(-9, 14))
    head(ax, "b", "No disagreement, no drift")
    place_heads(fig)
    return fig


# Figure 5: networks -----------------------------------------------------------

NETMAP = LinearSegmentedColormap.from_list(
    "net", ["#1F4E5F", "#3E8E8E", "#A7D0B8", "#F2E3B3", "#E9A15B", "#C4462D", "#7A1F2B"])


def fig5(th, snap):
    fig = plt.figure(figsize=(16.0 * CM, 15.0 * CM))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.22)
    cnorm = Normalize(22, 31)
    titles = {"complete": "Everyone connected", "scalefree": "A few hubs", "ring": "Ring of neighbours"}
    where = {"complete": gs[0, 0], "scalefree": gs[0, 1], "ring": gs[1, 0]}
    for j, kind in enumerate(("complete", "scalefree", "ring")):
        ax = fig.add_subplot(where[kind])
        bare(ax)
        net = snap["networks"][kind]
        f = 100 * np.array(net["final"])
        n = f.size
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(net["edges"])
        if kind == "scalefree":
            pos = nx.spring_layout(G, seed=3, k=0.22, iterations=300)
            P = np.array([pos[i] for i in range(n)])
            P = (P - P.mean(0)) / np.abs(P - P.mean(0)).max()
            deg = np.array([G.degree(i) for i in range(n)])
            sizes = 12 + 3.5 * deg
            for a, b in G.edges():
                ax.plot(*P[[a, b]].T, color="#B9B3A8", lw=0.4, zorder=1)
        else:
            th_ = 2 * np.pi * np.arange(n) / n
            P = np.c_[np.cos(th_), np.sin(th_)]
            sizes = np.full(n, 16.0)
            if kind == "complete":
                rng = np.random.default_rng(0)
                for _ in range(150):
                    a, b = rng.choice(n, 2, replace=False)
                    ax.plot(*P[[a, b]].T, color="#B9B3A8", lw=0.25, alpha=0.5, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], s=sizes, c=f, cmap=NETMAP, norm=cnorm, lw=0.35,
                   edgecolors=INK, zorder=2)
        ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal")
        head(ax, "abc"[j], titles[kind])
    cax = fig.add_axes([0.13, 0.035, 0.3, 0.012])
    sm = plt.cm.ScalarMappable(cmap=NETMAP, norm=cnorm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(size=0, labelsize=7, pad=2)
    cb.set_label("Each person's breadth (%)", fontsize=7.5, labelpad=3)

    # (d) Fixed narrow views at hubs or at random.
    ax = fig.add_subplot(gs[1, 1])
    d = th["fixed"]
    f = 100 * np.array(d["f"])
    ax.axhline(d["none"][0], color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(26.5, d["none"][0] + 0.25, "none fixed", ha="right", va="bottom", fontsize=7, color=GREY)
    for pl, col, lab in (("random", GREY, "at random"), ("hubs", TEAL, "at hubs")):
        v = np.array(d[pl])
        ax.fill_between(f, v[:, 1], v[:, 2], color=col, alpha=0.18, lw=0)
        ax.plot(f, v[:, 0], color=col, lw=1.4)
        ax.plot(f, v[:, 0], "o", ms=3.4, color=col, mec="white", mew=0.5)
        ax.text(20.8, v[-1, 0], lab, va="center", fontsize=8, color=col)
    ax.set(xlabel="People with a fixed narrow view (%)", ylabel="Mean breadth of others (%)",
           xlim=(0, 27))
    ax.set_xticks([1, 5, 10, 20])
    head(ax, "d", "Where fixed views sit")
    place_heads(fig)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = load("repeated_sensitivity.json")
    th, snap, chk = load("theory_sims.json"), load("theory_snapshots.json"), load("theory_checks.json")
    figs = (("fig1", fig1()), ("fig2", fig2(th, chk)), ("fig3", fig3(rep, th, snap)),
            ("fig4", fig4(th)), ("fig5", fig5(th, snap)))
    for name, fig in figs:
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("Saved", OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
