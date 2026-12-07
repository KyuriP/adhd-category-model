"""Draw the four main figures of the theory paper from saved results.

Reads results/drift.json, results/repeated_sensitivity.json,
results/theory_sims.json, results/theory_snapshots.json and
results/theory_checks.json.
Writes figures/theory/fig1.pdf to fig4.pdf, with PNG copies.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrow, Rectangle, Polygon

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
GREY = "#A9A397"
QCOL = {0.05: TEAL, 0.5: OCHRE, 0.9: RUST}
BREADTH = LinearSegmentedColormap.from_list("breadth", [TEAL, "#9DB7B5", "#EDE5D3", "#D9A27E", RUST])

plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 7, "font.weight": "normal",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.labelweight": "normal",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RES / name).read_text())


HEADS = []


def head(ax, letter, title, x=0.0, y=None):
    """Queue a panel heading. place_heads puts all headings of a figure in one row."""
    HEADS.append((ax, letter, title, x))


def place_heads(fig, y=0.985):
    fig.canvas.draw()
    for ax, letter, title, dx in HEADS:
        x0 = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x0
        fig.text(x0 + dx, y, letter, fontsize=8.5, fontweight="semibold", va="top")
        fig.text(x0 + dx + 0.016, y, title, fontsize=7.5, fontweight="medium", va="top")
    HEADS.clear()


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# Figure 1 ------------------------------------------------------------------

def fig1(drift):
    fig = plt.figure(figsize=(17.8 * CM, 5.5 * CM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.35, 1.15], wspace=0.32)

    # (a) The case space and two parallel boundaries.
    ax = fig.add_subplot(gs[0])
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
        ax.plot(g, bb * np.sqrt(2) - g, color=INK, lw=0.9, ls=ls)
    ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal")
    ax.annotate("", xy=(3.1, -3.15), xytext=(-3.1, -3.15),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=6))
    ax.annotate("", xy=(-3.15, 3.1), xytext=(-3.15, -3.1),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=GREY, mutation_scale=6))
    ax.text(0, -3.55, "feature 1", ha="center", va="top", color=GREY)
    ax.text(-3.55, 0, "feature 2", ha="right", va="center", rotation=90, color=GREY)
    ax.text(2.1, 2.55, "both\ninclude", ha="center", fontsize=6.5, fontweight="medium", color=INK)
    ax.annotate("only A includes", xy=(0.95, -0.15), xytext=(1.1, -2.1), fontsize=6.5, fontweight="medium",
                color=RUST, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=RUST))
    ax.text(-0.58, 2.55, "A", fontsize=7.5, fontweight="semibold")
    ax.text(0.05, 2.55, "B", fontsize=7.5, fontweight="semibold")
    head(ax, "a", "Two definitions of the same cases", y=1.02)

    # (b) Waffle grids for the 100-case example.
    ax = fig.add_subplot(gs[1])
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
                col = "#D5D9D6" if in_pool else "#F1F1EE"
            ax.add_patch(Rectangle((x0 + c, 9 - r), 0.86, 0.86, color=col, lw=0))
        ax.text(x0 + 4.9, 10.5, title, ha="center", va="bottom", fontsize=6.5, linespacing=1.15)
        ax.text(x0 + 4.9, -0.7, note, ha="center", va="top", fontsize=7.5, fontweight="semibold",
                color=RUST if "broadens" in note else TEAL)
        ax.text(x0 + 4.9, -2.25, sub, ha="center", va="top", fontsize=6, color=GREY)
    grid(0, set(range(0, 20)), "A shows one of the\n20 cases A includes", "B broadens", "1 in 2 is disputed")
    grid(13, set(range(10, 100)), "B shows one of the\n90 cases B excludes", "A narrows", "1 in 9 is disputed")
    ax.set(xlim=(-0.5, 23.5), ylim=(-3.4, 12.6), aspect="equal")
    head(ax, "b", "Which cases reveal disagreement", y=1.02)

    # (c) Flow of breadth across starting breadth and q.
    ax = fig.add_subplot(gs[2])
    gr = drift["grid"]
    pis, qs = np.array(gr["pi"]), np.array(gr["q"])
    z = np.array(gr["dprev"])                  # rows q, columns starting breadth, in points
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
    ax.text(0.2, 0.86, "broadens", color=RUST, fontsize=7, fontweight="medium", ha="center")
    ax.text(0.8, 0.12, "narrows", color=TEAL, fontsize=7, fontweight="medium", ha="center")
    ax.text(0.97, 0.9, "q = π", rotation=45, fontsize=6.5, ha="right", color=INK)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
           xlabel="Starting category breadth, π", ylabel="Chance of an included case, q")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    head(ax, "c", "Breadth flows towards q", y=1.02)
    place_heads(fig, 1.0)
    return fig


# Figure 2 ------------------------------------------------------------------

def fig2(drift, rep, th, snap):
    fig = plt.figure(figsize=(17.8 * CM, 6.6 * CM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 1.05], wspace=0.6)

    # (a) Individual trajectories from one starting crowd.
    ax = fig.add_subplot(gs[0])
    T = len(snap["paths"]["0.5"]["paths"])
    t = np.arange(T)
    for q in (0.05, 0.9, 0.5):
        P = 100 * np.array(snap["paths"][str(q)]["paths"])
        for k in range(P.shape[1]):
            ax.plot(t + 1, P[:, k], color=QCOL[q], lw=0.35, alpha=0.45)
        end = 100 * np.mean(snap["paths"][str(q)]["final"])
        ax.text(T * 1.12, end + 0.9, f"q = {q}", color=QCOL[q], va="center", fontsize=7, fontweight="medium",
                clip_on=False)
        ax.text(T * 1.12, end - 1.3, f"{end:.0f}% of cases", color=QCOL[q], va="center", fontsize=6, clip_on=False)
    start = 100 * np.array(snap["paths"]["0.5"]["start"])
    ax.scatter(np.full(start.size, 0.8), start, s=2, color=INK, lw=0, alpha=0.5)
    ax.set_xscale("log")
    ax.set(xlim=(0.7, T * 1.0), ylim=(5, 55), xlabel="Round (log scale)",
           ylabel="Each person's category breadth (%)")
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.spines["bottom"].set_bounds(1, T)
    c = th["convergence"]["complete|0.5"]
    ax.text(1.05, 52, f"200 people with different starting rules\n"
                      f"disagreement between pairs {100 * c['dis_random'][0]:.0f}% at the start,\n"
                      f"{100 * c['dis_random'][-1]:.2g}% after 400 rounds (q = 0.5)", fontsize=6, color=GREY, va="top")
    head(ax, "a", "One crowd, three shared definitions", y=1.03)

    # (b) Start and end breadth when people return towards their own view.
    ax = fig.add_subplot(gs[1])
    eq = drift["equil"]
    p0 = 100 * eq["prior"]
    ax.axvline(p0, color=GREY, lw=0.6, ls=(0, (2, 2)))
    for k, q in enumerate(eq["q"]):
        a = 100 * eq["0.02"][k]
        b = 100 * eq["0.1"][k]
        col = RUST if a > p0 else TEAL
        ax.annotate("", xy=(a, k), xytext=(p0, k),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color=col, mutation_scale=7, shrinkA=0, shrinkB=0))
        ax.plot(b, k, "o", ms=3.2, mfc="white", mec=col, mew=0.8)
    ax.set_yticks(range(len(eq["q"])), [f"{q:g}" for q in eq["q"]])
    ax.set(xlabel="Mean category breadth (%)", ylabel="q", xlim=(15, 31),
           ylim=(-0.7, len(eq["q"]) - 0.3))
    ax.text(p0 + 0.3, len(eq["q"]) - 0.45, "start", fontsize=6, color=GREY)
    ax.annotate("", xy=(26.6, 0.55), xytext=(24.6, 0.55),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(26.9, 0.55, "small return, \u03bb = 0.02", va="center", fontsize=6)
    ax.plot(25.6, -0.05, "o", ms=3.2, mfc="white", mec=INK, mew=0.8)
    ax.text(26.9, -0.05, "larger return, \u03bb = 0.1", va="center", fontsize=6)
    head(ax, "b", "Holding on to one's own view", y=1.03)

    # (c) Direction under three learning rules.
    ax = fig.add_subplot(gs[2])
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
        ax.text(-0.6, y, lab, ha="right", va="center", fontsize=6.5)
        for j, q in enumerate(qcols):
            v = vals[(rule, q)]
            h = 0.18 + 0.32 * np.sqrt(abs(v) / vmax)
            w = h * 0.9
            sgn = 1 if v > 0 else -1
            tri = [(j - w / 2, y - sgn * h / 2), (j + w / 2, y - sgn * h / 2), (j, y + sgn * h / 2)]
            ax.add_patch(Polygon(tri, color=RUST if v > 0 else TEAL, lw=0))
            ax.text(j, y - 0.44, f"{v:+.1f}", ha="center", va="center", fontsize=5.5, color=GREY)
    for j, q in enumerate(qcols):
        ax.text(j, 2.75, f"{q:g}", ha="center", fontsize=6.5)
    ax.text(1.5, 3.1, "q", ha="center", fontsize=6.5, style="italic")
    ax.text(1.5, -0.95, "change in breadth (points)", ha="center", fontsize=6, color=GREY)
    ax.set(xlim=(-3.4, 3.6), ylim=(-1.1, 3.3))
    head(ax, "c", "Same direction without copying", x=0.02, y=1.03)
    place_heads(fig, 1.0)
    return fig


# Figure 3 ------------------------------------------------------------------

def fig3(th, chk):
    fig = plt.figure(figsize=(17.8 * CM, 6.4 * CM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.3)

    # (a) Prediction matrix.
    ax = fig.add_subplot(gs[0])
    bare(ax)
    acc = dict(th["accounts"])
    acc["rangefreq"] = chk["rangefreq"]
    rows = [("peer", "Peer exchange", "people learn from each other"),
            ("teacher", "Common teacher", "everyone learns from one fixed rule"),
            ("rangefreq", "Range-frequency judgement", "cases judged against recent cases")]
    cols = [(0.05, "included\ncases rare", "q = 0.05"), (0.5, "balanced\n", "q = 0.5"),
            (0.9, "included\ncases common", "q = 0.9")]
    vmax = max(abs(r["change"]) for m, _, _ in rows for r in acc[m])
    for i, (mode, name, desc) in enumerate(rows):
        y = 2 - i
        ax.add_patch(Rectangle((-0.5, y - 0.48), 3.0, 0.96, color=PAPER if i % 2 == 0 else "white", lw=0))
        ax.text(-0.62, y + 0.1, name, ha="right", va="center", fontsize=7, fontweight="medium")
        ax.text(-0.62, y - 0.17, desc, ha="right", va="center", fontsize=5.8, color=GREY)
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
            ax.text(j + 0.1, y, f"{v:+.1f}", ha="left", va="center", fontsize=6.5, color=col)
    for j, (q, lab, ql) in enumerate(cols):
        ax.text(j, 2.66, lab, ha="center", va="bottom", fontsize=6.5, fontweight="medium", linespacing=1.1)
        ax.text(j, 2.56, ql, ha="center", va="top", fontsize=6, color=GREY)
    ax.text(1.0, -0.78, "change in mean category breadth after 300 rounds (points)",
            ha="center", fontsize=6, color=GREY)
    ax.set(xlim=(-2.4, 2.55), ylim=(-0.9, 3.15))
    head(ax, "a", "Same cases, opposite predictions", x=0.0, y=1.0)

    # (b) Drift needs differences between people.
    ax = fig.add_subplot(gs[1])
    sp = th["spread"]
    for q in (0.05, 0.5, 0.9):
        pts = sorted((r["s_b"], 100 * r["change"]) for r in sp if r["q"] == q)
        s, m = np.array(pts).T
        ax.plot(s, m, color=QCOL[q], lw=1.2)
        ax.plot(s, m, "o", ms=3, color=QCOL[q], mec="white", mew=0.5)
        ax.text(s[-1] + 0.025, m[-1], f"q = {q}", color=QCOL[q], va="center", fontsize=6.5, fontweight="medium")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.plot(0, 0, "o", ms=6, mfc="white", mec=INK, mew=0.8, zorder=5)
    ax.annotate("everyone starts\nwith the same cutoff", xy=(0.005, 0.4), xytext=(0.05, 7),
                fontsize=6, color=GREY, arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY))
    ax.set(xlabel="Spread of starting cutoffs between people", ylabel="Change in breadth (points)",
           xlim=(-0.03, 0.6), ylim=(-9, 14))
    head(ax, "b", "No disagreement, no drift", y=1.0)
    place_heads(fig, 1.0)
    return fig


# Figure 4 ------------------------------------------------------------------

def fig4(drift, th, snap):
    fig = plt.figure(figsize=(17.8 * CM, 6.2 * CM))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.07], width_ratios=[1, 1, 1, 1.25], wspace=0.38, hspace=0.25)
    norm = Normalize(21, 31)
    conv = th["convergence"]
    titles = {"complete": "Everyone connected", "scalefree": "A few hubs", "ring": "Ring of neighbours"}
    for j, kind in enumerate(("complete", "scalefree", "ring")):
        ax = fig.add_subplot(gs[0, j])
        bare(ax)
        net = snap["networks"][kind]
        f = 100 * np.array(net["final"])
        N = f.size
        G = nx.Graph()
        G.add_nodes_from(range(N))
        G.add_edges_from(net["edges"])
        if kind == "scalefree":
            pos = nx.kamada_kawai_layout(G)
            P = np.array([pos[i] for i in range(N)])
            P = (P - P.mean(0)) / np.abs(P - P.mean(0)).max()
            sizes = 2 + 1.2 * np.array([G.degree(i) for i in range(N)])
            for a, b in G.edges():
                ax.plot(*P[[a, b]].T, color=GREY, lw=0.25, alpha=0.6, zorder=1)
        else:
            th_ = 2 * np.pi * np.arange(N) / N
            P = np.c_[np.cos(th_), np.sin(th_)]
            sizes = np.full(N, 7.0)
            if kind == "ring":
                for a, b in G.edges():
                    ax.plot(*P[[a, b]].T, color=GREY, lw=0.3, zorder=1)
            else:
                rng = np.random.default_rng(0)
                for _ in range(220):
                    a, b = rng.choice(N, 2, replace=False)
                    ax.plot(*P[[a, b]].T, color=GREY, lw=0.15, alpha=0.35, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], s=sizes, c=f, cmap=BREADTH, norm=norm, lw=0.2, edgecolors="white", zorder=2)
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.25, 1.2), aspect="equal")
        cv = conv[f"{kind}|0.5"]
        pct = lambda v: f"{100 * v:.2f}%" if v < 0.01 else f"{100 * v:.1f}%"
        ax.text(0, -1.42, f"random pairs disagree {pct(cv['dis_random'][-1])}", ha="center", fontsize=6)
        ax.text(0, -1.62, f"neighbours {pct(cv['dis_local'][-1])}", ha="center", fontsize=6, color=GREY)
        head(ax, "abc"[j], titles[kind], x=0.02, y=1.0)
    cax = fig.add_subplot(gs[1, 0:3])
    sm = plt.cm.ScalarMappable(cmap=BREADTH, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(size=0, labelsize=6, pad=1.5)
    cb.set_label("Each person's category breadth after 400 rounds with q = 0.5 (%)", fontsize=6.2, labelpad=2)

    # (d) Fixed narrow views at hubs or at random.
    ax = fig.add_subplot(gs[0, 3])
    d = drift["dose"]
    f = 100 * np.array(d["f"])
    h, r = 100 * np.array(d["hubs"]), 100 * np.array(d["random"])
    ax.axhline(100 * d["none"], color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(26.5, 100 * d["none"] - 0.55, "no fixed views", ha="right", fontsize=6, color=GREY)
    ax.plot(f, r, color=GREY, lw=1.2)
    ax.plot(f, r, "o", ms=3, color=GREY, mec="white", mew=0.5)
    ax.plot(f, h, color=TEAL, lw=1.4)
    ax.plot(f, h, "o", ms=3, color=TEAL, mec="white", mew=0.5)
    ax.text(20.5, r[-1], "at random", va="center", fontsize=6.5, color=GREY)
    ax.text(20.5, h[-1], "at hubs", va="center", fontsize=6.5, color=TEAL, fontweight="medium")
    ax.annotate("", xy=(10, r[3]), xytext=(2, h[1]),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, mutation_scale=5,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(15.5, 16.9, "2% at hubs does more\nthan 10% at random", fontsize=5.8, ha="center")
    ax.set(xlabel="People who keep a narrow view (%)", ylabel="Mean breadth of others (%)",
           xlim=(0, 27), ylim=(12.5, 23.2))
    ax.set_xticks([1, 5, 10, 20])
    head(ax, "d", "Where fixed views sit", x=0.05, y=1.0)
    place_heads(fig, 1.0)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    drift, rep = load("drift.json"), load("repeated_sensitivity.json")
    th, snap = load("theory_sims.json"), load("theory_snapshots.json")
    chk = load("theory_checks.json")
    figs = (("fig1", fig1(drift)), ("fig2", fig2(drift, rep, th, snap)),
            ("fig3", fig3(th, chk)), ("fig4", fig4(drift, th, snap)))
    for name, fig in figs:
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("Saved", OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
