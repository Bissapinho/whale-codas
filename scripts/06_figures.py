"""Step 6. Every figure of the report, drawn from results/ and the data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from codas.data import ROOT, expert_labels, five_click, load, represent
from codas.models import fit_gmm, hdbscan_labels, one_percent

RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GREY, GRID = "#191919", "#666666", "#b8b8b8", "#e6e6e6"
COLOR = {"BIC": BLUE, "HDBSCAN 1%": ORANGE, "ICL": AQUA}
NAME = {"BIC": "GMM, BIC", "HDBSCAN 1%": "HDBSCAN", "ICL": "GMM, ICL"}
MARK = {"BIC": "o", "HDBSCAN 1%": "s", "ICL": "^"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)


def tag(ax, x, y, text, **kw):
    ax.annotate(text, (x, y), ha="center", va="center", fontsize=7.5, color=INK, weight="bold",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8}, **kw)


def fig_map():
    """Same codas, three answers."""
    five = five_click(load())
    x, expert = represent(five, "log"), expert_labels(five)
    methods = pd.read_csv(RES / "01_methods.csv")
    k = int(methods.query("rep == 'log' and method == 'GMM, BIC'")["k"].iloc[0])
    curve = pd.read_csv(RES / "01_gmm_curve.csv").query("rep == 'log' and subset == 'all' and k == @k")
    gmm = fit_gmm(x, k, 40, int(curve["seed"].iloc[0]))
    lab = hdbscan_labels(x, one_percent(len(x)))
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    pc = x @ vt[:2].T
    names = sorted(set(expert) - {"NOISE"})
    n_h = len(set(lab) - {-1})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), sharex=True, sharey=True, layout="constrained")
    for ax in axes:
        ax.grid(False)
        ax.set_xlabel("Component 1")
    axes[0].set_ylabel("Component 2")
    for ax, noise in ((axes[0], expert == "NOISE"), (axes[1], lab == -1)):
        ax.scatter(*pc[~noise].T, s=2, c=BLUE, alpha=0.25, lw=0, rasterized=True)
        ax.scatter(*pc[noise].T, s=5, c=ORANGE, marker="x", lw=0.6, alpha=0.8, rasterized=True)
    axes[0].set_title(f"Published labels: {len(names)} types")
    for t in names:
        tag(axes[0], *np.median(pc[expert == t], axis=0), t)
    axes[1].set_title(f"HDBSCAN: {n_h} groups")
    for i in range(n_h):
        tag(axes[1], *np.median(pc[lab == i], axis=0), str(i + 1))
    axes[2].set_title(f"GMM with BIC: {k} components")
    axes[2].scatter(*pc.T, s=2, c=GREY, alpha=0.3, lw=0, rasterized=True)
    for m, c in zip(gmm.means_, gmm.covariances_):
        c2 = vt[:2] @ c @ vt[:2].T
        val, vec = np.linalg.eigh(c2)
        angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        axes[2].add_patch(Ellipse(vt[:2] @ m, *(4 * np.sqrt(val[::-1])), angle=angle, fill=False,
                                  ec=BLUE, lw=1.1))
    pad = 0.4
    axes[0].set_xlim(np.percentile(pc[:, 0], 0.05) - pad, np.percentile(pc[:, 0], 99.95) + pad)
    axes[0].set_ylim(np.percentile(pc[:, 1], 0.05) - pad, np.percentile(pc[:, 1], 99.95) + pad)
    save(fig, "fig1_map")


def fig_selection():
    g = pd.read_csv(RES / "01_gmm_curve.csv").query("rep == 'log' and subset == 'all'").set_index("k")
    cv = pd.read_csv(RES / "01_heldout.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.4), layout="constrained")
    for crit, shift, side in (("bic", (0, -13), "center"), ("icl", (7, -7), "left")):
        c = COLOR[crit.upper()]
        a.plot(g.index, g[crit] / 1000, color=c)
        best = g[crit].idxmin()
        a.plot(best, g[crit].min() / 1000, MARK[crit.upper()], color=c, ms=7, mec="white")
        a.annotate(f"{crit.upper()}: K = {best}", (best, g[crit].min() / 1000), shift,
                   textcoords="offset points", ha=side, color=INK, fontsize=8)
    a.set(xlim=(3, 25.5), ylim=(2.2, 12), xlabel="Number of components K",
          ylabel="Criterion (thousands)", title="A. Criteria: lower is better")
    for split, c, name in (("row", ORANGE, "random codas held out"), ("day", BLUE, "whole days held out")):
        t = cv[cv["split"] == split].pivot(index="k", columns="repeat", values="ll_per_coda")
        b.plot(t.index, t, color=c, lw=0.6, alpha=0.45)
        b.plot(t.index, t.mean(axis=1), color=c, lw=2)
        b.annotate(name, (25, t.mean(axis=1).iloc[-1]), (0, 9 if split == "row" else -24),
                   textcoords="offset points", ha="right", fontsize=8, color=INK)
    b.set(xlim=(3, 25.5), ylim=(-1.1, 0), xlabel="Number of components K",
          ylabel="Log-likelihood per coda", title="B. Prediction of unseen codas: higher is better")
    save(fig, "fig2_selection")


def k_lines(ax, t, x):
    for i, m in enumerate(COLOR):
        g = t[t["method"] == m].groupby(x)["k"]
        q = g.quantile([0.1, 0.5, 0.9]).unstack()
        pos = q.index * (1 + 0.05 * (i - 1))
        ax.errorbar(pos, q[0.5], yerr=[q[0.5] - q[0.1], q[0.9] - q[0.5]], color=COLOR[m],
                    marker=MARK[m], ms=5, mec="white", mew=0.6, elinewidth=1, label=NAME[m])
    ax.set_xscale("log")
    ax.minorticks_off()


def fig_simulation():
    s = pd.read_csv(RES / "02_simulation.csv").query("not balanced")
    r = pd.read_csv(RES / "03_stability.csv").query("test == 'size'")
    r = r.assign(level=r["level"].astype(int))
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 2.35), sharey=True, layout="constrained")
    titles = {"gaussian": "Gaussian", "flat": "Flat", "skewed": "Skewed", "heavy": "Heavy tails"}
    for ax, (shape, title) in zip(axes, titles.items()):
        ax.axhline(5, color=INK, lw=1, ls=(0, (4, 3)))
        k_lines(ax, s[s["shape"] == shape], "n")
        ax.set_title(title)
        ax.set_xticks([300, 1000, 3000, 6000], ["300", "1k", "3k", "6k"])
    axes[0].annotate("truth: 5", (6500, 5), (0, 8), textcoords="offset points", ha="right", fontsize=7.5)
    k_lines(axes[4], r, "level")
    axes[4].set_title("Real codas")
    axes[4].set_xticks([300, 1000, 4000], ["300", "1k", "4k"])
    axes[4].set_facecolor("#f6f6f6")
    axes[0].set_ylabel("Number of groups found")
    axes[0].set_ylim(0)
    fig.supxlabel("Number of codas n", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3)
    save(fig, "fig3_simulation")


def fig_settings():
    """The count against the setting, for HDBSCAN and for the published tempos."""
    o = pd.read_csv(RES / "04_hdbscan.csv")
    t = pd.read_csv(RES / "05_tempo.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.4), layout="constrained")
    for rep, c, mk, name in (("log", BLUE, "o", "log intervals"), ("raw", ORANGE, "s", "raw intervals"),
                             ("norm", AQUA, "^", "rhythm only")):
        d = o[o["rep"] == rep]
        # Log and raw give the same count almost everywhere: dashes keep both visible.
        a.plot(d["min_cluster_size"], d["k"], color=c, marker=mk, ms=4 if rep == "raw" else 6,
               ls="--" if rep == "raw" else "-", mec="white", mew=0.5, label=name)
    a.set_xscale("log")
    a.set_xticks([10, 25, 50, 100, 200, 400], ["10", "25", "50", "100", "200", "400"])
    a.minorticks_off()
    a.set(xlabel="Smallest group allowed (codas)", ylabel="Number of groups",
          title="A. Five-click codas (HDBSCAN)")
    a.set_ylim(0)
    a.legend(loc="best")
    line = t[t["test"] == "all"]
    q = t[t["test"] == "bootstrap days"].groupby("width")["k"].quantile([0.1, 0.9]).unstack()
    b.fill_between(q.index, q[0.1], q[0.9], color=BLUE, alpha=0.18, lw=0)
    b.plot(line["width"], line["k"], color=BLUE)
    b.axvline(0.035, color=INK, lw=1, ls=(0, (4, 3)))
    b.annotate("used by Sharma et al.: 5 tempos", (0.035, 15), (4, 0), textcoords="offset points", fontsize=7.5)
    b.set(xlabel="Kernel bandwidth (s)", ylabel="Number of tempos", ylim=(0, 19),
          title="B. Tempos (modes of the duration density)")
    save(fig, "fig4_settings")


if __name__ == "__main__":
    fig_map()
    fig_selection()
    fig_settings()
    if (RES / "02_simulation.csv").exists() and (RES / "03_stability.csv").exists():
        fig_simulation()
