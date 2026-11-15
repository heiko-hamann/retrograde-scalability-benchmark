"""
fig_wins_by_family.py — Figure for §2.2 (R1): no candidate function dominates.

  (a) How often each FAMILY is the AICc winner over the v2 corpus, ordered by
      wins.  Each bar is split by how contested the win was: the solid part
      counts datasets where the winner stood alone in its competitive set
      (no other family within DeltaAICc < 2), the hatched part the datasets
      where it did not.  Bars are coloured by the realised large-N class of
      the winning fit, the same palette Fig. 3 uses.

  (b) The competitive set itself: how many families sit within DeltaAICc < 2
      of the winner, and within < 4.  Selection is decisive on about half the
      corpus and ambiguous on the rest, which is the second half of R1 and is
      otherwise only a sentence.

Every number is read from results/analysis/aicc_winners_v2.csv (written by
corpus_v2.py) and results/analysis/fit_classes.csv (written by asymptotics.py);
nothing is refitted here.

Run with:  python3.11 paper/fig_wins_by_family.py   (from the repo root)
Output:    paper/figures/fig_wins_by_family.pdf (+ .png preview)
"""

from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import figstyle                                                    # noqa: E402
from asymptotics import CLASS_NAMES, REALISED_CLASS_NAMES          # noqa: E402
from functions import N_FAMILIES                                   # noqa: E402

figstyle.apply()

FIGDIR = os.path.join(HERE, "figures")
ANALYSIS = os.path.join(ROOT, "results", "analysis")
DELTA_HI = 4          # the second competitive-set threshold


def load():
    w = pd.read_csv(os.path.join(ANALYSIS, "aicc_winners_v2.csv"))
    fc = pd.read_csv(os.path.join(ANALYSIS, "fit_classes.csv"))
    w = w.merge(fc[["dataset_id", "func_name", "realised"]],
                left_on=["v1_id", "best_aicc_func"],
                right_on=["dataset_id", "func_name"], how="left")
    w["alone"] = w.n_competitive == 1
    return w


def class_color(cls):
    """Realised classes carry suffixes (F+, F-, P, X); hue follows the letter."""
    return figstyle.CLASS_HUE.get(str(cls)[0], figstyle.SINGLES_GRAY)


def panel_wins(ax, w):
    g = (w.groupby("family")
          .agg(wins=("family", "size"), alone=("alone", "sum"),
               cls=("realised", lambda s: sorted(set(s.dropna()))))
          .sort_values(["wins", "alone"], ascending=True))
    y = np.arange(len(g))

    for i, (fam, row) in enumerate(g.iterrows()):
        col = class_color(row.cls[0]) if row.cls else figstyle.SINGLES_GRAY
        ax.barh(i, row.alone, height=0.68, color=col, edgecolor=col,
                linewidth=0.6, zorder=3)
        ax.barh(i, row.wins - row.alone, height=0.68, left=row.alone,
                facecolor=figstyle.lighten(col, 0.72), edgecolor=col,
                linewidth=0.6, hatch="////", zorder=3)
        ax.text(row.wins + 0.13, i, "/".join(row.cls), va="center",
                ha="left", fontsize=5.2, color=col)

    ax.set_yticks(y)
    ax.set_yticklabels([figstyle.display_name(f) for f in g.index], fontsize=6)
    ax.set_xlabel("datasets won (AICc)", labelpad=2)
    ax.set_xlim(0, g.wins.max() + 1.5)
    ax.set_xticks(range(0, int(g.wins.max()) + 1))
    ax.set_ylim(-0.7, len(g) - 0.3)

    n_win, n_ds = len(g), len(w)
    ax.set_title(f"(a) Wins by family: {n_win} of the {N_FAMILIES} candidates "
                 f"win at least one of the {n_ds} curves",
                 fontsize=6.8, loc="left")

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor="#8c8c8c", edgecolor="#8c8c8c",
                      linewidth=0.6),
        plt.Rectangle((0, 0), 1, 1, facecolor=figstyle.lighten("#8c8c8c", 0.72),
                      edgecolor="#8c8c8c", linewidth=0.6, hatch="////"),
    ]
    ax.legend(handles, ["winner stands alone", "another family within "
                        r"$\Delta$AICc $<$ 2"],
              fontsize=5.2, loc="lower right", framealpha=0.95, borderpad=0.35,
              handlelength=1.4, handletextpad=0.5, labelspacing=0.3)
    ax.grid(axis="x", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    return g


def panel_sets(ax, w):
    """How many OTHER families fit as well as the winner.

    The archive stores the competitive SET size (the winner included), so 1
    means "nobody else".  Plotting set size minus one removes that off-by-one:
    0 is a unique winner, 3 means three other families are within the
    threshold and the criterion cannot choose between the four.
    """
    hi = f"n_competitive{DELTA_HI}"
    lo_rivals = (w.n_competitive - 1).astype(int)
    hi_rivals = (w[hi] - 1).astype(int)
    ks = np.arange(0, int(max(lo_rivals.max(), hi_rivals.max())) + 1)
    lo_counts = [int((lo_rivals == k).sum()) for k in ks]
    hi_counts = [int((hi_rivals == k).sum()) for k in ks]

    width = 0.38
    ax.bar(ks - width / 2, lo_counts, width,
           label=rf"within $\Delta$AICc $<$ 2  ({lo_counts[0]} unique)",
           color=figstyle.CLASS_HUE["D"],
           edgecolor=figstyle.CLASS_HUE["D"], linewidth=0.6, zorder=3)
    ax.bar(ks + width / 2, hi_counts, width,
           label=rf"within $\Delta$AICc $<$ {DELTA_HI}  ({hi_counts[0]} unique)",
           color=figstyle.lighten(figstyle.CLASS_HUE["D"], 0.62),
           edgecolor=figstyle.CLASS_HUE["D"], linewidth=0.6, zorder=3)
    for k, a, b in zip(ks, lo_counts, hi_counts):
        for pos, v in ((k - width / 2, a), (k + width / 2, b)):
            if v:
                ax.text(pos, v + 0.4, str(v), ha="center", fontsize=5.2,
                        color=figstyle.CLASS_HUE["D"])

    ax.set_xticks(ks)
    # spell the axis out: a bare 0..5 was read as a set size, which is the
    # opposite of what it counts
    ax.set_xticklabels(["0\nwinner\nunique"] + [str(k) for k in ks[1:]],
                       fontsize=5.6, linespacing=1.15)
    ax.set_xlabel("other families AICc cannot distinguish\nfrom the winner",
                  labelpad=2, fontsize=6)
    ax.set_ylabel(f"data sets (of {len(w)})", labelpad=2)
    ax.set_ylim(0, max(lo_counts + hi_counts) + 4)
    ax.set_xlim(-0.65, ks[-1] + 0.65)
    ax.set_title("(b) How many families the criterion\ncannot separate from "
                 "the winner", fontsize=6.8, loc="left")
    # points at the 0 bar from the empty right-hand side, clear of the legend
    ax.legend(fontsize=5.2, loc="upper right", framealpha=0.95,
              borderpad=0.35, handlelength=1.2, handletextpad=0.5,
              labelspacing=0.3)
    ax.grid(axis="y", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def main():
    w = load()
    fig = plt.figure(figsize=(7.2, 3.5))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.95, 1],
                           wspace=0.22)
    g = panel_wins(fig.add_subplot(gs[0, 0]), w)
    panel_sets(fig.add_subplot(gs[0, 1]), w)

    seen = sorted({c for cs in g.cls for c in cs})
    items = [f"{c} = {REALISED_CLASS_NAMES.get(c, CLASS_NAMES.get(c[0], c))}"
             for c in seen]
    half = (len(items) + 1) // 2
    fig.text(0.008, 0.052, "realised large-$N$ class of the winning fit "
             "(colour):   " + "   ".join(items[:half]),
             fontsize=5.0, color="#666666", va="bottom")
    fig.text(0.008, 0.014, " " * 46 + "   ".join(items[half:]),
             fontsize=5.0, color="#666666", va="bottom")

    fig.subplots_adjust(left=0.155, right=0.988, bottom=0.215, top=0.915)

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "fig_wins_by_family.pdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(out)
        fig.savefig(out.replace(".pdf", ".png"), dpi=250)
    plt.close(fig)
    print("Wrote", out)
    print(g[["wins", "alone"]].sort_values("wins", ascending=False).to_string())


if __name__ == "__main__":
    main()
