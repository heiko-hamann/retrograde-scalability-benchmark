"""
fig_window_ladder.py — the window figure: four corpus curves, three windows
each, and the corpus-wide summary (8 Sep 2026).

Replaces the "who chose the window" trio (old Figs 4 and 5).

  Rows (a)-(d)   Four datasets, each seen through three training windows
      (window_ladder.window_cuts):
        column 1  before      the last training point lies below the optimum
        column 2  just_past   the optimum plus the first 15% of the decline
        column 3  well_past   the optimum plus 50% of the decline
      Each panel draws the in-window AICc winner extrapolated over the full
      measured range, the operating point that fit recommends, and the one the
      data show.  The four curves are chosen to span the outcomes: three ways
      of getting the decision wrong from a pre-peak window, and one dataset
      where the pre-peak window already gets it right.

  (d) (e)  The same three windows on the corpus curves that support ALL
      THREE (window_ladder.paired_summary), ONE window of each type per
      dataset (not the nested truncations of the f-ladder): the regret
      distribution, and how often the fit recommends a scale beyond
      everything measured.  The illustrated datasets are ringed in (d).
      Grey diamonds in (d): the regret of stopping at the best observed size
      in the same window (window_ladder.observed_best, the observed_best
      baseline of analysis_regret; author decision Q-A9, 8 Nov 2026).  The
      before window ends at the last point below the optimum, so on a
      regular grid that point is one step from the optimum.
      Circles in (d) are filled when the fit is still rising at the last
      point of the full curve (status censored_high) and open when it peaks
      within it (author decision Q-S4-1, 8 Nov 2026); rows a-c are the
      larger, orange-ringed circles.  The score is the full-curve score; its
      sensitivity to a cap on the recommendation is in
      results/analysis/window_cap_sensitivity.csv
      (analysis_window_robustness.py, section f).

Windows, fitting and scoring live in window_ladder.py and are shared with
plot_window_ladder_per_dataset.py, so this figure and the per-dataset browse
sheets cannot disagree.

Run with:  python3.11 plot_window_ladder_per_dataset.py   (writes the summary)
           python3.11 paper/fig_window_ladder.py
Output:    paper/figures/fig_window_ladder.pdf (+ .png preview)
           results/analysis/window_ladder_observed_best.csv (the diamonds)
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
from config import (DATASET_X_LABELS, DATASET_Y_LABELS, DEFAULT_X_LABEL,
                    V2_FROM_V1)                                    # noqa: E402
from functions import (FUNCTION_MAP, FUNCTION_REGISTRY,
                       canonical_func_name)                        # noqa: E402
from window_ladder import (STRATA, TAIL_A, TAIL_B, observed_best,
                           paired_summary, winners_for)            # noqa: E402

figstyle.apply()

FIGDIR = os.path.join(HERE, "figures")
ANALYSIS = os.path.join(ROOT, "results", "analysis")

# The illustrated datasets, in v1 ids; the figure prints v2 ids, which is what
# Fig. 1 labels.  v2 ds07 / ds08 / ds10 / ds30.
# v2 ds07 / ds23 / ds30.  (ds12, v1 14, was row (b) until 8 Sep 2026: its
# pre-optimum window has four points, on which only the straight line has a
# defined AICc, so it is no longer a scored window.  ds19, v1 22, MySQL, was
# row (b) until 16 Dec 2026: on the corrected thread axis its first-window
# fit peaks inside the window, so it no longer shows a fit still rising.)
DATASETS = (8, 26, 33)
ROW_NAME = {
    8:  "Lerman\u2013Galstyan foraging",
    22: "MySQL throughput (sysbench)",
    26: "N-bead swimmer (evolved locomotion)",
    33: "Li-ion electrolyte conductivity",
}
# The symbol the row header uses for the swept quantity.  Taken per dataset
# rather than parsed out of the axis label, which breaks on multi-word axes
# ("interacting neighbours k" is swept in k, not in "neighbours").
OPT_SYMBOL = {8: "$N$", 22: "$N$", 26: "$N$", 33: "$c$"}
# where the legend of a row covers no measured point (axes fractions)
LEGEND_AT = {8: ("center right", (0.95, 0.62)),
             26: ("center right", (0.95, 0.66))}
COLUMN_TITLE = {
    "before":    "window ends before the optimum",
    "just_past": f"optimum + first {TAIL_A:.0%} of the decline",
    "well_past": f"optimum + {TAIL_B:.0%} of the decline",
}
SUMMARY_LABEL = {
    "before":    "optimum not\nyet observed",
    "just_past": f"optimum + first\n{TAIL_A:.0%} of decline",
    "well_past": f"optimum + {TAIL_B:.0%}\nof decline",
}
FS_ANNOT, LINESPACING = 5.1, 1.3      # the lower-left block
TRUE_COLOR = "#1f7a4d"
REC_COLOR = "#c26a12"
OB_COLOR = "#6b6b6b"
LETTERS = "abcdefghijklmnop"


display_name = figstyle.display_name


def y_scaling(y):
    """(multiplier, axis-label suffix) so tick labels stay short."""
    m = float(np.max(np.abs(y)))
    if m == 0 or not np.isfinite(m):
        return 1.0, ""
    e = int(np.floor(np.log10(m)))
    if -1 <= e <= 3:
        return 1.0, ""
    return 10.0 ** (-e), rf" ($\times 10^{{{e}}}$)"



BLOCK_W, BLOCK_H = 0.44, 0.40      # the lower-left text block, axes fractions


def _clear_x(ax, xd, yd, xc, yc):
    """Leftmost x (axes fraction) where the text block clears curve and data.

    The block sits in the lower-left by default, but on curves that rise
    steeply out of the origin the fit runs straight through it.  Try a few
    positions and keep the first where everything drawn stays above the block.
    """
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    fx = lambda v: (np.asarray(v, float) - x0) / (x1 - x0)      # noqa: E731
    fy = lambda v: (np.asarray(v, float) - y0) / (y1 - y0)      # noqa: E731
    px = np.concatenate([fx(xd), fx(xc)])
    py = np.concatenate([fy(yd), fy(yc)])
    ok = np.isfinite(px) & np.isfinite(py)
    px, py = px[ok], py[ok]

    best, best_clear = 0.065, -np.inf
    for cand in (0.065, 0.20, 0.34, 0.48):
        m = (px > cand - 0.03) & (px < cand + BLOCK_W)
        clear = float(np.min(py[m])) if m.any() else np.inf
        if clear > BLOCK_H:
            return cand
        if clear > best_clear:
            best, best_clear = cand, clear
    return best


def panel_window(ax, x, y, win, x_peak, ds_id, scale, first_col, first_row,
                 symbol):
    cut = float(win.x_cut)
    train = x <= cut
    span = x.max() - x.min()
    ax.axvspan(x.min() - 0.03 * span, cut, color=figstyle.WINDOW_BAND, zorder=0)

    xs = np.linspace(x.min(), x.max(), 600)
    f = FUNCTION_MAP[win.func_name]
    with np.errstate(all="ignore"):
        ys = f.func(xs, *win.params_arr)
    col = figstyle.FUNC_COLOR.get(win.func_name, "#444444")
    ax.plot(xs, ys * scale, color=col, lw=1.2, zorder=4)

    ax.plot(x[~train], y[~train] * scale, "o", ms=2.1, mfc="none", mew=0.5,
            color="#8c8c8c", zorder=3, label="held out")
    ax.plot(x[train], y[train] * scale, "o", ms=2.1,
            color=figstyle.DATA_COLOR, zorder=5, label="fitted on")

    ax.axvline(x_peak, color=TRUE_COLOR, lw=0.9, ls=(0, (4, 2)), zorder=2)
    xhat = float(win.x_hat_opt)
    ax.axvline(xhat, color=REC_COLOR, lw=0.9, ls=(0, (1.5, 1.5)), zorder=2)

    pad = 0.10 * (y.max() - y.min() or 1.0)
    # headroom above the curve for the note on n (paper check 21 Dec 2026:
    # the fit ran through "n = 7" in the first panel)
    ylim = ((y.min() - pad) * scale, (y.max() + 2.6 * pad) * scale)
    ax.set_ylim(*ylim)
    ax.set_xlim(x.min() - 0.03 * span, x.max() + 0.03 * span)

    # The winner's name and its recommendation share one anchored block in the
    # lower-left corner: with a single curve per panel there is nothing to
    # disambiguate, and a label on the curve collides with the data.
    ax_x = _clear_x(ax, x, y * scale, xs, ys * scale)
    tag = (f"recommends past every\nmeasured {symbol} ({xhat:.4g})"
           if win.status == "censored_high" else
           f"recommends {symbol} = {xhat:.4g}")
    body = f"{tag}\nforfeits {win.regret:.0%}"
    ax.annotate(body, xy=(ax_x, 0.05), xycoords="axes fraction",
                xytext=(0, 0), textcoords="offset points",
                fontsize=5.1, va="bottom", ha="left", color=REC_COLOR,
                linespacing=1.3, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                          pad=0.9))
    lift = (body.count("\n") + 1) * FS_ANNOT * LINESPACING + 6.0
    ax.annotate(display_name(win.func_name), xy=(ax_x, 0.05),
                xycoords="axes fraction", xytext=(0, lift),
                textcoords="offset points", fontsize=5.4, va="bottom",
                ha="left", color=col, zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                          pad=0.9))

    n_lib = len({canonical_func_name(f.name) for f in FUNCTION_REGISTRY})
    note = f"$n$ = {win.n_train}"
    if int(win.n_candidates) < n_lib:
        # n_candidates counts FAMILIES with a valid fit and a defined AICc
        # (window_ladder.winners_for); fewer than the library means the
        # winner beat a smaller field, and the panel says so
        note += f", {int(win.n_candidates)} of {n_lib} families fitted"
    ax.text(0.945, 0.965, note, transform=ax.transAxes, fontsize=5.1,
            ha="right", va="top", color="#777777", linespacing=1.25)
    if first_row:
        ax.set_title(COLUMN_TITLE[win.stratum], fontsize=6.6, loc="left")
    ax.set_xlabel(DATASET_X_LABELS.get(ds_id, DEFAULT_X_LABEL), labelpad=1.5)
    if first_col:
        lab = str(DATASET_Y_LABELS.get(ds_id, "performance"))
        lab += y_scaling(y)[1]
        if len(lab) > 28:        # a long label goes on two lines (panel height)
            cut = lab.rfind(" ", 0, len(lab) // 2 + 6)
            lab = lab[:cut] + "\n" + lab[cut + 1:]
        ax.set_ylabel(lab, labelpad=2)
        loc, anchor = LEGEND_AT.get(ds_id, ("lower right", (1.0, 0.0)))
        ax.legend(fontsize=4.6, loc=loc, bbox_to_anchor=anchor, framealpha=0.92,
                  borderpad=0.28, handletextpad=0.4, labelspacing=0.25)
    ax.grid(axis="y", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def panel_regret(ax, S, letter):
    data = [S[S.stratum == s].regret.to_numpy(float) for s in STRATA]
    rng = np.random.default_rng(3)
    bp = ax.boxplot(data, positions=range(len(STRATA)), widths=0.5,
                    showfliers=False, patch_artist=True, zorder=2)
    for b in bp["boxes"]:
        b.set(facecolor=figstyle.lighten(figstyle.CLASS_HUE["D"], 0.78),
              edgecolor=figstyle.CLASS_HUE["D"], linewidth=0.7)
    for el in ("whiskers", "caps", "medians"):
        for a in bp[el]:
            a.set(color=figstyle.CLASS_HUE["D"], linewidth=0.7)

    shown = [V2_FROM_V1[d] for d in DATASETS]
    hue = figstyle.CLASS_HUE["D"]
    for i, s in enumerate(STRATA):
        g = S[S.stratum == s]
        jit = rng.uniform(-0.12, 0.12, len(g))
        mark = g.v2_id.isin(shown).to_numpy()
        # fill = fit class (Q-S4-1, 8 Nov 2026): filled, the fit is still
        # rising at the last point of the full curve (status censored_high);
        # open, it peaks within the full curve.  Rows a-c: larger, ringed.
        rising = (g.status == "censored_high").to_numpy()
        reg = g.regret.to_numpy()
        for sel, filled in ((rising, True), (~rising, False)):
            m = sel & ~mark
            ax.scatter(i + jit[m], reg[m], s=7,
                       facecolors=hue if filled else "white", edgecolors=hue,
                       linewidths=0.6, alpha=0.8, zorder=3,
                       label=(("fit still rising at the end of the full curve"
                               if filled else "fit peaks within the full curve")
                              if i == 0 else None))
            m = sel & mark
            ax.scatter(i + jit[m], reg[m], s=17,
                       facecolors=figstyle.CLASS_HUE["A"] if filled else "white",
                       edgecolors=figstyle.CLASS_HUE["A"], linewidths=0.8,
                       zorder=4)
        # the observed-best baseline on the same windows, right of the box
        ax.scatter(i + 0.36 + 0.4 * jit, g.ob_regret.to_numpy(float), s=8,
                   marker="D", color=OB_COLOR, alpha=0.75, linewidths=0,
                   zorder=3, label="stop at the best observed size"
                   if i == 0 else None)
        # just above the box where the box is small enough for the label to
        # sit there legibly; on the tall box it would land in the scatter, so
        # that one goes to the clear line at the top
        q3 = float(np.percentile(g.regret.to_numpy(float), 75))
        yl = q3 + 0.045 if q3 < 0.25 else 1.035
        # a point of this box inside the label's band would be printed over
        # (third box, "median 0.011", 15 Nov 2026): lift the label above it
        if yl < 1.0:
            for v in np.sort(reg[np.isfinite(reg)]):
                if yl - 0.025 < v < yl + 0.05:
                    yl = float(v) + 0.035
        ax.text(i, yl, f"median {g.regret.median():.3f}", ha="center",
                fontsize=5.5, color=figstyle.CLASS_HUE["D"])

    nb = int((S.ob_regret < S.regret).where(S.stratum == "before").sum())
    nn = int((S.stratum == "before").sum())
    ax.legend(fontsize=5.0, loc="upper right", framealpha=0.92,
              borderpad=0.3, handletextpad=0.3,
              title=f"lower than the fit before the optimum: {nb} of {nn}",
              title_fontsize=5.0)
    ax.set_xticks(range(len(STRATA)))
    ax.set_xticklabels([SUMMARY_LABEL[s] for s in STRATA], fontsize=5.4)
    ax.set_xlim(-0.5, len(STRATA) - 0.35)
    ax.set_ylabel("decision regret of the\nin-window winner", fontsize=6)
    ax.set_title(f"({letter}) Decision regret of the in-window winner on the "
                 f"{S.v2_id.nunique()} curves that support all three windows "
                 "(circles: rows a\u2013c)", fontsize=6.6, loc="left")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(axis="y", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def panel_censored(ax, S, letter):
    frac, tot = [], []
    for s in STRATA:
        g = S[S.stratum == s]
        tot.append(len(g))
        frac.append(float((g.status == "censored_high").mean()))
    bars = ax.bar(range(len(STRATA)), frac, width=0.55,
                  color=figstyle.lighten(figstyle.CLASS_HUE["A"], 0.45),
                  edgecolor=figstyle.CLASS_HUE["A"], linewidth=0.7, zorder=2)
    for i, (b, f, n) in enumerate(zip(bars, frac, tot)):
        ax.text(i, f + 0.02, f"{int(round(f * n))} of {n}", ha="center",
                fontsize=5.5, color=figstyle.CLASS_HUE["A"])
    ax.set_xticks(range(len(STRATA)))
    ax.set_xticklabels([SUMMARY_LABEL[s] for s in STRATA], fontsize=5.4)
    ax.set_ylabel("share of curves", fontsize=6)
    ax.set_ylim(0, 0.72)
    ax.set_title(f"({letter}) Fits still rising at the last\nmeasured point, "
                 "naming no optimum", fontsize=6.6, loc="left")
    ax.grid(axis="y", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def main():
    # panels (d) and (e) compare the three windows on ONE set of curves
    S = paired_summary(pd.read_csv(os.path.join(ANALYSIS,
                                                "window_ladder_summary.csv")))
    ob = [observed_best(int(d), float(c), w)
          for d, c, w in zip(S.dataset_id, S.x_cut, S.winner)]
    S["ob_x"] = [a for a, _ in ob]
    S["ob_regret"] = [b for _, b in ob]
    S[["v2_id", "dataset_id", "stratum", "x_cut", "winner", "x_opt",
       "x_hat_opt", "regret", "ob_x", "ob_regret"]].to_csv(
        os.path.join(ANALYSIS, "window_ladder_observed_best.csv"), index=False)

    nrow = len(DATASETS)
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = gridspec.GridSpec(nrow + 1, 3, figure=fig,
                           height_ratios=[1] * nrow + [1.15],
                           hspace=0.72, wspace=0.27)

    rows = []
    for r, ds_id in enumerate(DATASETS):
        x, y, x_peak, winners, _ = winners_for(ds_id)
        scale, _suffix = y_scaling(y)
        order = [s for s in STRATA if s in winners]
        axes = []
        for c, s in enumerate(order):
            ax = fig.add_subplot(gs[r, c])
            panel_window(ax, x, y, winners[s], x_peak, ds_id, scale,
                         c == 0, r == 0, OPT_SYMBOL.get(ds_id, "$x$"))
            axes.append(ax)
        rows.append((r, ds_id, x_peak, axes))

    panel_regret(fig.add_subplot(gs[nrow, 0:2]), S, LETTERS[nrow])
    panel_censored(fig.add_subplot(gs[nrow, 2]), S, LETTERS[nrow + 1])

    # layout first, THEN the row headers, so they use settled positions
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.055, top=0.928)
    for r, ds_id, x_peak, axes in rows:
        top = max(a.get_position().y1 for a in axes)
        xname = OPT_SYMBOL.get(ds_id, "$x$")
        fig.text(0.008, top + (0.030 if r == 0 else 0.012),
                 f"({LETTERS[r]})  ds{V2_FROM_V1[ds_id]:02d}  "
                 f"{ROW_NAME[ds_id]}   |   measured optimum at "
                 f"{xname} = {x_peak:.4g} (green dashed), "
                 "the fit's recommendation (orange dotted)",
                 fontsize=6.0, color="#444444", va="bottom")

    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "fig_window_ladder.pdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(out)
        fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print("Wrote", out)
    for s in STRATA:
        g = S[S.stratum == s]
        print(f"  {s:10s} n={len(g)}  winner median {g.regret.median():.3f}  "
              f"observed-best median {g.ob_regret.median():.3f}  "
              f"observed-best lower on {int((g.ob_regret < g.regret).sum())}")
    print(S[S.v2_id.isin([V2_FROM_V1[d] for d in DATASETS])]
          [["v2_id", "stratum", "n_train", "winner", "x_hat_opt", "status",
            "regret"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
