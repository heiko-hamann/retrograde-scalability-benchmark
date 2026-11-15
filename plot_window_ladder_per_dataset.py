"""
plot_window_ladder_per_dataset.py — the three-window panel (a/b/c of
paper/fig_window_ladder.py) for EVERY corpus dataset, for browsing and for
choosing the one the paper illustrates.

Windows, selection and scoring all come from window_ladder.py, so these panels
and the paper figure cannot disagree:

    (a) before      the last training point lies strictly below the optimum
    (b) just_past   the optimum plus the first 15% of the measured decline
    (c) well_past   the optimum plus 50% of the measured decline

A dataset gets fewer than three panels when its curve cannot support a window:
a monotone or saturating curve has no measured decline, a curve whose optimum
is its first point has nothing before the optimum, and a window with fewer
than window_ladder.MIN_TRAIN points is not scored because the richer forms
have no defined AICc there.  Curves whose y is not a performance measure
(config.DATASET_OBJECTIVE) are not fitted at all.  Every skip is listed at
the end of the run rather than passed over silently.

Outputs:
    results/plots/per_dataset/window_ladder/ds<v2>_window_ladder.png
    results/analysis/window_ladder_per_dataset.csv   (every fitted candidate)
    results/analysis/window_ladder_summary.csv       (the winners, one row
                                                      per dataset x window)

Usage:  python3.11 plot_window_ladder_per_dataset.py [--datasets 7,12,24]
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "paper"))

import figstyle                                                    # noqa: E402
from config import (RESULTS_DIR, CORPUS_V2_IDS, V2_FROM_V1, DATASET_LABELS,
                    DATASET_DESCRIPTIONS, DATASET_X_LABELS,
                    DATASET_Y_LABELS, DEFAULT_X_LABEL)             # noqa: E402
from functions import FUNCTION_MAP                                 # noqa: E402
from window_ladder import (STRATA, TAIL_A, TAIL_B, MIN_TRAIN, eligible,
                           winners_for)                            # noqa: E402

figstyle.apply()

OUTDIR = os.path.join(RESULTS_DIR, "plots", "per_dataset", "window_ladder")
ANALYSIS = os.path.join(RESULTS_DIR, "analysis")
TRUE_COLOR = "#1f7a4d"
REC_COLOR = "#c26a12"
PANEL_TITLE = {
    "before":    "(a) window ends BEFORE the optimum",
    "just_past": f"(b) optimum + first {TAIL_A:.0%} of the decline",
    "well_past": f"(c) optimum + {TAIL_B:.0%} of the decline",
}


def draw_panel(ax, x, y, win, x_peak, ds_id, show_ylabel):
    """One window: the train/test split, the winner's fit, the two optima."""
    cut = float(win.x_cut)
    train = x <= cut
    span = x.max() - x.min()
    ax.axvspan(x.min() - 0.03 * span, cut, color=figstyle.WINDOW_BAND, zorder=0)

    xs = np.linspace(x.min(), x.max(), 600)
    f = FUNCTION_MAP[win.func_name]
    with np.errstate(all="ignore"):
        ys = f.func(xs, *win.params_arr)
    col = figstyle.FUNC_COLOR.get(win.func_name, "#444444")
    ax.plot(xs, ys, color=col, lw=1.3, zorder=4)

    ax.plot(x[~train], y[~train], "o", ms=2.4, mfc="none", mew=0.55,
            color="#8c8c8c", zorder=3, label="held out")
    ax.plot(x[train], y[train], "o", ms=2.4, color=figstyle.DATA_COLOR,
            zorder=5, label="fitted on")

    ax.axvline(x_peak, color=TRUE_COLOR, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.axvline(float(win.x_hat_opt), color=REC_COLOR, lw=0.9,
               ls=(0, (1.5, 1.5)), zorder=2)

    pad = 0.10 * (y.max() - y.min() or 1.0)
    ylim = (y.min() - pad, y.max() + pad)
    ax.set_ylim(*ylim)
    ax.set_xlim(x.min() - 0.03 * span, x.max() + 0.03 * span)

    # direct label, kept clear of the panel title when the curve runs high
    j = int(0.62 * len(xs))
    yj = ys[j] if np.isfinite(ys[j]) else np.nanmedian(ys)
    high = np.isfinite(yj) and yj > 0.5 * (ylim[0] + ylim[1])
    ax.annotate(f"AICc winner:\n{win.func_name}",
                xy=(xs[j], np.clip(yj, *ylim)), xytext=(0, -7 if high else 7),
                textcoords="offset points", fontsize=5.4, color=col,
                ha="center", va="top" if high else "bottom",
                linespacing=1.25, zorder=6)

    xhat = float(win.x_hat_opt)
    tag = (f"recommends the largest\n$N$ tested ({xhat:.3g})"
           if win.status == "censored_high" else
           f"recommends $N$ = {xhat:.3g}")
    reg = win.regret
    tag += (f"\nforfeits {reg:.0%} of the optimum" if np.isfinite(reg)
            else "\nregret undefined")
    ax.text(0.045, 0.055, tag, transform=ax.transAxes, fontsize=5.3,
            va="bottom", ha="left", color=REC_COLOR, linespacing=1.3,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))

    ax.set_title(f"{PANEL_TITLE[win.stratum]}   ($n$ = {win.n_train} fitted)",
                 fontsize=6.6, loc="left")
    ax.set_xlabel(DATASET_X_LABELS.get(ds_id, DEFAULT_X_LABEL))
    if show_ylabel:
        ax.set_ylabel(DATASET_Y_LABELS.get(ds_id, "performance"))
        ax.legend(fontsize=4.8, loc="lower right", framealpha=0.92,
                  borderpad=0.3, handletextpad=0.45, labelspacing=0.3)
    ax.grid(axis="y", color=figstyle.GRID_COLOR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def one_dataset(ds_id: int):
    """Render one dataset; return (summary rows, full table, skip reason)."""
    v2 = V2_FROM_V1.get(ds_id)
    ok, why = eligible(ds_id)
    if not ok:
        return [], pd.DataFrame(), why
    x, y, x_peak, winners, table = winners_for(ds_id)
    if not winners:
        return [], table, ("no window with a measured decline and at least "
                           f"{MIN_TRAIN} training points")

    order = [s for s in STRATA if s in winners]
    fig, axes = plt.subplots(1, len(order), figsize=(2.4 * len(order), 2.5),
                             squeeze=False)
    for i, s in enumerate(order):
        draw_panel(axes[0][i], x, y, winners[s], x_peak, ds_id, i == 0)

    desc = str(DATASET_DESCRIPTIONS.get(ds_id, DATASET_LABELS.get(ds_id, "")))
    fig.text(0.006, 0.982,
             f"ds{v2:02d} (v1 ds{ds_id:02d}): {desc[:78]}   |   optimum "
             f"$N$ = {x_peak:.4g} (green dashed)   |   recommendation "
             f"(orange dotted)", fontsize=5.6, color="#555555", va="top")
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.165, top=0.87,
                        wspace=0.26)

    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"ds{v2:02d}_window_ladder.png")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(out, dpi=200)
    plt.close(fig)

    rows = []
    for s in order:
        w = winners[s]
        rows.append(dict(v2_id=v2, dataset_id=ds_id, stratum=s,
                         peak_stratum=w.peak_stratum, x_cut=w.x_cut,
                         n_train=w.n_train, n_test=w.n_test,
                         winner=w.func_name, k=w.k, train_aicc=w.train_aicc,
                         raw_winner=w.raw_winner,
                         fallback_used=w.fallback_used,
                         n_candidates=w.n_candidates,
                         x_opt=w.x_opt, x_hat_opt=w.x_hat_opt,
                         status=w.status, regret=w.regret))
    return rows, table, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="",
                    help="comma-separated v1 ids (default: the v2 corpus)")
    args = ap.parse_args()
    subset = bool(args.datasets)
    ids = ([int(s) for s in args.datasets.split(",")] if subset
           else list(CORPUS_V2_IDS))

    summary, tables, skipped = [], [], []
    for ds_id in ids:
        try:
            rows, table, why = one_dataset(ds_id)
        except Exception as e:                          # noqa: BLE001
            skipped.append((ds_id, f"{type(e).__name__}: {e}"))
            continue
        if why:
            skipped.append((ds_id, why))
            continue
        summary.extend(rows)
        if len(table):
            tables.append(table)
        print(f"  ds{V2_FROM_V1.get(ds_id):02d} (v1 {ds_id:2d}): "
              + ", ".join(f"{r['stratum']}={r['winner']}/"
                          f"{r['regret']:.3f}" for r in rows))

    os.makedirs(ANALYSIS, exist_ok=True)
    S = pd.DataFrame(summary)
    # A --datasets run must never overwrite the corpus-level summary that the
    # paper figure reads; it writes beside it instead.
    tag = "_subset" if subset else ""
    S.to_csv(os.path.join(ANALYSIS, f"window_ladder_summary{tag}.csv"),
             index=False)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(
            os.path.join(ANALYSIS, f"window_ladder_per_dataset{tag}.csv"),
            index=False)
    if subset:
        print("  (subset run: wrote *_subset.csv, corpus summary untouched)")

    print(f"\nWrote {S.v2_id.nunique() if len(S) else 0} figures to {OUTDIR}")
    if len(S):
        print("\nmedian regret of the in-window winner, by window:")
        print(S.groupby("stratum").regret
               .agg(["size", "median"]).reindex(STRATA).round(4).to_string())
        print("\nwindows whose recommendation is censored at the largest "
              f"measured N: {(S.status == 'censored_high').sum()} of {len(S)}")
    if skipped:
        print("\nnot drawn:")
        for ds_id, why in skipped:
            print(f"  ds{V2_FROM_V1.get(ds_id)} (v1 {ds_id}): {why}")


if __name__ == "__main__":
    main()
