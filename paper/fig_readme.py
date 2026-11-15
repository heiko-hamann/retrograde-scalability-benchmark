"""
fig_readme.py — header image of the public repository's README (not a figure
of the paper): a light version of Fig. 1 with twelve curves from different
fields.  Each panel shows the curve (dots) and the law selected by AICc on the
whole curve (line, in its Fig. 1 color; panel tint = its large-N class).  It
reads only files that the public release contains and refits nothing.

Run:     python3.11 paper/fig_readme.py [--out assets/readme_banner.png]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import figstyle                                         # noqa: E402
from fig1_overview import DS_NAME                       # noqa: E402
from config import RESULTS_DIR                          # noqa: E402
from fit_all import load_dataset, prepare_xy            # noqa: E402
from functions import FUNCTION_MAP                      # noqa: E402

# old (v1) ids, two rows of six, spread over the fields of the corpus
SHOW = [1, 8, 25, 41, 22, 7,
        13, 33, 30, 29, 23, 6]
INK, MUTED = "#333333", "#888888"


def main(out):
    v2 = pd.read_csv(os.path.join(RESULTS_DIR, "analysis", "aicc_winners_v2.csv")
                     ).set_index("v1_id")
    params = json.load(open(os.path.join(RESULTS_DIR, "archive",
                                         "best_ever_params.json")))
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.default": "regular"})
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.0),
                             gridspec_kw=dict(wspace=0.12, hspace=0.55))
    fig.patch.set_facecolor("white")
    for ax, v1 in zip(axes.flat, SHOW):
        fn = v2.loc[v1, "best_aicc_func"]
        func = FUNCTION_MAP[fn]
        x_raw, y_raw = load_dataset(v1)
        x, y = prepare_xy(x_raw, y_raw, func, v1)
        p = params[f"ds{v1:02d}"][fn]["params"]
        lo = max(np.min(x), 1e-9) if fn in ("hamann", "hamel") else np.min(x)
        xc = np.linspace(lo, np.max(x), 400)
        with np.errstate(all="ignore"):
            yc = func.func(xc, *[float(p[n]) for n in func.param_names])
        color = figstyle.FUNC_COLOR[fn]
        hue = figstyle.CLASS_HUE[figstyle.FUNC_CLASS[fn]]
        ax.set_facecolor(figstyle.lighten(hue, 0.93))
        ax.scatter(x, y, s=7, color=figstyle.DATA_COLOR, alpha=0.6, lw=0, zorder=3)
        ax.plot(xc, np.where(np.isfinite(yc), yc, np.nan), color=color, lw=2.0,
                zorder=4, solid_capstyle="round")
        ax.margins(x=0.05, y=0.10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        name = DS_NAME[v1]                       # "HNO$_3$": mathtext subscript
        ax.set_title(f"{int(v2.loc[v1, 'v2_id'])}  {name}", loc="left",
                     fontsize=9.5, color=INK, pad=4)
        ax.text(0.0, -0.04, figstyle.display_name(fn), transform=ax.transAxes,
                ha="left", va="top", fontsize=8.5,
                color=figstyle.darken(color, 0.1))
    fig.text(0.125, -0.02,
             "Twelve of the 32 curves (dots) and the law that fits each best "
             "(line, named below; AICc). Numbers are the curve numbers of the paper.",
             ha="left", va="bottom", fontsize=8.5, color=MUTED)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    print(f"Wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "readme_banner.png"))
    main(ap.parse_args().out)
