"""
fig1_overview.py — publication Figure 1: every v2 benchmark dataset with its
AICc-winning fit, grouped by winning family, one fixed color per function
(hue = forced large-N class). Vector PDF output.

Data: results/analysis/aicc_winners_v2.csv (v2 view),
      results/archive/best_ever_params.json (fit parameters),
      results/metrics/all_metrics.csv (R^2),
      datasets/ via fit_all.load_dataset (v1 ids).

Run with:  python3.11 paper/fig1_overview.py   (from the repo root)
Output:    paper/figures/fig1_overview.pdf
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figstyle
from asymptotics import ASYMPTOTICS, CLASS_NAMES
from config import RESULTS_DIR, DATASET_Y_TRANSFORM
from functions import FUNCTION_MAP, FUNCTION_REGISTRY
from fit_all import load_dataset, prepare_xy

figstyle.apply()


def _tickfmt(v, _pos=None):
    if v == 0:
        return "0"
    a = abs(v)
    if 1e-3 <= a < 1e5:
        t = f"{v:g}"
        return t
    m = f"{v:.0e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")
    return m

FUNC = {f.name: f for f in FUNCTION_REGISTRY}

N_COLS = 6
R2_BOTTOM = {4, 29, 31, 32}      # v2 ids with rising curves under the top-right
PANEL_W, PANEL_H = 1.18, 1.00        # inches
HEADER_H, GAP_H = 0.28, 0.10     # two-line header: name+class, formula
HEADER_H_SINGLES = 0.36          # singles row: three text lines need more bar

# family -> paper display name (hybrid scheme; docs/CORPUS_V2.md)
# The paper's single naming table (figstyle.FUNC_DISPLAY); kept under the
# name DISPLAY so the two call sites below read unchanged.
DISPLAY = figstyle.FUNC_DISPLAY


def formula_of(fam):
    # formula_tex is written for LaTeX (catalogue); matplotlib's mathtext
    # lacks \big and \tfrac, so drop the sizing commands here
    tex = ASYMPTOTICS[fam].formula_tex.replace(r"\tfrac", r"\frac")
    for cmd in (r"\bigl", r"\bigr", r"\big"):
        tex = tex.replace(cmd, "")
    tex = tex.replace(r"\ge ", r"\geq ")          # mathtext knows only \geq
    return f"$y = {tex}$"


# v1 id -> short dataset name shown under the dsXX tag in each panel
DS_NAME = {
    1:  "car traffic",
    2:  "highway traffic",
    4:  "robot foraging",
    5:  "task allocation",
    6:  "swarm model",
    7:  "bucket brigade",
    8:  "swarm foraging",
    9:  "team coordination",
    10: "network optimization",
    11: "taxis success",
    13: "HNO$_3$ conductivity",
    14: "collective decision",
    15: "coverage",
    16: "swarm tracking",
    17: "chase & escape",
    18: "puck collection",
    19: "LiPF$_6$ conductivity",
    20: "odor localization",
    22: "MySQL sysbench",
    23: "object manipulation",
    24: "salmon foraging",
    25: "warehouse robots",
    26: "N-bead swimmer",
    27: "foraging throughput",
    28: "decision accuracy",
    29: "Ising transition",
    30: "sailfish hunting",
    31: "pheromone foraging",
    32: "PDE solver",
    33: "Li-ion electrolyte",
    40: "LMAPF (Paris)",
    41: "stick pulling",
}


def pack_rows(groups):
    """Pack [ (family,[ids]) ] into rows of N_COLS with 1-col gaps, in the
    given order: a family joins the LAST row if it fits there, else opens a
    new row.  Earlier rows are never back-filled, so reading order is the
    order of wins the caption states (audit 2026-09-22 C7; the greedy
    back-fill gave rows of 7, 4, 6, 3, 2 wins)."""
    rows = []
    def place(fam, ids):
        if rows:
            row = rows[-1]
            start = row[-1][2] + len(row[-1][1]) + 1
            if start + len(ids) <= N_COLS:
                row.append((fam, ids, start))
                return
        rows.append([(fam, ids, 0)])
    seen = set()
    for fam, ids in groups:
        chunks = [ids[i:i + N_COLS] for i in range(0, len(ids), N_COLS)]
        for k, ch in enumerate(chunks):
            place(fam if k == 0 else f"{fam}__cont", ch)
    return rows


def draw_panel(ax, v1_id, v2_id, func_name, r2, params_json, color, name=""):
    func = FUNC[func_name]
    x_raw, y_raw = load_dataset(v1_id)
    x, y = prepare_xy(x_raw, y_raw, func, v1_id)
    ax.scatter(x, y, s=2.6, color=figstyle.DATA_COLOR, alpha=0.65,
               linewidths=0, zorder=3, rasterized=False)
    entry = params_json.get(f"ds{v1_id:02d}", {}).get(func_name)
    if entry and entry.get("params"):
        p = entry["params"]
        try:
            params = np.array([float(p[n]) for n in func.param_names])
            x_min = max(np.min(x), 1e-9) if func_name in ("hamann", "hamel") \
                else np.min(x)
            xc = np.linspace(x_min, np.max(x), 400)
            with np.errstate(all="ignore"):
                yc = func.func(xc, *params)
            yc = np.where(np.isfinite(yc), yc, np.nan)
            ax.plot(xc, yc, color=color, lw=1.1, zorder=4,
                    solid_capstyle="round")
        except Exception:
            pass
    # dsXX + name share one line at the bottom-left of every panel, keeping
    # the top strip free for the data
    # panels plotted on a transformed y scale carry a dagger (audit
    # 2026-09-22 C7; config.DATASET_Y_TRANSFORM, explained in the caption)
    mark = "\u2020" if v1_id in DATASET_Y_TRANSFORM else ""
    ax.text(0.035, 0.055, f"ds{v2_id:02d}{mark}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=5.6, fontweight="bold",
            color="#333333", zorder=6,
            bbox=dict(facecolor="white", alpha=0.65, pad=0.6, lw=0))
    if name:
        ax.text(0.300 if mark else 0.245, 0.055, name, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=4.4, color="#777777",
                zorder=5.5,
                bbox=dict(facecolor="white", alpha=0.65, pad=0.5, lw=0))
    # rising curves occupy the top-right corner: drop the R2 label to the
    # bottom-right there (v2 ids listed in R2_BOTTOM); elsewhere it sits a
    # step below the dsXX+name line so the two never collide
    if v2_id in R2_BOTTOM:
        # one line above the bottom label strip
        r2_xy, r2_va = (0.965, 0.165), "bottom"
    else:
        r2_xy, r2_va = (0.965, 0.82), "top"
    ax.text(*r2_xy, f"$R^2\\!=\\!${r2:.2f}", transform=ax.transAxes,
            ha="right", va=r2_va, fontsize=4.6, color="#888888", zorder=6,
            bbox=dict(facecolor="white", alpha=0.65, pad=0.5, lw=0))
    ax.locator_params(axis="x", nbins=3)
    ax.locator_params(axis="y", nbins=3)
    ax.tick_params(length=1.2, pad=1, labelsize=4.2)
    fmt = mticker.FuncFormatter(_tickfmt)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.margins(x=0.04, y=0.08)


def main():
    v2 = pd.read_csv(os.path.join(RESULTS_DIR, "analysis",
                                  "aicc_winners_v2.csv"))
    am = pd.read_csv(os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv"),
                     usecols=["dataset_id", "func_name", "r2"])
    params_json = json.load(open(os.path.join(
        RESULTS_DIR, "archive", "best_ever_params.json")))

    # groups ordered by size desc then name; multi-win families first,
    # singles merged into one trailing pseudo-group
    fams = v2.groupby("family").v1_id.apply(list)
    multi = sorted(((f, ids) for f, ids in fams.items() if len(ids) > 1),
                   key=lambda kv: (-len(kv[1]), kv[0]))
    singles = sorted((f, ids) for f, ids in fams.items() if len(ids) == 1)
    groups = [(f, sorted(ids)) for f, ids in multi]
    rows = pack_rows(groups)
    if singles:
        ids = [ids[0] for _, ids in singles]
        # one-win families can outnumber the columns (15 winning families on
        # 5 Sep 2026): wrap them over as many rows as needed
        for k in range(0, len(ids), N_COLS):
            rows.append([("__singles__", ids[k:k + N_COLS], 0)])

    n_rows = len(rows)
    header_hs = [HEADER_H_SINGLES
                 if any(f == "__singles__" for f, _, _ in row) else HEADER_H
                 for row in rows]
    fig_w = N_COLS * PANEL_W + 0.15
    fig_h = sum(PANEL_H + GAP_H + h for h in header_hs) + 0.05
    fig = plt.figure(figsize=(fig_w, fig_h))

    heights = []
    for h in header_hs:
        heights += [h, PANEL_H, GAP_H]
    gs = gridspec.GridSpec(3 * n_rows, N_COLS, figure=fig,
                           height_ratios=heights, hspace=0.32, wspace=0.30,
                           left=0.02, right=0.995, top=0.995, bottom=0.005)

    v2map = v2.set_index("v1_id")
    r2map = am.set_index(["dataset_id", "func_name"]).r2

    for ri, row in enumerate(rows):
        hdr = fig.add_subplot(gs[3 * ri, :])
        hdr.set_xlim(0, N_COLS); hdr.set_ylim(0, 1); hdr.axis("off")
        for fam, ids, start in row:
            if fam == "__singles__":
                # per-panel mini headers, one win each, three lines:
                # name / formula / class letter + class name
                for j, v1 in enumerate(ids):
                    f = v2map.loc[v1, "family"]
                    color = figstyle.FUNC_COLOR[f]
                    cls = figstyle.FUNC_CLASS[f]
                    x0 = start + j
                    hdr.add_patch(plt.Rectangle(
                        (x0 + 0.005, 0.06), 0.99, 0.88,
                        facecolor=figstyle.lighten(color, 0.85),
                        edgecolor="none", zorder=1))
                    hdr.add_patch(plt.Rectangle(
                        (x0 + 0.03, 0.10), 0.07, 0.80,
                        facecolor=color, edgecolor="none", zorder=2))
                    hdr.text(x0 + 0.13, 0.80, DISPLAY.get(f, FUNCTION_MAP[f].display_name), fontsize=5.6,
                             fontweight="bold", color="#222222",
                             va="center", zorder=2)
                    hdr.text(x0 + 0.13, 0.50, formula_of(f), fontsize=4.2,
                             color="#444444", va="center", zorder=2)
                    hdr.text(x0 + 0.13, 0.18,
                             f"class {cls} · {CLASS_NAMES[cls]}",
                             fontsize=4.0, color="#666666",
                             va="center", zorder=2)
            else:
                base = fam.replace("__cont", "")
                cont = fam.endswith("__cont")
                color = figstyle.FUNC_COLOR[base]
                cls = figstyle.FUNC_CLASS[base]
                width = len(ids)
                hdr.add_patch(plt.Rectangle(
                    (start + 0.005, 0.06), width - 0.01, 0.88,
                    facecolor=figstyle.lighten(color, 0.82),
                    edgecolor="none", zorder=1))
                hdr.add_patch(plt.Rectangle(
                    (start + 0.03, 0.14), 0.07, 0.72,
                    facecolor=color, edgecolor="none", zorder=2))
                label = DISPLAY.get(base, FUNCTION_MAP[base].display_name) + (" (cont.)" if cont else "")
                hdr.text(start + 0.14, 0.70, label, fontsize=6.8,
                         fontweight="bold", color="#222222",
                         va="center", zorder=2)
                hdr.text(start + 0.14, 0.26, formula_of(base), fontsize=5.4,
                         color="#444444", va="center", zorder=2)
                if not cont:
                    hdr.text(start + width - 0.04, 0.70,
                             f"class {cls} · {CLASS_NAMES[cls]} · "
                             f"{len(fams[base])} win"
                             + ("s" if len(fams[base]) > 1 else ""),
                             fontsize=4.6, color="#666666",
                             ha="right", va="center", zorder=2)
        for fam, ids, start in row:
            for j, v1 in enumerate(ids):
                ax = fig.add_subplot(gs[3 * ri + 1, start + j])
                f = (v2map.loc[v1, "family"] if fam == "__singles__"
                     else fam.replace("__cont", ""))
                w = v2map.loc[v1, "best_aicc_func"]
                draw_panel(ax, v1, int(v2map.loc[v1, "v2_id"]), w,
                           float(r2map.loc[(v1, w)]), params_json,
                           figstyle.FUNC_COLOR[f], name=DS_NAME.get(v1, ""))

    out = os.path.join(ROOT, "paper", "figures", "fig1_overview.pdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(out)
    plt.close(fig)
    print("Wrote", out, f"({fig_w:.1f} x {fig_h:.1f} in)")


if __name__ == "__main__":
    main()
