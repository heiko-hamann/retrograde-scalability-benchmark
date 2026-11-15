"""
fig1_gallery.py — Fig. 1 of the paper_from_video manuscript, arranged for its
page: text width 460.9 pt, figure plus caption on one page.

Same data, colors, names and order as paper/fig1_overview.py (imported, not
copied); only the arrangement and the type sizes differ:
  * drawn at print size, so \\includegraphics[width=\\linewidth] does not scale
    it and no label is below 5 pt (one formula is shrunk and reported);
  * six columns without spacer columns; families keep the order of wins and
    stay whole, a family joins the previous row when it fits there;
  * the free cells next to a short row hold the key to the line colors;
  * the curve's number and system stand above each panel, R^2 goes to the
    emptiest corner, so no label covers data.
Nothing under paper/ is written.

Run:     python3.11 paper_from_video/manuscript/fig1_gallery.py
Output:  paper_from_video/manuscript/figures/fig1_gallery.pdf
Use:     \\includegraphics[width=\\linewidth]{figures/fig1_gallery.pdf}
The script exits with status 1 if any label is wider than its box.
"""
from __future__ import annotations

import json
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE                     # the repository root: the folder of config.py
while not os.path.exists(os.path.join(ROOT, "config.py")):   # (paper/ in the
    ROOT = os.path.dirname(ROOT)                             # public release)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "paper"))

import figstyle                                      # noqa: E402
import fig1_overview as f1                           # noqa: E402
from asymptotics import CLASS_NAMES                  # noqa: E402
from config import RESULTS_DIR, DATASET_Y_TRANSFORM  # noqa: E402
from functions import FUNCTION_MAP                   # noqa: E402
from fit_all import load_dataset, prepare_xy         # noqa: E402

W = 460.9                    # \linewidth of the manuscript (pt)
N_COLS = 6
H_AX = 43.0                  # height of a panel's axes (pt)
LEGEND_MIN_CELLS = 3         # the key needs this many free cells in a row

# type sizes at print size (pt)
FS_TICK, FS_NAME, FS_ID, FS_R2 = 5.0, 5.0, 5.6, 5.0
FS_FAM, FS_FORM, FS_META = 6.6, 5.4, 5.0
FS_FAM_S, FS_FORM_S = 6.0, 5.0

# vertical budget of one row (pt)
H_HDR = 11.0                 # one-line header of a family with several wins
H_HDR_S = 18.5               # two-line headers of the one-win families
H_HGAP = 2.5
H_TITLE = 9.2                # "ds02 highway traffic" above the axes
H_TICK = 8.5
H_ROWGAP = 5.5
PAD_L, PAD_R = 17.0, 4.0     # y tick labels / gutter inside a cell


def disp(fam):
    return f1.DISPLAY.get(fam, FUNCTION_MAP[fam].display_name)


def pack_rows(multi, singles):
    """Rows of N_COLS cells.  Families in the given order; a family (or the
    overflow of one) joins the last row if it fits, else opens a row.  Earlier
    rows are never back-filled, so reading order is the order of wins.  The
    one-win families follow in rows of their own."""
    rows = []
    for fam, ids in multi:
        for k in range(0, len(ids), N_COLS):
            chunk = ids[k:k + N_COLS]
            item = dict(kind="fam", fam=fam, ids=chunk, cont=k > 0)
            if rows and rows[-1]["used"] + len(chunk) <= N_COLS:
                item["col"] = rows[-1]["used"]
                rows[-1]["items"].append(item)
                rows[-1]["used"] += len(chunk)
            else:
                item["col"] = 0
                rows.append(dict(items=[item], used=len(chunk), singles=False))
    for k in range(0, len(singles), N_COLS):
        chunk = singles[k:k + N_COLS]
        rows.append(dict(items=[dict(kind="singles", items=chunk, col=0)],
                         used=len(chunk), singles=True))
    return rows


class Page:
    """A figure addressed in points, origin bottom-left."""

    def __init__(self, rows):
        self.rows = rows
        self.cw = W / N_COLS
        self.row_h = [self.hdr_h(r) + H_HGAP + H_TITLE + H_AX + H_TICK
                      + H_ROWGAP for r in rows]
        self.H = sum(self.row_h) - H_ROWGAP + 1.0
        self.fig = plt.figure(figsize=(W / 72.0, self.H / 72.0))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set_xlim(0, W)
        self.bg.set_ylim(0, self.H)
        self.bg.axis("off")
        self.too_wide = 0

    @staticmethod
    def hdr_h(row):
        return H_HDR_S if row["singles"] else H_HDR

    def row_top(self, ri):
        return self.H - 0.5 - sum(self.row_h[:ri])

    def axes_top(self, ri):
        return self.row_top(ri) - self.hdr_h(self.rows[ri]) - H_HGAP - H_TITLE

    def width(self, artist):
        self.fig.canvas.draw()
        ext = artist.get_window_extent(self.fig.canvas.get_renderer())
        return ext.width * 72.0 / self.fig.dpi

    def text(self, x, y, s, maxw=None, tag="", **kw):
        """Text on the page; reports it if it is wider than maxw."""
        kw.setdefault("va", "center_baseline")
        t = self.bg.text(x, y, s, **kw)
        w = self.width(t)
        if maxw is not None and w > maxw:
            self.too_wide += 1
            print(f"  TOO WIDE {w:5.1f} > {maxw:5.1f} pt: {tag or s}")
        return t, w

    def axes(self, ri, col):
        return self.fig.add_axes([
            (col * self.cw + PAD_L) / W, (self.axes_top(ri) - H_AX) / self.H,
            (self.cw - PAD_L - PAD_R) / W, H_AX / self.H])


def r2_place(ax, x, y, xc, yc):
    """Of six places along the top and bottom edge, the one with the fewest
    data and curve samples under the label (ties: the first listed)."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px, py = np.concatenate([x, xc]), np.concatenate([y, yc])
    ok = np.isfinite(px) & np.isfinite(py)
    u, v = (px[ok] - x0) / (x1 - x0), (py[ok] - y0) / (y1 - y0)
    bw, bh = 0.48, 0.19
    mid = np.abs(u - 0.5) < bw / 2
    boxes = {"TR": (u > 1 - bw) & (v > 1 - bh), "BR": (u > 1 - bw) & (v < bh),
             "BL": (u < bw) & (v < bh), "TL": (u < bw) & (v > 1 - bh),
             "BC": mid & (v < bh), "TC": mid & (v > 1 - bh)}
    order = list(boxes)
    return min(boxes, key=lambda k: (boxes[k].sum(), order.index(k)))


def draw_panel(P, ri, col, v1, fam, v2map, r2map, params_json):
    ax = P.axes(ri, col)
    fname = v2map.loc[v1, "best_aicc_func"]
    func = f1.FUNC[fname]
    p = params_json.get(f"ds{v1:02d}", {}).get(fname, {}).get("params")
    try:
        x_raw, y_raw = load_dataset(v1)
    except FileNotFoundError:
        x_raw = None
    if x_raw is None or p is None:
        # a curve withheld from the public release (its raw values and fit
        # parameters are not distributed): the panel keeps its place, title
        # and R^2, without points or fit
        print(f"  ds{v1:02d}: data withheld, panel left empty")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(0.5, 0.5, "data withheld", transform=ax.transAxes,
                ha="center", va="center", fontsize=FS_R2, color="#777777")
        ax.text(0.98, 0.04, f"$R^2\\!=\\!${float(r2map.loc[(v1, fname)]):.2f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_R2, color="#777777", zorder=6)
        panel_title(P, ri, col, v1, v2map)
        return
    x, y = prepare_xy(x_raw, y_raw, func, v1)
    ax.scatter(x, y, s=3.2, color=figstyle.DATA_COLOR, alpha=0.65,
               linewidths=0, zorder=3)
    params = np.array([float(p[n]) for n in func.param_names])
    x_min = max(np.min(x), 1e-9) if fname in ("hamann", "hamel") else np.min(x)
    xc = np.linspace(x_min, np.max(x), 400)
    with np.errstate(all="ignore"):
        yc = func.func(xc, *params)
    yc = np.where(np.isfinite(yc), yc, np.nan)
    ax.plot(xc, yc, color=figstyle.FUNC_COLOR[fam], lw=1.2, zorder=4,
            solid_capstyle="round")
    ax.margins(x=0.04, y=0.08)
    ax.locator_params(axis="x", nbins=3)
    ax.locator_params(axis="y", nbins=3)
    ax.tick_params(length=1.6, pad=1.2, labelsize=FS_TICK)
    fmt = mticker.FuncFormatter(f1._tickfmt)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    place = r2_place(ax, x, y, xc, yc)
    cx, ha = {"R": (0.98, "right"), "L": (0.03, "left"),
              "C": (0.50, "center")}[place[1]]
    top = place[0] == "T"
    ax.text(cx, 0.97 if top else 0.04,
            f"$R^2\\!=\\!${float(r2map.loc[(v1, fname)]):.2f}",
            transform=ax.transAxes, ha=ha, va="top" if top else "bottom",
            fontsize=FS_R2, color="#777777", zorder=6)
    panel_title(P, ri, col, v1, v2map)


def panel_title(P, ri, col, v1, v2map):
    # above the axes: the curve's number, then the system.  A "$_6$" in the
    # name is set as its own small text: mathtext would raise the whole name.
    v2 = int(v2map.loc[v1, "v2_id"])
    mark = "\u2020" if v1 in DATASET_Y_TRANSFORM else ""
    xx, yb = col * P.cw + 2.0, P.axes_top(ri) + 4.2
    _, w = P.text(xx, yb, f"ds{v2:02d}{mark}", fontsize=FS_ID,
                  fontweight="bold", color="#333333", va="baseline")
    xx += w + 2.2
    for k, part in enumerate(re.split(r"\$_(\d)\$", f1.DS_NAME.get(v1, ""))):
        sub = k % 2 == 1
        _, w = P.text(xx, yb - (1.2 if sub else 0), part, va="baseline",
                      fontsize=FS_NAME * (0.72 if sub else 1), color="#666666")
        xx += w + (0.3 if sub else 0)
    if xx > (col + 1) * P.cw - 2.0:
        P.too_wide += 1
        print(f"  TOO WIDE: title of ds{v2:02d}")


def bar(P, x0, top, w, h, color, tint):
    P.bg.add_patch(plt.Rectangle((x0, top - h), w, h, lw=0,
                                 facecolor=figstyle.lighten(color, tint)))
    P.bg.add_patch(plt.Rectangle((x0, top - h), 3.0, h, lw=0, facecolor=color))


def header(P, ri, col, span, fam, wins, cont):
    """One line over a family's panels: name, formula, number of wins."""
    x0, top, w = col * P.cw + 1.0, P.row_top(ri), span * P.cw - 2.0
    bar(P, x0, top, w, H_HDR, figstyle.FUNC_COLOR[fam], 0.82)
    y = top - H_HDR / 2
    if cont:
        P.text(x0 + 6, y, disp(fam) + ", cont.", fontsize=FS_FAM - 0.6,
               fontweight="bold", color="#222222", maxw=w - 8)
        return
    _, wn = P.text(x0 + 6, y, disp(fam), fontsize=FS_FAM, fontweight="bold",
                   color="#222222")
    _, wm = P.text(x0 + w - 3, y, f"{wins} wins", fontsize=FS_META,
                   color="#555555", ha="right")
    P.text(x0 + 6 + wn + 7, y, f1.formula_of(fam), fontsize=FS_FORM,
           color="#444444", maxw=w - 6 - wn - 7 - wm - 8,
           tag=f"formula of {fam}")


def header_single(P, ri, col, fam):
    """Two lines over one panel: name, formula."""
    x0, top, w = col * P.cw + 1.0, P.row_top(ri), P.cw - 2.0
    bar(P, x0, top, w, H_HDR_S, figstyle.FUNC_COLOR[fam], 0.85)
    P.text(x0 + 6, top - 5.4, disp(fam), fontsize=FS_FAM_S, fontweight="bold",
           color="#222222", maxw=w - 8)
    # formula at 5 pt; if too wide, set the binary operators tight, and only
    # then shrink it, reported so that a size below 5 pt never passes unseen
    tex = f1.formula_of(fam)
    t, wt = P.text(x0 + 5, top - 13.4, tex, fontsize=FS_FORM_S,
                   color="#444444")
    if wt > w - 6:
        t.set_text(tex.replace(" + ", "{+}").replace("-1", "{-}1"))
        wt = P.width(t)
    if wt > w - 6:
        fs = FS_FORM_S * (w - 6) / wt
        t.set_fontsize(fs)
        print(f"  formula of {fam}: shrunk to {fs:.2f} pt to fit its bar")


def legend(P, ri, col, span):
    """Key to the line colors, in the free cells of row ri."""
    top, x0, w = P.row_top(ri), col * P.cw + 10.0, span * P.cw - 14.0
    P.text(x0, top - 6.0, "Line color: large-$N$ class of the winning form",
           fontsize=FS_FAM - 0.4, fontweight="bold", color="#222222", maxw=w)
    classes = ["C", "D", "E", "F", "B", "A"]     # declines first, growth last
    nrow = 2 if span >= 4 else 3
    colw = w / int(np.ceil(len(classes) / nrow))
    for k, c in enumerate(classes):
        x, y = x0 + (k // nrow) * colw, top - 19.0 - (k % nrow) * 10.5
        P.bg.plot([x, x + 12], [y, y], color=figstyle.CLASS_HUE[c], lw=2.0,
                  solid_capstyle="round")
        P.text(x + 16, y, CLASS_NAMES[c], fontsize=FS_META + 0.4,
               color="#333333", maxw=colw - 18)
    notes = ["Shades of one hue are different forms of one class.",
             "Dots: the curve; line: the form selected by AICc."]
    if span >= 4:
        notes = [" ".join(notes)]
    for k, note in enumerate(notes):
        P.text(x0, top - 19.0 - nrow * 10.5 - 1.5 - k * 7.5, note,
               fontsize=FS_META, color="#666666", maxw=w)


def main():
    v2 = pd.read_csv(os.path.join(RESULTS_DIR, "analysis",
                                  "aicc_winners_v2.csv"))
    am = pd.read_csv(os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv"),
                     usecols=["dataset_id", "func_name", "r2"])
    with open(os.path.join(RESULTS_DIR, "archive",
                           "best_ever_params.json")) as fh:
        params_json = json.load(fh)
    v2map = v2.set_index("v1_id")
    r2map = am.set_index(["dataset_id", "func_name"]).r2

    # the order of paper/fig1_overview.py: wins descending, then name; the
    # one-win families last, by name
    fams = v2.groupby("family").v1_id.apply(sorted)
    multi = sorted(((f, ids) for f, ids in fams.items() if len(ids) > 1),
                   key=lambda kv: (-len(kv[1]), kv[0]))
    singles = [(f, ids[0]) for f, ids in sorted(fams.items()) if len(ids) == 1]
    rows = pack_rows(multi, singles)
    P = Page(rows)

    n_panels = 0
    for ri, row in enumerate(rows):
        for it in row["items"]:
            if it["kind"] == "fam":
                header(P, ri, it["col"], len(it["ids"]), it["fam"],
                       len(fams[it["fam"]]), it["cont"])
                members = [(it["fam"], v1) for v1 in it["ids"]]
            else:
                for j, (f, _) in enumerate(it["items"]):
                    header_single(P, ri, it["col"] + j, f)
                members = it["items"]
            for j, (f, v1) in enumerate(members):
                draw_panel(P, ri, it["col"] + j, v1, f, v2map, r2map,
                           params_json)
                n_panels += 1
    assert n_panels == len(v2), (n_panels, len(v2))

    free = [(ri, r["used"]) for ri, r in enumerate(rows)
            if N_COLS - r["used"] >= LEGEND_MIN_CELLS]
    if free:
        ri, used = free[0]
        legend(P, ri, used, N_COLS - used)
    else:
        print("  no row has free cells for the color key: name the colors "
              "in the caption")

    out = os.path.join(HERE, "figures", "fig1_gallery.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P.fig.savefig(out)
    plt.close(P.fig)
    print(f"Wrote {out}: {W:.1f} x {P.H:.1f} pt, {n_panels} panels in "
          f"{len(rows)} rows, {P.too_wide} label(s) too wide")
    return 1 if P.too_wide else 0


if __name__ == "__main__":
    sys.exit(main())
