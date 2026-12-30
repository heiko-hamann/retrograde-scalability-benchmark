"""
fig_readme_laws.py — the function library as a picture, for the public
repository's README (a visual companion of Supplementary Table S2, not a
figure of the paper).

One panel per law, grouped by large-N class (D runs over two rows; its second
row is shared with E and F), in the order of the table.  Each panel draws the law itself, with typical
parameter values chosen by hand to show its characteristic shape (listed in
SHAPE below); no data and no fits.  The formula is the table's.

Run:     python3.11 paper/fig_readme_laws.py [--out assets/function_library.png]
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import asymptotics as AS                                # noqa: E402
import figstyle                                         # noqa: E402
from functions import FUNCTION_MAP                      # noqa: E402

# the order of Supplementary Table S2 (paper/build_catalogue.py ORDER)
ROWS = [
    [("A", ["linear", "power_law", "log_linear", "g", "sqrt_affine"])],
    [("B", ["amdahl", "mm", "neg_exp", "hill", "logistic", "gompertz",
            "weibull", "richards"])],
    [("B", ["floor_double_power"]),
     ("C", ["hamel", "hayes", "gunther", "double_power", "gen_lamb_oseen",
            "broken_power"])],
    [("D", ["f", "hamann", "gamma_peak", "gumbel", "planck", "gen_hamann",
            "double_gompertz", "gen_planck"])],
    [("D", ["hill_survival", "weibull_survival"]),
     ("E", ["lognormal_peak"]), ("F", ["electrolyte", "electrolyte2", "quad_peak"])],
]
# typical parameters (by the names in functions.py), drawn on 0 < x <= X_MAX
X_MAX = 12.0
SHAPE = {
    "linear": dict(lam=0.3),
    "power_law": dict(a=1.0, b=0.5),
    "log_linear": dict(a=1.0, b=1.5),
    "g": dict(a8=1.2, b8=0.25, c8=0.0),
    "sqrt_affine": dict(a=0.0, b=1.0, c=0.3, d=1.0),
    "amdahl": dict(sigma=1.0, alpha=0.25),
    "mm": dict(a=1.0, b=1.5),
    "neg_exp": dict(a=1.0, b=0.4),
    "hill": dict(a=1.0, b=3.0, n=3.0),
    "logistic": dict(L=1.0, k=1.5, x0=4.0),
    "gompertz": dict(a=1.0, b=6.0, c=0.7),
    "weibull": dict(a=1.0, b=3.0, c=2.5),
    "richards": dict(L=1.0, k=1.2, x0=2.5, nu=3.0),
    "hamel": dict(a3=0.3, b3=1.0),
    "hayes": dict(a6=4.0, b6=1.0),
    "gunther": dict(a1=0.1, b1=0.05, c1=1.0),
    "double_power": dict(a=1.0, b=1.5, K=3.0, c=3.0),
    "floor_double_power": dict(y0=0.4, a=1.0, b=2.0, K=3.0, c=4.5),
    "broken_power": dict(A=1.0, x0=4.0, p=1.0, q=1.0),
    "gen_lamb_oseen": dict(a=1.0, b=1.2, K=3.5, d=2.4),
    "f": dict(a7=1.0, b7=0.5),
    "hamann": dict(a2=1.0, b2=1.5, c2=-0.6),
    "gamma_peak": dict(a=1.0, b=3.0, c=0.9),
    "gumbel": dict(beta=1.2, mu=3.0, c9=1.0),
    "planck": dict(a=1.0, b=3.0, c=1.0),
    "gen_hamann": dict(a=1.0, b=2.0, c=-0.3, d=1.5),
    "double_gompertz": dict(a=1.0, b=-0.05, c=0.3),
    "gen_planck": dict(a=1.0, b=1.0, K=3.5, d=1.3),
    "hill_survival": dict(C=1.0, b=2.5, K=2.0, d=3.0, L=8.0),
    "weibull_survival": dict(C=1.0, b=1.5, K=1.5, d=1.5, L=6.0),
    "lognormal_peak": dict(a=1.0, mu=float(np.log(2.0)), sigma=0.7),
    "electrolyte": dict(a4=1.0, b4=0.4),
    "electrolyte2": dict(a5=1.0, b5=0.2, c5=0.05),
    "quad_peak": dict(a=0.0, b=1.0, c=-0.12),
}
# formulas set inline where the table's version stacks a fraction
INLINE = {"lognormal_peak": r"a\,\exp(-(\ln x-\mu)^{2}/2\sigma^{2})",
          # left and right of the break x_0 (for p, q > 0)
          "broken_power": r"A(x/x_0)^{p}\ \mathrm{or}\ A(x/x_0)^{-q}"}
NCOL = 8
INK, MUTED = "#333333", "#888888"


def mathtext(tex: str) -> str:
    """The table's LaTeX formula in matplotlib's mathtext subset."""
    for a, b in ((r"\!", ""), (r"\big(", "("), (r"\big)", ")"), (r"\tfrac", r"\frac")):
        tex = tex.replace(a, b)
    return f"${tex}$"


def main(out):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans"})
    missing = {fn for row in ROWS for _, ns in row for fn in ns} ^ set(FUNCTION_MAP)
    assert not missing, f"ROWS and the registry differ: {missing}"
    fig = plt.figure(figsize=(13, 8.6))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(len(ROWS), NCOL, wspace=0.16, hspace=1.0,
                          left=0.02, right=0.98, top=0.85, bottom=0.06)
    for ri, groups in enumerate(ROWS):
        col = 0
        seen = {c for g in ROWS[:ri] for c, _ in g}
        for cls, names in groups:
            hue = figstyle.CLASS_HUE[cls]
            first = fig.add_subplot(gs[ri, col])
            pos = first.get_position()
            first.remove()
            fig.text(pos.x0, pos.y1 + 0.036, f"{cls}  " + ("(continued)" if cls in seen else AS.CLASS_NAMES[cls]),
                     ha="left", va="bottom", fontsize=11, fontweight="bold", color=hue)
            for fn in names:
                draw(fig.add_subplot(gs[ri, col]), fn, hue)
                col += 1
            if cls == "D" and len(groups) > 1:
                col += 1      # room for the long title before class E
    fig.text(0.02, 0.975, f"The {len(FUNCTION_MAP)} laws of the function library",
             ha="left", va="top", fontsize=14, color=INK)
    fig.text(0.02, 0.945,
             "Grouped by what each law does at large size (its class). "
             "Each panel draws the law with typical parameters; gray line: zero.",
             ha="left", va="top", fontsize=9.5, color=MUTED)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    print(f"Wrote {out}")


def draw(ax, fn, hue):
    func = FUNCTION_MAP[fn]
    color = figstyle.FUNC_COLOR.get(fn, hue)
    ax.set_facecolor(figstyle.lighten(hue, 0.93))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(func.display_name.partition(" (= ")[0], loc="left", fontsize=9.5,
                 color=figstyle.darken(color, 0.15), pad=3)
    x = np.linspace(X_MAX / 400, X_MAX, 400)
    with np.errstate(all="ignore"):
        y = func.func(x, *[SHAPE[fn][n] for n in func.param_names])
    y = np.where(np.isfinite(y), y, np.nan)
    top = float(np.nanmax(y))
    lo = min(0.0, float(np.nanmin(y)))
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=1)
    ax.plot(x, y, color=color, lw=2.2, zorder=3, solid_capstyle="round")
    span = top - lo
    ax.set_ylim(max(lo, -0.6 * top) - 0.08 * span, top + 0.12 * span)
    ax.set_xlim(0, X_MAX)
    tex = INLINE.get(fn, AS.ASYMPTOTICS[fn].formula_tex)
    ax.text(0.0, -0.08, mathtext(tex), transform=ax.transAxes, ha="left",
            va="top", fontsize=8.5 if len(tex) < 30 else 7.2, color=INK)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "function_library.png"))
    main(ap.parse_args().out)
