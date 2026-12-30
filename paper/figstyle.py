"""
figstyle.py — the paper's shared figure style (spec: paper/main.tex preamble).

One fixed color per function everywhere; HUE = forced large-N class:
  A persistent growth  -> red     #e34948
  B nonzero ceiling    -> yellow  #eda100
  C algebraic decline  -> violet  #4a3aa7
  D exp-family decline -> blue    #2a78d6
  E lognormal decline  -> aqua    #1baf7a
  F local polynomial   -> orange  #eb6834
(validated 28 Aug with the dataviz six-checks script, light + dark mode).
Within a class, sibling functions are fixed lightness steps of the class hue.
Neutrals: data #333333 dots, recessive grids, gray observed-window bands.
"""

import matplotlib as mpl


def _mix(hex_color, other, t):
    """Blend hex_color toward other (hex) by fraction t in sRGB."""
    a = [int(hex_color[i:i+2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i+2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def lighten(c, t=0.30):
    return _mix(c, "#ffffff", t)


def darken(c, t=0.25):
    return _mix(c, "#000000", t)


CLASS_HUE = {
    "A": "#e34948", "B": "#eda100", "C": "#4a3aa7",
    "D": "#2a78d6", "E": "#1baf7a", "F": "#eb6834",
}

FUNC_CLASS = {
    "linear": "A", "power_law": "A", "log_linear": "A", "g": "A",
    "sqrt_affine": "A",
    "amdahl": "B", "mm": "B", "neg_exp": "B", "hill": "B", "logistic": "B",
    "gompertz": "B", "weibull": "B", "richards": "B",
    "hamel": "C", "hayes": "C", "gunther": "C", "double_power": "C",
    "f": "D", "hamann": "D", "gamma_peak": "D", "gumbel": "D", "planck": "D",
    "gen_hamann": "D", "double_gompertz": "D",
    "lognormal_peak": "E",
    "gen_lamb_oseen": "C", "gen_planck": "D",
    "hill_survival": "D", "weibull_survival": "D",
    "broken_power": "C", "floor_double_power": "B",
    "electrolyte": "F", "electrolyte2": "F", "quad_peak": "F",
}

# Fixed per-function colors: class hue for the class's most frequent winner,
# lightness steps for siblings. NEVER reassign between figures.
FUNC_COLOR = {
    # class C (violet): double_power is the base
    "double_power": CLASS_HUE["C"],
    "gunther": lighten(CLASS_HUE["C"], 0.35),
    "hamel": darken(CLASS_HUE["C"], 0.30),
    "hayes": lighten(CLASS_HUE["C"], 0.18),
    # class D (blue): gen_hamann is the base
    "gen_hamann": CLASS_HUE["D"],
    "planck": darken(CLASS_HUE["D"], 0.28),
    "gumbel": lighten(CLASS_HUE["D"], 0.32),
    "gamma_peak": lighten(CLASS_HUE["D"], 0.16),
    "hamann": lighten(CLASS_HUE["D"], 0.16),   # merged alias of gamma_peak
    "f": darken(CLASS_HUE["D"], 0.14),
    "double_gompertz": lighten(CLASS_HUE["D"], 0.45),
    "gen_planck": darken(CLASS_HUE["D"], 0.45),
    "hill_survival": darken(CLASS_HUE["D"], 0.60),
    "weibull_survival": lighten(CLASS_HUE["D"], 0.60),
    "gen_lamb_oseen": darken(CLASS_HUE["C"], 0.50),
    "broken_power": lighten(CLASS_HUE["C"], 0.55),
    # class B (yellow): richards is the base
    "floor_double_power": darken(CLASS_HUE["B"], 0.50),
    "richards": CLASS_HUE["B"],
    "logistic": darken(CLASS_HUE["B"], 0.22),
    "amdahl": lighten(CLASS_HUE["B"], 0.30),
    "mm": lighten(CLASS_HUE["B"], 0.15),
    "neg_exp": darken(CLASS_HUE["B"], 0.35),
    "hill": lighten(CLASS_HUE["B"], 0.45),
    "gompertz": darken(CLASS_HUE["B"], 0.10),
    "weibull": lighten(CLASS_HUE["B"], 0.06),
    # class E (aqua)
    "lognormal_peak": CLASS_HUE["E"],
    # class A (red)
    "sqrt_affine": CLASS_HUE["A"],
    "linear": lighten(CLASS_HUE["A"], 0.30),
    "power_law": darken(CLASS_HUE["A"], 0.22),
    "log_linear": lighten(CLASS_HUE["A"], 0.45),
    "g": darken(CLASS_HUE["A"], 0.38),
    # class F (orange): electrolyte2 is the base
    "electrolyte2": CLASS_HUE["F"],
    "electrolyte": lighten(CLASS_HUE["F"], 0.30),
    "quad_peak": darken(CLASS_HUE["F"], 0.25),
}

# ---------------------------------------------------------------------------
# One naming table for every paper figure.  Keys are FAMILY names (the
# canonical form after functions.MERGED_ALIASES), values the name the reader
# sees.  Convention: sentence case, proper names capitalised.  Fig. 1 imports
# this as DISPLAY, so no figure prints an internal registry name and no two
# figures disagree about what a family is called.
FUNC_DISPLAY = {
    "double_power": "double power", "gen_hamann": "generalized interference",
    "richards": "Richards", "electrolyte2": "extended Kohlrausch",
    "planck": "Planck-form", "gumbel": "Gumbel", "gamma_peak": "gamma peak",
    "gunther": "Gunther (USL)", "hamel": "Lamb\u2013Oseen",
    "logistic": "logistic", "lognormal_peak": "lognormal peak",
    "sqrt_affine": "sqrt-affine",
    "electrolyte": "Kohlrausch", "hayes": "Hayes", "f": "gamma decay",
    "g": "mixed powers", "linear": "linear", "power_law": "power law",
    "mm": "Amdahl", "neg_exp": "exponential saturation",
    "log_linear": "log-linear", "hill": "Hill", "gompertz": "Gompertz",
    "weibull": "Weibull", "quad_peak": "quadratic",
    "double_gompertz": "double Gompertz",
    "gen_lamb_oseen": "generalized Lamb\u2013Oseen",
    "gen_planck": "generalized Planck",
    "hill_survival": "Hill activation \u00d7 survival",
    "weibull_survival": "Weibull activation \u00d7 survival",
    "broken_power": "broken power law",
    "floor_double_power": "constant + double power",
}


def display_name(func_name):
    """The reader-facing name of the FAMILY a registered form belongs to.

    `hamann` and `gamma_peak` are one family, `amdahl` and `mm` another, so a
    figure that selects either alias prints the same name as the overview
    figure and the master table.  Imported lazily so figstyle stays importable
    without the repo root on the path.
    """
    from functions import FUNCTION_MAP, canonical_func_name
    fam = canonical_func_name(func_name)
    return FUNC_DISPLAY.get(fam, FUNCTION_MAP[fam].display_name)


DATA_COLOR = "#333333"
GRID_COLOR = "#d9d9d9"
WINDOW_BAND = "#e8e8e8"      # observed/published-window shading
SINGLES_GRAY = "#95a5a6"

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "#999999",
    "axes.labelsize": 6.5,
    "xtick.labelsize": 5.2,
    "ytick.labelsize": 5.2,
    "xtick.major.size": 1.6,
    "ytick.major.size": 1.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.color": "#777777",
    "ytick.color": "#777777",
    "axes.grid": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,          # embed TrueType -> editable vector text
    "svg.fonttype": "none",
}


def apply():
    mpl.rcParams.update(RC)
