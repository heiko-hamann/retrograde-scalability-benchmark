"""
fig_susceptibility.py: why laws that agree inside a window can disagree beyond
it (revision 2026-12, Results subsection on heterogeneous interference).

Model (Methods, Eq. laplace):  P(N) = a N^b L_Z(u),  u = (N/K)^d,  with L_Z
the Laplace transform of the susceptibility Z.  All distributions below have
mean E[Z] = 1, so the laws agree to first order in u
(log L_Z(u) = -E[Z] u + Var[Z] u^2 / 2 + O(u^3)) and differ from the second
order on.

  (a)  five susceptibility distributions with mean one
  (b)  the laws they give (b = 1, d = 2, a = K = 1) on a linear scale, with the
       window in which they differ by less than the benchmark's digitization
       error, and the optimum of each law
  (c)  the same laws on log-log axes: the ratio of each law to the law of a
       constant susceptibility, against the noise band
  (d)  the benchmark: on the peak-relative windows where the three library
       laws of this model (constant, exponential and uniform susceptibility)
       fit equally well, the ratio of the largest to the smallest size they
       recommend, by where the window ends relative to the measured optimum

Run with:  python3.11 paper/fig_susceptibility.py
Input:     results/analysis/extrapolation_full_peak.csv, aicc_winners_v2.csv
Output:    paper/figures/fig_susceptibility.pdf (+ .png preview)
           paper/nums_susceptibility.tex (the numbers quoted in the text)
           results/analysis/susceptibility_disagreement.csv (one row per window)
"""

from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import figstyle                                                    # noqa: E402
from config import V2_FROM_V1                                      # noqa: E402
from functions import FUNCTION_MAP                                 # noqa: E402
from fit_all import load_dataset                                   # noqa: E402

FIGDIR = os.path.join(HERE, "figures")
NUMS = os.path.join(HERE, "nums_susceptibility.tex")

# ---------------------------------------------------------------- theory ---
B, D = 1.0, 2.0                    # P = N^b L_Z((N/K)^d), a = K = 1
NOISE = 0.0152                     # amplitude of the jitter test (1.5 %)

C_CONST = figstyle.FUNC_COLOR["gen_hamann"]
C_EXP = figstyle.FUNC_COLOR["double_power"]
C_UNIF = figstyle.FUNC_COLOR["gen_lamb_oseen"]
C_GAMMA = "#7f8fb0"
C_TWO = "#b0413e"


def _unif(u):
    u = np.asarray(u, float)
    with np.errstate(all="ignore"):
        v = -np.expm1(-2.0 * u) / (2.0 * u)
    return np.where(u > 1e-12, v, 1.0)


# name, Laplace transform, variance, colour, line style, label for (a)
DISTS = [
    ("constant", lambda u: np.exp(-u), 0.0, C_CONST, "-",
     "constant"),
    ("uniform", _unif, 1 / 3, C_UNIF, "-",
     "uniform on [0, 2]"),
    ("gamma", lambda u: (1 + 0.5 * u) ** -2, 0.5, C_GAMMA, "-",
     "gamma, var. 1/2"),
    ("exponential", lambda u: 1 / (1 + u), 1.0, C_EXP, "-",
     "exponential"),
    ("twopoint", lambda u: 0.5 * (1 + np.exp(-2 * u)), 1.0, C_TWO, "--",
     "half immune"),
]
LIB_NAME = {"constant": "generalized interference",
            "uniform": "generalized Lamb\u2013Oseen",
            "exponential": "double power law"}


def law(n, lap):
    return n ** B * lap(n ** D)


def theory_numbers():
    """Optima, values at N = 3K and the width of the indistinguishable window."""
    out = {}
    for name, lap, *_ in DISTS:
        r = minimize_scalar(lambda n: -law(n, lap), bounds=(1e-3, 50.0),
                            method="bounded")
        peaked = r.x < 49.0
        out[name] = dict(n_opt=r.x if peaked else np.nan,
                         p_opt=-r.fun if peaked else np.nan,
                         p3=float(law(3.0, lap)))
    n = np.linspace(1e-3, 3.0, 300001)
    M = np.array([law(n, lap) for _, lap, *_ in DISTS])
    spread = M.max(0) / M.min(0) - 1.0
    out["n_window"] = float(n[np.argmax(spread > NOISE)])
    return out


def panel_dists(ax):
    z = np.linspace(0, 4, 400)
    # constant: an arrow at z = 1; two-point: two stems of mass 1/2
    ax.annotate("", xy=(1, 1.55), xytext=(1, 0), arrowprops=dict(
        arrowstyle="-|>", color=C_CONST, lw=1.1, mutation_scale=6))
    ax.plot(z, np.where(z <= 2, 0.5, 0.0), color=C_UNIF, lw=1.1)
    ax.plot(z, 4 * z * np.exp(-2 * z), color=C_GAMMA, lw=1.1)
    ax.plot(z, np.exp(-z), color=C_EXP, lw=1.1)
    for zz in (0.0, 2.0):
        ax.annotate("", xy=(zz + 0.04, 0.85), xytext=(zz + 0.04, 0), arrowprops=dict(
            arrowstyle="-|>", color=C_TWO, lw=0.9, ls="--", mutation_scale=5))
    ax.set_xlim(-0.1, 4)
    ax.set_ylim(0, 1.65)
    ax.set_xlabel("susceptibility $z$ (mean 1)")
    ax.set_ylabel("density")
    for i, (name, _lap, var, col, ls, lab) in enumerate(DISTS):
        ax.text(2.25, 1.55 - i * 0.14, lab, color=col, fontsize=5.0,
                ha="left", va="top")


def panel_curves(ax, T):
    n = np.linspace(0, 3, 800)
    nw = T["n_window"]
    ax.axvspan(0, nw, color=figstyle.WINDOW_BAND, lw=0, zorder=0)
    ax.text(nw / 2, 0.97, "differ by\n< 1.5 %", ha="center", va="top",
            fontsize=5.0, color="#555555", transform=ax.get_xaxis_transform())
    for name, lap, _v, col, ls, _lab in DISTS:
        ax.plot(n, law(n, lap), color=col, lw=1.1, ls=ls)
        no = T[name]["n_opt"]
        if np.isfinite(no):
            ax.plot([no], [T[name]["p_opt"]], "o", ms=3.2, mfc="white",
                    mec=col, mew=0.9, zorder=5)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("size $N/K$")
    ax.set_ylabel("performance $P/(aK^{b})$")


def panel_ratio(ax, T):
    """Relative difference to the law of a constant susceptibility; at low
    load it grows as Var[Z] u^2 / 2, i.e. as N^(2d)."""
    n = np.logspace(-1.3, np.log10(3), 600)
    ref = law(n, DISTS[0][1])
    ax.axhline(NOISE, color="#777777", lw=0.6, ls="--")
    ax.axvspan(n[0], T["n_window"], color=figstyle.WINDOW_BAND, lw=0, zorder=0)
    for name, lap, _v, col, ls, _lab in DISTS[1:]:
        ax.plot(n, np.abs(law(n, lap) / ref - 1.0), color=col, lw=1.1, ls=ls)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(n[0], n[-1])
    ax.set_ylim(1e-5, 1e4)
    ax.set_xlabel("size $N/K$")
    ax.set_ylabel("relative difference to constant $Z$")
    ax.text(n[0] * 1.15, NOISE * 1.6, "jitter amplitude 1.5 %",
            fontsize=5.0, color="#555555", va="bottom")


# ------------------------------------------------------------- benchmark ---
# The three library laws of the model (constant, exponential and uniform
# susceptibility) on the peak-relative windows of the benchmark
# (results/analysis/extrapolation_full_peak.csv, cut at f times the measured
# optimum).  On the windows where the three fit equally well (their training
# AICc within EQ_BAND of each other), how far apart are the sizes they
# recommend?  The recommendation and its status come from
# analysis_regret.decision_from_params, as in every regret statistic of the
# paper; a law still rising at the end of the full curve is counted at the
# largest measured size (status censored_high).
LAWS = ("gen_hamann", "double_power", "gen_lamb_oseen")
EQ_BAND = 2.0
SPLIT = 1.5
DISAGREE_CSV = os.path.join(ROOT, "results", "analysis",
                            "susceptibility_disagreement.csv")


def disagreement_table():
    import pandas as pd
    from analysis_regret import LATENCY_OFFSET, decision_from_params
    from fit_all import prepare_xy
    d = pd.read_csv(os.path.join(ROOT, "results", "analysis",
                                 "extrapolation_full_peak.csv"))
    d = d[d.dataset_id.isin(V2_FROM_V1)]
    # the paper's peak-relative windows are those of the regret analysis
    # (RegPCells): keep only windows that have a regret cell
    rc = pd.read_csv(os.path.join(ROOT, "results", "analysis",
                                  "regret_cells.csv"),
                     usecols=["ladder", "dataset_id", "cut"])
    keep = set(map(tuple, rc[rc.ladder == "P"][["dataset_id", "cut"]]
                   .drop_duplicates().itertuples(index=False)))
    d = d[[(a, b) in keep for a, b in zip(d.dataset_id, d.f)]]
    rows = []
    for (ds, f), g in d.groupby(["dataset_id", "f"]):
        q = g[g.func_name.isin(LAWS)].drop_duplicates("func_name")
        if len(q) < len(LAWS) or not np.isfinite(q.train_aicc).all():
            continue
        x_raw, y_raw = load_dataset(int(ds))
        rec, reg = {}, {}
        for _, r in q.iterrows():
            xf, yf = prepare_xy(x_raw, y_raw, FUNCTION_MAP[r.func_name], int(ds))
            o = np.argsort(xf, kind="mergesort")
            xf, yf = np.asarray(xf, float)[o], np.asarray(yf, float)[o]
            dd = decision_from_params(r.func_name,
                                      np.asarray(eval(r.params), float),  # noqa: S307
                                      xf, yf,
                                      latency_offset=LATENCY_OFFSET.get(int(ds)))
            rec[r.func_name], reg[r.func_name] = dd["x_hat_opt"], dd["regret"]
        aicc = q.set_index("func_name").train_aicc
        xs = np.array([rec[k] for k in LAWS], float)
        rg = np.array([reg[k] for k in LAWS], float)
        rows.append(dict(
            dataset_id=int(ds), v2_id=V2_FROM_V1[int(ds)], f=float(f),
            peak_stratum=q.peak_stratum.iloc[0], n_train=int(q.n_train.iloc[0]),
            aicc_spread=float(aicc.max() - aicc.min()),
            aicc_behind_winner=float(aicc.min() - g.train_aicc.min()),
            rec_ratio=(float(np.nanmax(xs) / np.nanmin(xs))
                       if np.all(xs > 0) else np.nan),
            regret_range=float(np.nanmax(rg) - np.nanmin(rg)),
            **{f"x_hat_{k}": rec[k] for k in LAWS},
            **{f"regret_{k}": reg[k] for k in LAWS}))
    R = pd.DataFrame(rows)
    R.to_csv(DISAGREE_CSV, index=False, float_format="%.6g")
    return R


def panel_benchmark(ax, R):
    E = R[R.aicc_spread < EQ_BAND]
    fs = sorted(E.f.unique())
    rng = np.random.default_rng(0)
    for i, f in enumerate(fs):
        g = E[E.f == f]
        jit = rng.uniform(-0.18, 0.18, len(g))
        before = g.peak_stratum == "before"
        ax.scatter(i + jit[before.values], g.rec_ratio[before], s=7,
                   color="#444444", alpha=0.8, lw=0, zorder=3)
        ax.scatter(i + jit[~before.values], g.rec_ratio[~before], s=7,
                   color="#aaaaaa", alpha=0.8, lw=0, zorder=3)
        med = g.rec_ratio.median()
        ax.plot([i - 0.3, i + 0.3], [med, med], color="#222222", lw=1.0,
                zorder=4)
        ax.text(i, 0.93, f"{int((g.rec_ratio > SPLIT).sum())}/{len(g)}",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=5.0, color="#444444")
    ax.axhline(SPLIT, color="#777777", lw=0.6, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(0.95, 40)
    ax.set_xticks(range(len(fs)))
    ax.set_xticklabels([f"{f:.3g}" for f in fs])
    ax.set_xlim(-0.6, len(fs) - 0.4)
    ax.set_xlabel("window end / measured optimum")
    ax.set_ylabel("largest / smallest recommended size")
    return E


# ------------------------------------------------------------------ main ---
def write_nums(T, Bm):
    def put(k, v):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    lines = ["% GENERATED by paper/fig_susceptibility.py"]
    put("SuscWindowN", f"{T['n_window']:.2f}")
    put("SuscWindowPct", f"{100 * T['n_window'] / T['constant']['n_opt']:.0f}")
    put("SuscOptLo", f"{T['constant']['n_opt']:.2f}")
    put("SuscOptHi", f"{T['exponential']['n_opt']:.2f}")
    put("SuscOptUnif", f"{T['uniform']['n_opt']:.2f}")
    put("SuscOptGamma", f"{T['gamma']['n_opt']:.2f}")
    # AICc wins of the derived laws on the full curves (aicc_winners_v2.csv)
    import pandas as pd
    w = pd.read_csv(os.path.join(ROOT, "results", "analysis",
                                 "aicc_winners_v2.csv")).family
    new = {"gen_lamb_oseen", "gen_planck", "hill_survival", "weibull_survival"}
    model = new | {"gen_hamann", "double_power"}
    put("SuscNewWins", f"{int(w.isin(new).sum())}")
    put("SuscModelWins", f"{int(w.isin(model).sum())}")
    # split by model: one variable (susceptibility) or two (activation, survival)
    act = {"hill_survival", "weibull_survival"}
    put("SuscActWins", f"{int(w.isin(act).sum())}")
    put("SuscOneVarWins", f"{int(w.isin(model - act).sum())}")
    r = T["exponential"]["p3"] / T["constant"]["p3"]
    put("SuscRatioThree", f"{r:.0f}")
    if Bm is not None:
        from scipy.stats import fisher_exact
        R, E = Bm
        split = E.rec_ratio > SPLIT
        bef = E.peak_stratum == "before"
        put("SuscBenchWindows", f"{len(R)}")
        put("SuscBenchCurves", f"{R.dataset_id.nunique()}")
        put("SuscEqN", f"{len(E)}")
        put("SuscEqBeforeN", f"{int(bef.sum())}")
        put("SuscEqBeforeSplit", f"{int((split & bef).sum())}")
        put("SuscEqLaterN", f"{int((~bef).sum())}")
        put("SuscEqLaterSplit", f"{int((split & ~bef).sum())}")
        # how far the best of the three laws is behind the window's AICc
        # winner, and on how many windows all three are close to it
        worst = E.aicc_behind_winner + E.aicc_spread
        put("SuscEqAllNear", f"{int((worst < EQ_BAND).sum())}")
        put("SuscEqBestNear", f"{int((E.aicc_behind_winner < EQ_BAND).sum())}")
        put("SuscEqBehindMed", f"{E.aicc_behind_winner.median():.0f}")
        h = E[E.f == E.f.min()]
        put("SuscHalfF", f"{h.f.iloc[0]:.2g}")
        put("SuscHalfN", f"{len(h)}")
        put("SuscHalfSplit", f"{int((h.rec_ratio > SPLIT).sum())}")
        put("SuscHalfMedRatio", f"{h.rec_ratio.median():.1f}")
        put("SuscHalfRegretSplit", f"{int((h.regret_range > 0.1).sum())}")
        later = E[E.f >= 1.0]
        put("SuscLaterMedRatio", f"{later.rec_ratio.median():.2f}")
        tab = [[int((split & bef).sum()), int((~split & bef).sum())],
               [int((split & ~bef).sum()), int((~split & ~bef).sum())]]
        put("SuscFisherP", f"{fisher_exact(tab, alternative='greater')[1]:.3f}")
    with open(NUMS, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    figstyle.apply()
    T = theory_numbers()
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.3))
    axes = axes.ravel()
    panel_dists(axes[0])
    panel_curves(axes[1], T)
    panel_ratio(axes[2], T)
    R = disagreement_table()
    E = panel_benchmark(axes[3], R)
    Bm = (R, E)
    for ax, letter in zip(axes, "abcd"):
        ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes,
                fontsize=7, fontweight="bold", ha="right", va="bottom")
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.10, top=0.95,
                        wspace=0.32, hspace=0.42)
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "fig_susceptibility.pdf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.savefig(out)
        fig.savefig(out.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    write_nums(T, Bm)
    print("Wrote", out, "and", NUMS)
    for name, *_ in DISTS:
        print(f"  {name:12s} N*={T[name]['n_opt']:.3f}  P(3K)={T[name]['p3']:.4g}")
    print(f"  window (spread < {NOISE:.2%}): N/K < {T['n_window']:.3f}")
    print(open(NUMS).read())


if __name__ == "__main__":
    main()
