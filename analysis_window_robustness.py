"""
analysis_window_robustness.py — how much of the window result is the scoring
rule, and how uncertain is it?  (8 Nov 2026, fresh-reader review of the paper
plan, round 3: paper_from_video/review.md items 3.1 and 3.2.)

(a) Scoring of censored fits.  A fit still rising at the largest measured x
    of the complete curve is censored and scored there
    (analysis_regret.argmax_of_fit).  For every stratum of the three window
    designs this table gives: n, censored count, the median regret of the
    in-window winner as scored, of the same recommendation capped at the
    largest x in the window (the fitted_capped policy of analysis_regret), of
    the best observed size in the window, and the winner's median regret split
    into censored and uncensored fits.  The median over curves of the
    within-curve medians is given beside the pooled median where a curve has
    several windows in a stratum.

(c) An observable split.  Censoring is defined on the complete curve, which
    the window holder has not measured.  The same table therefore splits the
    winner's regret by whether its fitted optimum x_hat lies inside the
    window (x_hat <= largest x in the window) or beyond it, which can be
    read off the window alone.  On the window ladder the producer also
    checks the observable form of the rule, "the fitted curve has its
    maximum inside the window" (evaluated on the window only), against the
    x_hat split and counts the agreements.

(d) Three-way split and the alternative.  Fits are classed inside /
    beyond-uncensored (peak beyond the window but inside the complete
    measured range) / beyond-censored (still rising at the end of the
    measured range).  For inside and beyond-uncensored fits the producer
    counts, per window, whether the fit or the best observed size lost less.

(e) Fixed horizon.  The beyond losses depend on how far each published
    curve extends.  The recommendation is therefore also scored capped at
    HORIZON times the largest x in the window (on the measured curve,
    clipped to its range by policy_regret).

(b) Uncertainty of the window-ladder contrast (Fig. 3, the 18 paired curves
    of window_ladder.paired_summary, one window per curve and stratum).
    Per-curve paired differences before − just_past and before − well_past:
    number of curves whose regret fell, rose or tied (|d| <= TIE_TOL), exact
    two-sided sign test on the non-tied curves, and a bootstrap over curves
    (N_BOOT resamples, seed BOOT_SEED) of the median paired difference and of
    each stratum median, 95 % percentile intervals.

(f) Cap sensitivity (8 Nov 2026, paper_from_video/review.md round 9, item
    9.1; author decision Q-S4-14).  A fit still rising beyond the window
    recommends whatever bound the score allows, so its regret is the regret
    of that bound.  The recommendation min(x_hat, F x largest x in the
    window) is scored for F in CAP_FACTORS (1 = fitted_capped, 2 = HORIZON,
    inf = the full-curve score; x_hat is searched up to the complete curve's
    last point, so no score ever goes past the measured data).  Per design x
    stratum x F: median regret of the fit and of the best observed size in
    the window, medians by fit class, how many recommendations the cap sets
    and on how many windows the curve's end binds before the cap does, and a
    per-curve paired comparison fit vs best observed size (per-curve medians
    over windows; curves where the fit lost less / more / tied; exact sign
    test; bootstrap over curves of the median paired difference).  The
    standard (fixed-fraction) ladder is the one design whose windows do not
    use the measured optimum.

(g) Peak-capable selection (21 Dec 2026, exploratory; chosen after all other
    window results were known).  On the windows ending before the optimum the
    selection is repeated without the forms of NEVER_PEAK, which have no
    interior maximum for any parameters, so the lowest AICc among the forms
    that CAN peak decides.  Selection rule, search limits and scoring are
    those of the paper (select_winner, build_winners, regret_at).  Per design
    x cap factor: median regret of both selections and of the window best,
    and paired per-curve counts.  check_never_peak() tests the set on every
    stored window fit.

Inputs:  results/analysis/window_ladder_summary.csv   (window ladder)
         results/analysis/window_ladder_per_dataset.csv, regret_cells.csv (g)
         results/analysis/regret_winners.csv          (ladders S and P, linear P_true)
         the stored curves (load_dataset / prepare_xy), for the window-ladder
         capped and observed-best scores.  No fitting.
Outputs: results/analysis/window_robustness.csv   one row per design x stratum
         results/analysis/window_cap_sensitivity.csv  one row per design x
                                                  stratum x cap factor (f)
         results/analysis/window_peak_capable.csv  one row per design x cap (g)
         results/analysis/window_robustness.json  numbers for corpus_v2 (Rob*)

Run with:  python3.11 analysis_window_robustness.py
"""

from __future__ import annotations

import functools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from config import RESULTS_DIR
from fit_all import load_dataset, prepare_xy
from functions import FUNCTION_MAP
from analysis_regret import (policy_regret, curve_for, build_winners,
                             LATENCY_OFFSET, RANKABLE)
from window_ladder import STRATA, observed_best, paired_summary, select_winner

A = os.path.join(RESULTS_DIR, "analysis")
N_BOOT = 10_000
BOOT_SEED = 0
TIE_TOL = 1e-9
HORIZON = 2.0
CAP_FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0, np.inf)
CAP_TAG = {1.0: "One", 1.5: "OneHalf", 2.0: "Two", 3.0: "Three", 4.0: "Four",
           np.inf: "Full"}
# factors whose full detail goes to the macros (the rest: medians and counts)
CAP_DETAIL = (2.0, np.inf)
LARGE_LOSS = 0.10    # share of peak performance, for the RobWin*LargeLossN counts
# Forms without an interior maximum for any admissible parameters (section g).
# "g" (mixed powers) is not here: a sqrt(x) + b x + c peaks for a > 0 > b.
NEVER_PEAK = ("linear", "power_law", "log_linear", "amdahl", "mm", "neg_exp",
              "hill", "logistic", "gompertz", "weibull", "richards",
              "double_gompertz")


@functools.lru_cache(maxsize=None)
def _curve(ds_id: int, func_name: str):
    x_raw, y_raw = load_dataset(ds_id)
    x, y = prepare_xy(x_raw, y_raw, FUNCTION_MAP[func_name], ds_id)
    o = np.argsort(x, kind="mergesort")
    return np.asarray(x, float)[o], np.asarray(y, float)[o]


def capped_regret(ds_id: int, x_cut: float, func_name: str, x_hat: float,
                  status: str, factor: float = 1.0) -> float:
    """Regret of min(x_hat, factor x largest x in the window) on the curve
    the winning form saw.  factor = 1 is the fitted_capped policy of
    analysis_regret; factor = HORIZON is the fixed-horizon score."""
    if status not in RANKABLE or not np.isfinite(x_hat):
        return np.nan
    x, y = _curve(ds_id, func_name)
    tr = x <= x_cut
    if not tr.any():
        return np.nan
    x_lt = float(x[tr].max())
    return policy_regret(min(float(x_hat), factor * x_lt), x, y,
                         latency_offset=LATENCY_OFFSET.get(ds_id))


def fitted_max_inside(ds_id: int, x_cut: float, func_name: str,
                      params) -> bool:
    """The observable rule: does the fitted curve, evaluated on the window
    only, reach its maximum before the window's last point?"""
    x, _ = _curve(ds_id, func_name)
    xw = x[x <= x_cut]
    g = np.linspace(xw.min(), xw.max(), 2001)
    with np.errstate(all="ignore"):
        v = np.asarray(FUNCTION_MAP[func_name].func(g, *params), float)
    v = np.where(np.isfinite(v), v, -np.inf)
    return bool(np.argmax(v) < len(g) - 1 - 20)


def classify(inside, status) -> np.ndarray:
    inside = np.asarray(inside, bool)
    cens = np.asarray(status) == "censored_high"
    return np.where(inside, "inside",
                    np.where(cens, "beyond_cens", "beyond_uncens"))


def _med(s) -> float:
    s = pd.Series(s, dtype=float).dropna()
    return float(s.median()) if len(s) else np.nan


def stratum_rows(design: str, df: pd.DataFrame, curve_col: str) -> list[dict]:
    """df has columns stratum, regret, status, capped, obs, inside and
    curve_col."""
    rows = []
    for s in STRATA_ORDER[design]:
        g = df[df.stratum == s]
        if g.empty:
            continue
        cen = g.status == "censored_high"
        per_curve = g.groupby(curve_col).regret.median()
        rows.append(dict(
            design=design, stratum=s, n_windows=int(len(g)),
            n_curves=int(g[curve_col].nunique()),
            n_censored=int(cen.sum()),
            median_winner=_med(g.regret),
            median_winner_curve_medians=_med(per_curve),
            median_capped=_med(g.capped),
            median_observed_best=_med(g.obs),
            median_winner_censored=_med(g.regret[cen]),
            median_winner_uncensored=_med(g.regret[~cen]),
            n_inside=int(g.inside.sum()),
            median_winner_inside=_med(g.regret[g.inside]),
            n_beyond=int((~g.inside).sum()),
            median_winner_beyond=_med(g.regret[~g.inside]),
            n_beyond_uncens=int((g.cls == "beyond_uncens").sum()),
            median_beyond_uncens=_med(g.regret[g.cls == "beyond_uncens"]),
            n_beyond_cens=int((g.cls == "beyond_cens").sum()),
            median_beyond_cens=_med(g.regret[g.cls == "beyond_cens"]),
            inside_fit_better=int(((g.cls == "inside") & (g.regret < g.obs - TIE_TOL)).sum()),
            inside_obs_better=int(((g.cls == "inside") & (g.obs < g.regret - TIE_TOL)).sum()),
            inside_tie=int(((g.cls == "inside") & ((g.regret - g.obs).abs() <= TIE_TOL)).sum()),
            bu_fit_better=int(((g.cls == "beyond_uncens") & (g.regret < g.obs - TIE_TOL)).sum()),
            bu_obs_better=int(((g.cls == "beyond_uncens") & (g.obs < g.regret - TIE_TOL)).sum()),
            median_horizon=_med(g.horizon),
            median_horizon_beyond_cens=_med(g.horizon[g.cls == "beyond_cens"]),
            capped_lower_than_obs=int((g.capped < g.obs - TIE_TOL).sum()),
            obs_lower_than_capped=int((g.obs < g.capped - TIE_TOL).sum()),
        ))
    return rows


STRATA_ORDER = {"window_ladder": list(STRATA),
                "peak_relative": ["before", "at", "past"],
                "standard": ["before", "at", "past"]}


def window_ladder_frame() -> pd.DataFrame:
    S = paired_summary(pd.read_csv(os.path.join(A, "window_ladder_summary.csv")))
    PD = pd.read_csv(os.path.join(A, "window_ladder_per_dataset.csv"))
    cap, obs, hor, rule = [], [], [], []
    for r in S.itertuples():
        args = (int(r.dataset_id), float(r.x_cut), r.winner,
                float(r.x_hat_opt), r.status)
        cap.append(capped_regret(*args))
        hor.append(capped_regret(*args, factor=HORIZON))
        obs.append(observed_best(int(r.dataset_id), float(r.x_cut), r.winner)[1])
        pr = PD[(PD.dataset_id == r.dataset_id) & np.isclose(PD.x_cut, r.x_cut)
                & (PD.func_name == r.winner)]
        rule.append(fitted_max_inside(int(r.dataset_id), float(r.x_cut), r.winner,
                                      np.asarray(eval(pr.params.iloc[0]), float))  # noqa: S307
                    if len(pr) else np.nan)
    inside = S.x_hat_opt.to_numpy(float) <= S.x_cut.to_numpy(float) + TIE_TOL
    geo = [_geometry(_curve(int(r.dataset_id), r.winner), float(r.x_cut))
           for r in S.itertuples()]
    S = S.assign(capped=cap, obs=obs, horizon=hor, inside=inside,
                 rule_inside=rule, cls=classify(inside, S.status),
                 ref=[("WL", int(r.dataset_id), r.winner) for r in S.itertuples()],
                 x_hat=S.x_hat_opt.to_numpy(float),
                 x_lt=[g[0] for g in geo], x_end=[g[1] for g in geo],
                 lat=[LATENCY_OFFSET.get(int(d)) for d in S.dataset_id])
    return S


def _geometry(xy, x_cut: float) -> tuple[float, float]:
    """(largest x in the window, last x of the complete curve)."""
    x = xy[0]
    tr = x <= x_cut + TIE_TOL
    return (float(x[tr].max()) if tr.any() else np.nan, float(x.max()))


def _xy(ref):
    kind, key, func = ref
    return _curve(key, func) if kind == "WL" else curve_for(kind, key, func)


def regret_at(ref, x_hat, x_lt, status, factor, lat) -> float:
    """Regret of min(x_hat, factor x x_lt); factor = inf is the score as
    stored (x_hat searched up to the complete curve's last point)."""
    if status not in RANKABLE or not np.isfinite(x_hat) or not np.isfinite(x_lt):
        return np.nan
    # a DataFrame column turns a missing offset (None) into nan, which
    # policy_regret would take for a latency curve
    lat = None if lat is None or not np.isfinite(lat) else float(lat)
    x, y = _xy(ref)
    return policy_regret(min(float(x_hat), factor * float(x_lt)), x, y,
                         latency_offset=lat)


def cap_rows(design: str, df: pd.DataFrame, curve_col: str, rng) -> list[dict]:
    """Section (f): one row per stratum x cap factor."""
    rows = []
    for s in STRATA_ORDER[design]:
        g = df[df.stratum == s]
        if g.empty:
            continue
        for f in CAP_FACTORS:
            fit = np.array([regret_at(r.ref, r.x_hat, r.x_lt, r.status, f, r.lat)
                            for r in g.itertuples()], float)
            h = g.assign(fit=fit)
            beyond = (h.cls != "inside").to_numpy()
            set_by_cap = beyond & (h.x_hat.to_numpy(float)
                                   > f * h.x_lt.to_numpy(float) + TIE_TOL)
            end_binds = beyond & (f * h.x_lt.to_numpy(float)
                                  >= h.x_end.to_numpy(float) - TIE_TOL)
            per = h.groupby(curve_col)[["fit", "obs"]].median().dropna()
            d = (per.fit - per.obs).to_numpy(float)
            fit_b = int((d < -TIE_TOL).sum())
            obs_b = int((d > TIE_TOL).sum())
            p = (binomtest(fit_b, fit_b + obs_b, 0.5).pvalue
                 if fit_b + obs_b else np.nan)
            if len(d):
                idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
                bd = np.median(d[idx], axis=1)
                lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))
            else:
                lo = hi = np.nan
            rows.append(dict(
                design=design, stratum=s, cap=CAP_TAG[f], factor=f,
                n_windows=int(len(h)), n_curves=int(len(per)),
                median_fit=_med(h.fit), median_obs=_med(h.obs),
                median_fit_inside=_med(h.fit[h.cls == "inside"]),
                median_fit_beyond_uncens=_med(h.fit[h.cls == "beyond_uncens"]),
                median_fit_beyond_cens=_med(h.fit[h.cls == "beyond_cens"]),
                n_set_by_cap=int(set_by_cap.sum()),
                n_curve_end_binds=int(end_binds.sum()),
                curves_fit_better=fit_b, curves_obs_better=obs_b,
                curves_tie=int(len(d) - fit_b - obs_b), sign_p=float(p),
                median_diff=float(np.median(d)) if len(d) else np.nan,
                median_diff_lo=lo, median_diff_hi=hi))
    return rows


def ladder_frame(ladder: str, W: pd.DataFrame | None = None) -> pd.DataFrame:
    if W is None:
        W = pd.read_csv(os.path.join(A, "regret_winners.csv"))
    W = W[(W.ladder == ladder) & (W.interp == "linear")]
    inside = (W.winner_x_hat_opt.to_numpy(float)
              <= W.largest_tested_x.to_numpy(float) + TIE_TOL)
    hor = []
    for r in W.itertuples():
        if r.winner_status not in RANKABLE or not np.isfinite(r.winner_x_hat_opt):
            hor.append(np.nan)
            continue
        x, y = curve_for(ladder, int(r.key), r.inwindow_winner)
        hor.append(policy_regret(min(float(r.winner_x_hat_opt),
                                     HORIZON * float(r.largest_tested_x)), x, y,
                                 latency_offset=LATENCY_OFFSET.get(int(r.dataset_id))))
    refs = [(ladder, int(r.key), r.inwindow_winner) for r in W.itertuples()]
    return pd.DataFrame(dict(
        dataset_id=W.dataset_id.to_numpy(), stratum=W.peak_stratum.to_numpy(),
        regret=W.winner_regret.to_numpy(), status=W.winner_status.to_numpy(),
        capped=W.fitted_capped_regret.to_numpy(),
        obs=W.observed_best_regret.to_numpy(),
        horizon=hor, inside=inside, cls=classify(inside, W.winner_status),
        ref=refs, x_hat=W.winner_x_hat_opt.to_numpy(float),
        x_lt=W.largest_tested_x.to_numpy(float),
        x_end=[float(_xy(rf)[0].max()) for rf in refs],
        lat=[LATENCY_OFFSET.get(int(d)) for d in W.dataset_id]))


def check_never_peak(PD: pd.DataFrame) -> int:
    """Every stored window fit of a NEVER_PEAK form must be monotone over the
    complete measured range, and every other form must reach an interior
    maximum on at least one window.  Returns the number of fits checked."""
    n = 0
    seen = set()
    for r in PD.itertuples():
        x, _ = _curve(int(r.dataset_id), r.func_name)
        g = np.linspace(x.min(), x.max(), 501)
        with np.errstate(all="ignore"):
            v = np.asarray(FUNCTION_MAP[r.func_name].func(
                g, *np.asarray(eval(r.params), float)), float)  # noqa: S307
        v = v[np.isfinite(v)]
        if len(v) < 3:
            continue
        tol = 1e-9 * max(np.ptp(v), np.abs(v).max(), 1e-300)
        top = float(v.max())
        peaks = top - v[0] > tol and top - v[-1] > tol
        if r.func_name in NEVER_PEAK:
            if peaks:
                raise SystemExit(f"{r.func_name} peaks on dataset {r.dataset_id}")
            n += 1
        elif peaks:
            seen.add(r.func_name)
    missing = set(FUNCTION_MAP) - set(NEVER_PEAK) - seen
    if missing:
        raise SystemExit(f"never seen to peak, check NEVER_PEAK: {missing}")
    return n


def peak_capable_frames(WL: pd.DataFrame, LP: pd.DataFrame):
    """[(design, curve column, frame of all forms, frame of peak-capable
    forms)] on the windows ending before the optimum, rows aligned."""
    PD = pd.read_csv(os.path.join(A, "window_ladder_per_dataset.csv"))
    n_checked = check_never_peak(PD)
    a = WL[WL.stratum == "before"].reset_index(drop=True)
    rows = []
    for r in a.itertuples():
        t = PD[(PD.dataset_id == r.dataset_id) & (PD.stratum == "before")
               & np.isclose(PD.x_cut, r.x_cut)
               & ~PD.func_name.isin(NEVER_PEAK)]
        t = t.sort_values(["train_aicc", "func_name"], kind="mergesort")
        w = select_winner(t)
        rows.append(dict(x_hat=float(w.x_hat_opt), status=w.status,
                         ref=("WL", int(r.dataset_id), w.func_name)))
    b = a.assign(**{k: [q[k] for q in rows] for k in ("x_hat", "status", "ref")})

    cells = pd.read_csv(os.path.join(A, "regret_cells.csv"))
    cells = cells[(cells.ladder == "P") & (cells.interp == "linear")]
    key = ["dataset_id", "cut"]
    # the same reconstruction on all forms must return the stored winners
    full = pd.read_csv(os.path.join(A, "regret_winners.csv"))
    full = full[(full.ladder == "P") & (full.interp == "linear")]
    redo = build_winners(cells).merge(full, on=key, suffixes=("", "_s"))
    if len(redo) != len(full) or (redo.inwindow_winner != redo.inwindow_winner_s).any():
        raise SystemExit("build_winners does not reproduce regret_winners.csv")
    W = build_winners(cells[~cells.func_name.isin(NEVER_PEAK)])
    W = full[key].merge(W, on=key, how="left", validate="one_to_one")
    pc = ladder_frame("P", W)
    keep = (LP.stratum == "before").to_numpy()
    if not (pc.dataset_id.to_numpy() == LP.dataset_id.to_numpy()).all():
        raise SystemExit("peak-relative windows are not aligned")
    return n_checked, [
        ("window_ladder", "v2_id", a, b),
        ("peak_relative", "dataset_id", LP[keep].reset_index(drop=True),
         pc[keep].reset_index(drop=True))]


def peak_capable_rows(frames) -> list[dict]:
    """Section (g): one row per design x cap factor."""
    def counts(d):
        lo, hi = int((d < -TIE_TOL).sum()), int((d > TIE_TOL).sum())
        p = binomtest(lo, lo + hi, 0.5).pvalue if lo + hi else np.nan
        return lo, hi, int(len(d) - lo - hi), float(p)

    rows = []
    for design, cc, a, b in frames:
        cens = a.status == "censored_high"
        mono = np.array([r[2] in NEVER_PEAK for r in a.ref])
        for f in CAP_FACTORS:
            ra, rb = (np.array([regret_at(r.ref, r.x_hat, r.x_lt, r.status, f, r.lat)
                                for r in q.itertuples()], float) for q in (a, b))
            per = (pd.DataFrame({cc: a[cc], "all": ra, "pc": rb, "obs": a.obs})
                   .groupby(cc).median().dropna())
            lo, hi, tie, p = counts(per["pc"] - per["all"])
            olo, ohi, otie, op = counts(per["pc"] - per["obs"])
            rows.append(dict(
                design=design, cap=CAP_TAG[f], factor=f, n_windows=len(a),
                n_curves=len(per), n_rising_all=int(cens.sum()),
                n_rising_all_never_peak=int((cens & mono).sum()),
                n_rising_pc=int((b.status == "censored_high").sum()),
                median_all=_med(ra), median_pc=_med(rb), median_obs=_med(a.obs),
                curves_pc_better=lo, curves_pc_worse=hi, curves_tie=tie, sign_p=p,
                curves_pc_better_than_obs=olo, curves_pc_worse_than_obs=ohi,
                curves_tie_obs=otie, sign_p_obs=op))
    return rows


def paired_contrast(S: pd.DataFrame, a: str, b: str, rng) -> dict:
    """before (a) vs a later stratum (b) on the paired curves."""
    P = (S.pivot_table(index="v2_id", columns="stratum", values="regret")
         [[a, b]].dropna())
    d = (P[a] - P[b]).to_numpy(float)
    fell = int((d > TIE_TOL).sum())
    rose = int((d < -TIE_TOL).sum())
    tie = int(len(d) - fell - rose)
    p = binomtest(fell, fell + rose, 0.5).pvalue if fell + rose else np.nan
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_diff = np.median(d[idx], axis=1)
    boot_a = np.median(P[a].to_numpy(float)[idx], axis=1)
    boot_b = np.median(P[b].to_numpy(float)[idx], axis=1)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(n=n, fell=fell, rose=rose, tie=tie, sign_p=float(p),
                median_diff=float(np.median(d)), median_diff_ci=q(boot_diff),
                median_a=float(np.median(P[a])), median_a_ci=q(boot_a),
                median_b=float(np.median(P[b])), median_b_ci=q(boot_b))


def main():
    rng = np.random.default_rng(BOOT_SEED)
    WL = window_ladder_frame()
    LP, LS = ladder_frame("P"), ladder_frame("S")
    rows = (stratum_rows("window_ladder", WL, "v2_id")
            + stratum_rows("peak_relative", LP, "dataset_id")
            + stratum_rows("standard", LS, "dataset_id"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(A, "window_robustness.csv"), index=False)

    jp = paired_contrast(WL, "before", "just_past", rng)
    wp = paired_contrast(WL, "before", "well_past", rng)

    # (f) cap sensitivity, with a check that F = 1, HORIZON and inf reproduce
    # the stored capped, horizon and as-scored regrets window by window
    frames = (("window_ladder", WL, "v2_id"), ("peak_relative", LP, "dataset_id"),
              ("standard", LS, "dataset_id"))
    C = pd.DataFrame([r for d, df, cc in frames for r in cap_rows(d, df, cc, rng)])
    C.to_csv(os.path.join(A, "window_cap_sensitivity.csv"), index=False)
    check = {}
    for d, df, _ in frames:
        for f, col in ((1.0, "capped"), (HORIZON, "horizon"), (np.inf, "regret")):
            v = np.array([regret_at(r.ref, r.x_hat, r.x_lt, r.status, f, r.lat)
                          for r in df.itertuples()], float)
            ref = df[col].to_numpy(float)
            ok = np.isfinite(v) & np.isfinite(ref)
            check[f"{d}:{CAP_TAG[f]}"] = dict(
                max_abs_diff=float(np.max(np.abs(v[ok] - ref[ok]))) if ok.any() else 0.0,
                n_compared=int(ok.sum()),
                n_nan_mismatch=int((np.isfinite(v) != np.isfinite(ref)).sum()))
    # guard: the cap score must reproduce the stored scores (it caught a
    # latency offset read as nan instead of None, 8 Nov 2026); 1e-3 allows
    # for x_hat stored with limited precision (largest seen: 6e-5)
    bad = {k: v for k, v in check.items()
           if v["n_nan_mismatch"] or v["max_abs_diff"] > 1e-3}
    if bad:
        raise SystemExit(f"cap score does not reproduce the stored scores: {bad}")

    n_checked, pcf = peak_capable_frames(WL, LP)
    G = pd.DataFrame(peak_capable_rows(pcf))
    G.to_csv(os.path.join(A, "window_peak_capable.csv"), index=False)

    def row(design, s):
        r = T[(T.design == design) & (T.stratum == s)]
        return r.iloc[0] if len(r) else None

    M = {}
    tag = {"window_ladder": "Win", "peak_relative": "P", "standard": "S"}
    stag = {"before": "Before", "just_past": "JustPast", "well_past": "WellPast",
            "at": "At", "past": "Past"}
    for design in STRATA_ORDER:
        for s in STRATA_ORDER[design]:
            r = row(design, s)
            if r is None:
                continue
            k = f"Rob{tag[design]}{stag[s]}"
            M[f"{k}Capped"] = [r.median_capped, ".3f"]
            M[f"{k}Obs"] = [r.median_observed_best, ".3f"]
            M[f"{k}Cens"] = [r.median_winner_censored, ".3f"]
            M[f"{k}Uncens"] = [r.median_winner_uncensored, ".3f"]
            M[f"{k}CensN"] = [int(r.n_censored), None]
            M[f"{k}N"] = [int(r.n_windows), None]
            M[f"{k}CurveMed"] = [r.median_winner_curve_medians, ".3f"]
            M[f"{k}InsideN"] = [int(r.n_inside), None]
            M[f"{k}Inside"] = [r.median_winner_inside, ".3f"]
            M[f"{k}BeyondN"] = [int(r.n_beyond), None]
            M[f"{k}Beyond"] = [r.median_winner_beyond, ".3f"]
            M[f"{k}BUN"] = [int(r.n_beyond_uncens), None]
            M[f"{k}BU"] = [r.median_beyond_uncens, ".3f"]
            M[f"{k}BCN"] = [int(r.n_beyond_cens), None]
            M[f"{k}BC"] = [r.median_beyond_cens, ".3f"]
            M[f"{k}InsideFitBetter"] = [int(r.inside_fit_better), None]
            M[f"{k}InsideObsBetter"] = [int(r.inside_obs_better), None]
            M[f"{k}InsideTie"] = [int(r.inside_tie), None]
            M[f"{k}BUFitBetter"] = [int(r.bu_fit_better), None]
            M[f"{k}BUObsBetter"] = [int(r.bu_obs_better), None]
            M[f"{k}Horizon"] = [r.median_horizon, ".3f"]
            M[f"{k}HorizonBC"] = [r.median_horizon_beyond_cens, ".3f"]
            M[f"{k}CapBelowObs"] = [int(r.capped_lower_than_obs), None]
            M[f"{k}ObsBelowCap"] = [int(r.obs_lower_than_capped), None]
    for c, k in ((jp, "JP"), (wp, "WP")):
        M[f"RobPair{k}N"] = [c["n"], None]
        M[f"RobPair{k}Fell"] = [c["fell"], None]
        M[f"RobPair{k}Rose"] = [c["rose"], None]
        M[f"RobPair{k}Tie"] = [c["tie"], None]
        M[f"RobPair{k}SignP"] = [c["sign_p"], ".3f"]
        M[f"RobPair{k}Diff"] = [c["median_diff"], ".3f"]
        M[f"RobPair{k}DiffLo"] = [c["median_diff_ci"][0], ".3f"]
        M[f"RobPair{k}DiffHi"] = [c["median_diff_ci"][1], ".3f"]
    M["RobWinBeforeCILo"] = [jp["median_a_ci"][0], ".3f"]
    M["RobWinBeforeCIHi"] = [jp["median_a_ci"][1], ".3f"]
    M["RobWinJustPastCILo"] = [jp["median_b_ci"][0], ".3f"]
    M["RobWinJustPastCIHi"] = [jp["median_b_ci"][1], ".3f"]
    M["RobWinWellPastCILo"] = [wp["median_b_ci"][0], ".3f"]
    M["RobWinWellPastCIHi"] = [wp["median_b_ci"][1], ".3f"]
    # counts of paired curves with a large loss: the medians of 17 curves hang
    # on one curve, because the losses fall into two groups (29 Dec 2026)
    M["RobLargeLossPct"] = [round(100 * LARGE_LOSS), None]
    for s in STRATA_ORDER["window_ladder"]:
        M[f"RobWin{stag[s]}LargeLossN"] = [
            int((WL.regret[WL.stratum == s] > LARGE_LOSS).sum()), None]
    M["RobBootN"] = [N_BOOT, None]
    M["RobHorizonFactor"] = [HORIZON, "g"]
    ok = WL.rule_inside.notna()
    M["RobWinRuleN"] = [int(ok.sum()), None]
    M["RobWinRuleAgree"] = [int((WL.rule_inside[ok].astype(bool)
                                 == WL.inside[ok]).sum()), None]
    ins = T[["n_inside", "inside_fit_better", "inside_obs_better", "inside_tie"]].sum()
    M["RobAllInsideN"] = [int(ins.n_inside), None]
    M["RobAllInsideFitBetter"] = [int(ins.inside_fit_better), None]
    M["RobAllInsideObsBetter"] = [int(ins.inside_obs_better), None]
    M["RobAllInsideTie"] = [int(ins.inside_tie), None]

    for r in C.itertuples():
        k = f"Rob{tag[r.design]}{stag[r.stratum]}Cap{r.cap}"
        M[f"{k}Fit"] = [r.median_fit, ".3f"]
        M[f"{k}BC"] = [r.median_fit_beyond_cens, ".3f"]
        M[f"{k}CurvesFitBetter"] = [int(r.curves_fit_better), None]
        M[f"{k}CurvesObsBetter"] = [int(r.curves_obs_better), None]
        M[f"{k}CurvesTie"] = [int(r.curves_tie), None]
        if r.factor in CAP_DETAIL:
            M[f"{k}CurvesN"] = [int(r.n_curves), None]
            M[f"{k}Inside"] = [r.median_fit_inside, ".3f"]
            M[f"{k}BU"] = [r.median_fit_beyond_uncens, ".3f"]
            M[f"{k}SetByCap"] = [int(r.n_set_by_cap), None]
            M[f"{k}EndBinds"] = [int(r.n_curve_end_binds), None]
            M[f"{k}SignP"] = [r.sign_p, ".3f"]
            M[f"{k}Diff"] = [r.median_diff, ".3f"]
            M[f"{k}DiffLo"] = [r.median_diff_lo, ".3f"]
            M[f"{k}DiffHi"] = [r.median_diff_hi, ".3f"]

    M["PkcNeverPeakN"] = [len(NEVER_PEAK), None]
    for r in G.itertuples():
        k = f"Pkc{tag[r.design]}"
        if r.factor == CAP_FACTORS[0]:
            M[f"{k}RisingNeverPeak"] = [r.n_rising_all_never_peak, None]
            M[f"{k}Rising"] = [r.n_rising_pc, None]
        k += f"Cap{r.cap}"
        M[f"{k}Fit"] = [r.median_pc, ".3f"]
        M[f"{k}Better"] = [r.curves_pc_better, None]
        M[f"{k}Worse"] = [r.curves_pc_worse, None]
        M[f"{k}Tie"] = [r.curves_tie, None]
        M[f"{k}SignP"] = [r.sign_p, ".3f"]
        M[f"{k}ObsBetter"] = [r.curves_pc_worse_than_obs, None]
        M[f"{k}ObsN"] = [r.n_curves, None]
        M[f"{k}ObsSignP"] = [r.sign_p_obs, ".3f"]

    out = dict(n_boot=N_BOOT, seed=BOOT_SEED, tie_tol=TIE_TOL,
               paired_before_just_past=jp, paired_before_well_past=wp,
               cap_factors=[float(f) for f in CAP_FACTORS],
               cap_reproduces_stored=check, macros=M)
    with open(os.path.join(A, "window_robustness.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    for name, c in (("before vs just_past", jp), ("before vs well_past", wp)):
        print(f"\n{name}: n={c['n']}  fell {c['fell']}  rose {c['rose']}  "
              f"tie {c['tie']}  sign p={c['sign_p']:.4f}")
        print(f"  median paired difference {c['median_diff']:.3f} "
              f"[{c['median_diff_ci'][0]:.3f}, {c['median_diff_ci'][1]:.3f}]")
        print(f"  medians {c['median_a']:.3f} [{c['median_a_ci'][0]:.3f}, "
              f"{c['median_a_ci'][1]:.3f}]  vs  {c['median_b']:.3f} "
              f"[{c['median_b_ci'][0]:.3f}, {c['median_b_ci'][1]:.3f}]")
    print("\n(f) cap sensitivity: median regret fit vs best observed size; "
          "curves where the fit lost less / more / tied")
    cols = ["design", "stratum", "cap", "n_windows", "n_curves", "median_fit",
            "median_obs", "median_fit_inside", "median_fit_beyond_uncens",
            "median_fit_beyond_cens", "n_set_by_cap", "n_curve_end_binds",
            "curves_fit_better", "curves_obs_better", "curves_tie", "sign_p",
            "median_diff", "median_diff_lo", "median_diff_hi"]
    print(C[cols].round(3).to_string(index=False))
    print(f"\n(g) peak-capable selection ({len(NEVER_PEAK)} forms removed; "
          f"{n_checked} stored fits of them checked monotone)")
    print(G.round(3).to_string(index=False))
    print("\ncheck, cap score vs stored score (max |diff|, n, nan mismatches):")
    for k, v in check.items():
        print(f"  {k:24s} {v['max_abs_diff']:.2e}  n={v['n_compared']}  "
              f"nan-mismatch={v['n_nan_mismatch']}")
    print("\nWrote results/analysis/window_robustness.{csv,json}, "
          "window_cap_sensitivity.csv, window_peak_capable.csv")


if __name__ == "__main__":
    main()
