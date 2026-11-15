"""
analysis_regret.py — decision regret as the practitioner's loss
(docs/PLAN_REGRET_ANALYSIS.md Phase 2).

R2 (paper §2.3) scores the CURVE: the in-window AICc winner's tail nRMSE is a
median 2.35x the best achievable.  A practitioner scores the DECISION: which
scale to run at.  Regret scores the decision and depends on the fitted curve
only through the location of its maximum, so the two scores can disagree in
both directions — a fit biased everywhere in the tail whose argmax is right
has negligible regret; a fit with small tail error whose argmax sits just past
a collapse loses most of the performance.

Definitions (fixed in the plan before any of this was run):

    x_hat_opt = argmax over the FULL measured x-range of the fit made on the
                TRAINING WINDOW only (dense grid + bounded refinement)
    x_opt     = argmax over the measured points (no smoothing, no fit), with
                repeated measurements at one x averaged first (audit C5)
    P_true    = interpolation of the measured (x, y) points, replicates
                averaged (linear; PCHIP as the pre-registered sensitivity)
    regret    = 1 - P_true(x_hat_opt) / P_true(x_opt)
    delta     = x_hat_opt / x_opt        (reported as log2; >1 = over-scaling)

Cell status is exactly one of ok / censored_high / censored_low / flat /
nonfinite.  Censored cells are COUNTED, never dropped: a model that puts its
maximum at the edge of the measured range is making a decision error of its
own kind.  `regret_at_boundary` records what a practitioner loses by stopping
at the largest measured scale, which is a lower bound on the loss of a
censored_high recommendation if the curve keeps declining.

Three ladders, reported separately and never pooled:

    S      the standard 60/70/80%-of-x-range cuts (extrapolation_full.csv).
           The peak is already inside the window on 29 of 32 datasets, so this
           asks: given the peak has been observed, does the selected model
           still send you to the right scale?
    P      the peak-relative ladder (extrapolation_full_peak.csv): cuts at
           f * x_peak, f in {0.5, 0.67, 0.83, 1.0, 1.25}.  f <= 1 is the
           stratum where the decision genuinely requires extrapolation.
    LMAPF  sims/lmapf/truncation_ladder_fits.csv — the same peak-relative
           design on replicate-mean ground truth (no digitisation error).

Outputs (results/analysis/):
    regret_cells.csv    — one row per (ladder, dataset, cut, function, interp)
    regret_winners.csv  — one row per (ladder, dataset, cut, interp): the
                          in-window AICc winner against the best achievable
                          regret over the library
    regret_report.txt   — the five pre-registered hypotheses H1-H5, censoring
                          counts, the per-dataset table and the interpolation
                          sensitivity

Usage:  python3.11 analysis_regret.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from metrics import perm_pvalue
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from config import (RESULTS_DIR, DATASET_LABELS, DATASET_Y_TRANSFORM,
                    RANDOM_SEED, CORPUS_V2_SET, dataset_objective)
from scipy.stats import wilcoxon as _wilcoxon
from functions import FUNCTION_MAP
from fit_all import load_dataset, prepare_xy, clean_dataset
from functions import canonical_func_name
from analysis_extrapolation import (peak_stratum, PEAK_STRATA, replicate_means,
                                    empirical_optimum)

ANALYSIS_DIR = os.path.join(RESULTS_DIR, "analysis")
LMAPF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "sims", "lmapf")

N_GRID = 2000          # dense grid for the argmax search (plan §1)
FLAT_TOL = 0.01        # "flat": fit varies by < 1% of the measured y-range
EDGE_TOL = 1e-9        # relative tolerance for "the argmax is at the boundary"
PLATEAU_TOL = 1e-9     # fit at xmax within this fraction of its range of the
                       # maximum: still at its maximum there (censored_high)
DEAD_BAND = 0.05       # +/-5% on delta before a recommendation counts as wrong
WITHIN = 0.05          # H5: "within 0.05 of the best achievable regret"
N_PERM = 1000          # H3 permutation test
INTERPS = ("linear", "pchip")

# ds04 is stored as 1200 - latency (config.DATASET_Y_TRANSFORM).  A ratio of
# stored values depends on the arbitrary 1200, so for a MIN-objective curve the
# performance is the RECIPROCAL of the raw quantity and regret is scored on the
# raw scale: 1 - lat(x*)/lat(x_hat) (review 2026-09-05 item 11c).  The stored-
# scale value is kept beside it as `regret_stored_scale`.
LATENCY_OFFSET = {4: 1200.0}
# matched log-distance shape contrast (H3b): the curve is read at x* 2^d and
# x* / 2^d, both inside the measured range
SHAPE_OCTAVES = (0.5, 1.0)
# operational baselines scored beside the fitted winner (H6)
POLICIES = ("observed_best", "largest_tested", "fitted_capped")


# ---------------------------------------------------------------------------
# Curve access
# ---------------------------------------------------------------------------

_CURVE_CACHE: dict = {}
_LMAPF_CACHE: dict = {}
LMAPF_MAP_IDS = {"empty-32-32": 201, "random-32-32-10": 202,
                 "random-32-32-20": 203, "Paris_1_256_small": 204,
                 "warehouse_small": 205, "sortation_small": 206}


def _lmapf_curves() -> dict:
    """map name -> (x, y) from the densified LMAPF grid (replicate means)."""
    if _LMAPF_CACHE:
        return _LMAPF_CACHE
    df = pd.read_csv(os.path.join(LMAPF_DIR, "lmapf_dense.csv"))
    for name, g in df.groupby("map"):
        g = g.sort_values("num_robots")
        x = g.num_robots.to_numpy(dtype=float)
        y = g.throughput_mean.to_numpy(dtype=float)
        _LMAPF_CACHE[name] = clean_dataset(x, y, ds_id=LMAPF_MAP_IDS[name])
    return _LMAPF_CACHE


def curve_for(ladder: str, key, func_name: str):
    """(x, y) exactly as the fit saw them — same prepare_xy filtering.

    Plan §7: x_opt must be computed on the points the fit saw, not on the
    load_dataset output, or regret is scored against a different curve.
    """
    ck = (ladder, key, func_name)
    if ck in _CURVE_CACHE:
        return _CURVE_CACHE[ck]
    func = FUNCTION_MAP[func_name]
    if ladder == "LMAPF":
        x_raw, y_raw = _lmapf_curves()[key]
        ds_id = LMAPF_MAP_IDS[key]
    else:
        x_raw, y_raw = load_dataset(int(key))
        ds_id = int(key)
    xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
    order = np.argsort(xf)
    _CURVE_CACHE[ck] = (xf[order], yf[order])
    return _CURVE_CACHE[ck]


def _interpolator(x, y, kind):
    """P_true on the measured points, repeated x averaged for both kinds
    (audit 2026-09-22 C5; before, linear interpolated the raw replicates)."""
    xu, yu = replicate_means(x, y)
    if len(xu) < 2:
        return lambda q: np.full(np.shape(q), float(np.mean(y)))
    if kind == "linear":
        return lambda q: np.interp(q, xu, yu)
    p = PchipInterpolator(xu, yu, extrapolate=False)
    return lambda q: np.asarray(p(np.clip(q, xu[0], xu[-1])), dtype=float)


def _grid(xmin: float, xmax: float) -> np.ndarray:
    """Dense search grid: log-spaced when x spans decades, else linear."""
    if xmin > 0 and xmax / xmin > 10.0:
        return np.geomspace(xmin, xmax, N_GRID)
    return np.linspace(xmin, xmax, N_GRID)


# ---------------------------------------------------------------------------
# The decision a fit implies
# ---------------------------------------------------------------------------

def argmax_of_fit(func_name: str, params, xmin: float, xmax: float,
                  y_range: float) -> dict:
    """Locate the maximum of one fitted curve over [xmin, xmax].

    Returns dict(x_hat_opt, status, n_local_maxima, fit_range).
    """
    func = FUNCTION_MAP[func_name]
    g = _grid(xmin, xmax)
    with np.errstate(all="ignore"):
        v = np.asarray(func.func(g, *params), dtype=float)
    finite = np.isfinite(v)
    if finite.sum() < 2:
        return {"x_hat_opt": np.nan, "status": "nonfinite",
                "n_local_maxima": 0, "fit_range": np.nan}
    vf = np.where(finite, v, -np.inf)
    fit_range = float(np.nanmax(v[finite]) - np.nanmin(v[finite]))

    # local maxima of the sampled fit (plan §7: log them; sums of exponentials
    # can carry two)
    inner = vf[1:-1]
    n_loc = int(np.sum((inner > vf[:-2]) & (inner > vf[2:])))

    if fit_range < FLAT_TOL * y_range:
        return {"x_hat_opt": np.nan, "status": "flat",
                "n_local_maxima": n_loc, "fit_range": fit_range}

    i = int(np.argmax(vf))
    x_hat = float(g[i])
    # bounded refinement inside the winning bracket
    lo = g[max(i - 1, 0)]
    hi = g[min(i + 1, len(g) - 1)]
    if hi > lo:
        try:
            with np.errstate(all="ignore"):
                r = minimize_scalar(
                    lambda q: -float(np.asarray(func.func(np.array([q]),
                                                          *params))[0]),
                    bounds=(lo, hi), method="bounded")
            if r.success and np.isfinite(r.x) and np.isfinite(r.fun) \
                    and -r.fun >= vf[i]:
                x_hat = float(r.x)
        except Exception:
            pass

    # A saturating fit (logistic, richards, neg_exp, ...) reaches its float64
    # plateau before xmax, and np.argmax then returns the FIRST plateau point,
    # an "optimum" set by machine precision rather than by the fit.  A fit
    # still at its maximum (to PLATEAU_TOL of its range) at the last finite
    # grid point is censored at the upper boundary (audit 2026-09-22 A2).
    last = int(np.flatnonzero(finite)[-1])
    at_plateau = (last == len(g) - 1
                  and vf[last] >= vf[i] - PLATEAU_TOL * fit_range)

    if x_hat >= xmax * (1 - EDGE_TOL) or i == len(g) - 1 or at_plateau:
        status = "censored_high"
        x_hat = float(xmax)
    elif x_hat <= xmin * (1 + EDGE_TOL) or i == 0:
        status = "censored_low"
        x_hat = float(xmin)
    else:
        status = "ok"
    return {"x_hat_opt": x_hat, "status": status,
            "n_local_maxima": n_loc, "fit_range": fit_range}


def decision_from_params(func_name, params, x, y, interp="linear",
                         latency_offset=None) -> dict:
    """All decision-level quantities for one fit against one measured curve.

    Separated from the ladder plumbing so other analyses (the digitization-noise
    sweep, the seed-sensitivity rerun, the weighted-selection comparison) score
    the recommended scale exactly the way the ladders do.
    """
    xmin, xmax = float(x.min()), float(x.max())
    y_range = float(y.max() - y.min()) or 1.0
    x_opt, p_at_opt = empirical_optimum(x, y)

    a = argmax_of_fit(func_name, params, xmin, xmax, y_range)
    P = _interpolator(x, y, interp)
    p_boundary = float(np.asarray(P(xmax)))
    out = {
        "interp": interp,
        "x_opt": x_opt, "x_min": xmin, "x_max": xmax,
        "p_true_at_opt": p_at_opt,
        "x_hat_opt": a["x_hat_opt"], "status": a["status"],
        "n_local_maxima": a["n_local_maxima"], "fit_range": a["fit_range"],
        "p_true_at_hat": np.nan, "regret": np.nan,
        "regret_at_boundary": (1.0 - p_boundary / p_at_opt
                               if p_at_opt != 0 else np.nan),
        "log2_delta": np.nan, "sign": "",
        "regret_latency_scale": np.nan,
    }
    if a["status"] in ("ok", "censored_high", "censored_low"):
        p_hat = float(np.asarray(P(a["x_hat_opt"])))
        out["p_true_at_hat"] = p_hat
        out["regret"] = (1.0 - p_hat / p_at_opt) if p_at_opt != 0 else np.nan
        if x_opt > 0 and a["x_hat_opt"] > 0:
            d = a["x_hat_opt"] / x_opt
            out["log2_delta"] = float(np.log2(d))
            out["sign"] = ("over" if d > 1 + DEAD_BAND else
                           "under" if d < 1 / (1 + DEAD_BAND) else "exact")
        # latency-scale equivalent where y is a stored inversion (ds04)
        if latency_offset is not None:
            lat_opt, lat_hat = latency_offset - p_at_opt, latency_offset - p_hat
            if lat_hat > 0:
                out["regret_latency_scale"] = 1.0 - lat_opt / lat_hat
    if latency_offset is not None:
        # min-objective curve: the raw-scale value IS the regret; the stored
        # scale is kept for reference only
        out["regret_stored_scale"] = out["regret"]
        out["regret"] = out["regret_latency_scale"]
        lat_opt, lat_b = latency_offset - p_at_opt, latency_offset - p_boundary
        out["regret_at_boundary"] = (1.0 - lat_opt / lat_b) if lat_b > 0 else np.nan
    return out


def policy_regret(x_rec, x, y, interp="linear", latency_offset=None) -> float:
    """Regret of recommending scale x_rec on the measured curve (x, y), with
    the same P_true and the same min-objective handling as the fitted
    decision.  nan if x_rec is not finite."""
    if x_rec is None or not np.isfinite(x_rec):
        return np.nan
    P = _interpolator(x, y, interp)
    p_opt = empirical_optimum(x, y)[1]
    p_rec = float(np.asarray(P(float(np.clip(x_rec, x.min(), x.max())))))
    if latency_offset is not None:
        lat_opt, lat_rec = latency_offset - p_opt, latency_offset - p_rec
        return (1.0 - lat_opt / lat_rec) if lat_rec > 0 else np.nan
    return (1.0 - p_rec / p_opt) if p_opt != 0 else np.nan


def regret_of_cell(ladder, key, func_name, params, interp) -> dict:
    """decision_from_params on the curve the fit actually saw."""
    x, y = curve_for(ladder, key, func_name)
    off = (LATENCY_OFFSET.get(int(key))
           if ladder != "LMAPF" and str(key).isdigit() else None)
    return decision_from_params(func_name, params, x, y, interp,
                                latency_offset=off)


# ---------------------------------------------------------------------------
# Cell table
# ---------------------------------------------------------------------------

def _orientation_ok(ds_id: int, y: np.ndarray) -> tuple[bool, str]:
    """y must be a declared PERFORMANCE measure whose direction is known
    (config.DATASET_OBJECTIVE, review 2026-09-05 item 11c), with a positive
    maximum so the ratio is defined.  LMAPF ladder curves (ds_id = -1) are
    throughputs, larger is better."""
    if not np.isfinite(y).all():
        return False, "non-finite y"
    if float(np.max(y)) <= 0:
        return False, "max(y) <= 0 — ratio undefined"
    if ds_id > 0:
        obj = dataset_objective(ds_id)
        if not obj.get("performance", True):
            return False, f"not a performance measure ({obj.get('perspective', '')})"
        if obj.get("direction") == "min":
            if ds_id not in DATASET_Y_TRANSFORM or ds_id not in LATENCY_OFFSET:
                return False, "min-objective but no registered inversion"
    return True, ""


def _load_ladders() -> pd.DataFrame:
    """Every fitted cell from the three ladders in one frame."""
    frames = []
    s_path = os.path.join(ANALYSIS_DIR, "extrapolation_full.csv")
    s = pd.read_csv(s_path)
    if "params" not in s.columns:
        raise SystemExit(f"{s_path} has no `params` column — re-run "
                         f"analysis_extrapolation.py (plan Phase 1.1)")
    s = s[s.dataset_id.isin(CORPUS_V2_SET)].copy()
    s["ladder"] = "S"
    s["key"] = s.dataset_id.astype(str)
    s["cut"] = s["cut"].astype(float)
    frames.append(s)

    p_path = os.path.join(ANALYSIS_DIR, "extrapolation_full_peak.csv")
    if os.path.exists(p_path):
        p = pd.read_csv(p_path)
        p["ladder"] = "P"
        p["key"] = p.dataset_id.astype(str)
        p["cut"] = p["f"].astype(float)
        frames.append(p)
    else:
        print(f"  WARN {p_path} missing — Ladder P skipped")

    l_path = os.path.join(LMAPF_DIR, "truncation_ladder_fits.csv")
    if os.path.exists(l_path):
        m = pd.read_csv(l_path)
        m["ladder"] = "LMAPF"
        m["key"] = m["map"]
        m["cut"] = m["n_cut"].astype(float)
        m["dataset_label"] = m["map"]
        frames.append(m)
    else:
        print(f"  WARN {l_path} missing — LMAPF ladder skipped")

    keep = ["ladder", "key", "dataset_id", "dataset_label", "func_name", "cut",
            "f", "n_train", "n_test", "k", "train_aicc", "fit_class", "horizon",
            "func_class", "tail_nrmse", "x_peak", "peak_frac", "extrap_ratio",
            "extrap_distance", "peak_stratum", "x_train_max", "seed_source",
            "params"]
    out = []
    for fr in frames:
        for c in keep:
            if c not in fr.columns:
                fr[c] = np.nan
        out.append(fr[keep])
    return pd.concat(out, ignore_index=True)


def build_cells() -> pd.DataFrame:
    src = _load_ladders()
    skipped = {}
    rows = []
    for (ladder, key), g in src.groupby(["ladder", "key"], sort=False):
        # orientation / positivity gate, once per curve
        fn0 = g.func_name.iloc[0]
        x0, y0 = curve_for(ladder, key if ladder == "LMAPF" else int(key), fn0)
        ds_id = -1 if ladder == "LMAPF" else int(key)
        ok, why = _orientation_ok(ds_id, y0)
        if not ok:
            skipped[(ladder, key)] = why
            print(f"  SKIP {ladder}/{key}: {why}")
            continue
        for _, r in g.iterrows():
            try:
                params = json.loads(r["params"])
            except Exception:
                continue
            if not params or not all(np.isfinite(params)):
                continue
            k2 = key if ladder == "LMAPF" else int(key)
            for interp in INTERPS:
                res = regret_of_cell(ladder, k2, r.func_name, params, interp)
                rows.append({
                    "ladder": ladder, "key": key,
                    "dataset_id": r.dataset_id,
                    "dataset_label": r.dataset_label,
                    "func_name": r.func_name, "cut": r["cut"],
                    "n_train": r.n_train, "n_test": r.n_test, "k": r.k,
                    "train_aicc": r.train_aicc,
                    "fit_class": r.fit_class, "func_class": r.func_class,
                    "tail_nrmse": r.tail_nrmse,
                    "x_peak": r.x_peak, "peak_frac": r.peak_frac,
                    "extrap_ratio": (r.extrap_ratio
                                     if np.isfinite(r.extrap_ratio)
                                     else r.extrap_distance),
                    "peak_stratum": (r.peak_stratum
                                     if isinstance(r.peak_stratum, str) else ""),
                    "seed_source": (r.seed_source
                                    if isinstance(r.seed_source, str) else ""),
                    **res,
                })
    df = pd.DataFrame(rows)
    if skipped:
        print(f"  {len(skipped)} curve(s) skipped by the orientation gate")
    build_cells.skipped = {f"{k[0]}:{k[1]}": v for k, v in skipped.items()}
    return df


# ---------------------------------------------------------------------------
# Winner table
# ---------------------------------------------------------------------------

RANKABLE = ("ok", "censored_high", "censored_low")


def build_winners(cells: pd.DataFrame) -> pd.DataFrame:
    """In-window AICc winner vs best achievable regret, per (ladder, ds, cut).

    The candidate set is the one used by analysis_extrapolation._inwindow_table:
    functions with a finite training AICc that produced a finite tail
    prediction, at least three of them.  On Ladder S this reproduces the
    IWCells count exactly.
    """
    rows = []
    d = cells[cells.train_aicc.notna() & np.isfinite(cells.train_aicc)]
    for (ladder, key, cut, interp), g in d.groupby(
            ["ladder", "key", "cut", "interp"], sort=False):
        # The AICc winner is chosen over every fit the window admits, exactly
        # as the ladders do — including one whose tail prediction is
        # non-finite, which is the worst outcome and not a missing value.
        # Ranks and the candidate count use the finite-tail fits, so ladder S
        # reproduces extrapolation_inwindow.csv cell for cell.
        fin = g[g.tail_nrmse.notna()]
        if len(fin) < 3:
            continue
        # Same declared rule as analysis_extrapolation._inwindow_table: the
        # RAW winner is the minimum training AICc over every fitted form
        # (ties alphabetical — no test outcome enters); if its prediction is
        # undefined on the requested horizon the raw selector failed and the
        # declared fallback (next AICc among horizon-finite forms) is scored.
        g = g.sort_values(["train_aicc", "func_name"], kind="mergesort")
        fin = fin.sort_values(["train_aicc", "func_name"], kind="mergesort")
        raw = g.iloc[0]
        raw_defined = bool(pd.notna(raw.tail_nrmse))
        win = raw if raw_defined else fin.iloc[0]
        # Candidate set for every comparison with the best form (audit
        # 2026-09-22 C6, author decision 8 Nov 2026), the same as the
        # tail-error oracle of analysis_extrapolation._inwindow_table: forms
        # with a finite tail forecast, one registration per merged family
        # (the one with the lower training AICc, chosen without any test
        # outcome).  Until 8 Nov the regret oracle also admitted forms whose
        # forecast is undefined and both names of a merged family.
        fin = fin[~fin.func_name.map(canonical_func_name).duplicated()]
        rk = fin[fin.status.isin(RANKABLE) & fin.regret.notna()]
        # operational baselines on the same curve and the same P_true (H6)
        ck = key if ladder == "LMAPF" else int(key)
        xc, yc = curve_for(ladder, ck, win.func_name)
        n_tr = int(win.n_train)
        x_tr, y_tr = xc[:n_tr], yc[:n_tr]
        lat = LATENCY_OFFSET.get(int(win.dataset_id)) if ladder != "LMAPF" else None
        x_ob = empirical_optimum(x_tr, y_tr)[0] if n_tr else np.nan
        x_pk = empirical_optimum(xc, yc)[0]
        x_lt = float(x_tr[-1]) if n_tr else np.nan
        x_cap = (min(float(win.x_hat_opt), x_lt)
                 if win.status in RANKABLE and np.isfinite(win.x_hat_opt) else np.nan)
        base = {
            "observed_best_x": x_ob,
            "observed_best_regret": policy_regret(x_ob, xc, yc, interp, lat),
            "largest_tested_x": x_lt,
            "largest_tested_regret": policy_regret(x_lt, xc, yc, interp, lat),
            "fitted_capped_x": x_cap,
            "fitted_capped_regret": policy_regret(x_cap, xc, yc, interp, lat),
            "peak_in_training": bool(np.max(x_tr) >= x_pk) if n_tr else None,
            # the declared three-way label from the actual training support
            # (review 2026-09-05b item 2): before / at / past the optimum,
            # where the optimum is the smallest x attaining max y
            "peak_stratum": peak_stratum(x_tr, x_pk) if n_tr else "",
        }
        best = rk.loc[rk.regret.idxmin()] if len(rk) else None
        nrmse_rank = (int(fin.tail_nrmse.rank(method="min").loc[win.name])
                      if win.name in fin.index else -1)
        regret_rank = (int(rk.regret.rank(method="min").loc[win.name])
                       if win.name in rk.index else -1)
        best_regret = float(best.regret) if best is not None else np.nan
        wr = float(win.regret) if np.isfinite(win.regret) else np.nan
        rows.append({
            "ladder": ladder, "key": key, "interp": interp,
            "dataset_id": win.dataset_id, "dataset_label": win.dataset_label,
            "cut": cut, "n_train": win.n_train, "n_test": win.n_test,
            "raw_winner": raw.func_name, "raw_defined": raw_defined,
            "fallback_used": not raw_defined,
            "inwindow_winner": win.func_name,
            "winner_k": win.k, "winner_fit_class": win.fit_class,
            "winner_status": win.status,
            "winner_tail_nrmse": win.tail_nrmse,
            "winner_regret": wr,
            "winner_regret_at_boundary": win.regret_at_boundary,
            "winner_log2_delta": win.log2_delta, "winner_sign": win.sign,
            "winner_x_hat_opt": win.x_hat_opt, "x_opt": win.x_opt,
            "winner_n_local_maxima": win.n_local_maxima,
            "best_regret_func": (best.func_name if best is not None else ""),
            "best_regret": best_regret,
            "best_regret_status": (best.status if best is not None else ""),
            "median_regret": float(rk.regret.median()) if len(rk) else np.nan,
            "excess_regret": (wr - best_regret
                              if np.isfinite(wr) and np.isfinite(best_regret)
                              else np.nan),
            "ratio_to_best": (wr / best_regret
                              if np.isfinite(wr) and np.isfinite(best_regret)
                              and best_regret > 1e-6 else np.nan),
            "winner_is_best_regret": bool(
                np.isfinite(wr) and np.isfinite(best_regret)
                and wr <= best_regret + 1e-12),
            "winner_within_five": bool(
                np.isfinite(wr) and np.isfinite(best_regret)
                and wr <= best_regret + WITHIN),
            "winner_nrmse_rank": nrmse_rank,
            "winner_regret_rank": regret_rank,
            "n_ranked": int(len(fin)),
            "n_ranked_regret": int(len(rk)),
            "n_censored_high": int((g.status == "censored_high").sum()),
            "n_censored_low": int((g.status == "censored_low").sum()),
            "n_flat": int((g.status == "flat").sum()),
            **base,
        })
    return pd.DataFrame(rows)


def shape_contrast(win: pd.DataFrame, shapes: dict) -> dict:
    """H3b — matched log-distance shape contrast, one paired value per system.

    For each ladder-S dataset the measured curve is read at x* 2^d (over-scaled)
    and x* / 2^d (under-scaled) for d in SHAPE_OCTAVES, both inside the measured
    range, on the same P_true as the regret.  contrast = regret_over -
    regret_under, averaged over the available d, ONE number per system.  The
    systems are the independent units: Wilcoxon signed-rank across datasets
    and a cluster bootstrap (resampling datasets) for the median contrast.
    Nothing here uses a fitted model — it is a property of the curve shapes
    in the corpus (review 2026-09-05 item 8).
    """
    rows = []
    seen = set()
    for _, r in win[win.ladder == "S"].iterrows():
        ds = int(r.dataset_id)
        if ds in seen:
            continue
        seen.add(ds)
        x, y = curve_for("S", ds, r.inwindow_winner)
        lat = LATENCY_OFFSET.get(ds)
        x_opt = empirical_optimum(x, y)[0]
        vals, used, per_d = [], [], {}
        for d in SHAPE_OCTAVES:
            xo, xu = x_opt * 2 ** d, x_opt / 2 ** d
            if xo > x.max() or xu < x.min():
                continue
            ro = policy_regret(xo, x, y, "linear", lat)
            ru = policy_regret(xu, x, y, "linear", lat)
            if np.isfinite(ro) and np.isfinite(ru):
                vals.append(ro - ru)
                used.append(d)
                per_d[d] = float(ro - ru)
        if vals:
            rows.append({"dataset_id": ds, "dataset_label": r.dataset_label,
                         "curve_shape": shapes.get(ds, "?"),
                         "n_octaves": len(used), "contrast": float(np.mean(vals)),
                         **{f"contrast_d{d:g}": per_d.get(d, np.nan)
                            for d in SHAPE_OCTAVES}})
    df = pd.DataFrame(rows)
    out = {"n_systems": int(len(df)), "per_dataset": rows}
    for label, sub in (("retro", df[df.curve_shape == "R"]), ("all", df)):
        c = sub.contrast.to_numpy(float) if len(sub) else np.array([])
        res = {"n": int(len(c))}
        if len(c) >= 5:
            res["median_contrast"] = float(np.median(c))
            res["n_over_costlier"] = int((c > 0).sum())
            res["n_under_costlier"] = int((c < 0).sum())
            try:
                res["p_signed_rank"] = float(_wilcoxon(c)[1])
            except Exception:
                res["p_signed_rank"] = float("nan")
            # exact two-sided sign test: insensitive to the size of the
            # differences, so a few large contrasts cannot carry it (review
            # 2026-09-05b item 6)
            res["p_sign_test"] = _sign_test_p(c)
            # eligibility and the result at each distance separately: the
            # half-octave and one-octave readings need both sides measured,
            # and not every curve offers both
            res["by_octave"] = {}
            for d in SHAPE_OCTAVES:
                col = f"contrast_d{d:g}"
                cd = (sub[col].dropna().to_numpy(float)
                      if col in sub.columns else np.array([]))
                rec_d = {"n_eligible": int(len(cd))}
                if len(cd) >= 5:
                    rec_d.update({
                        "median_contrast": float(np.median(cd)),
                        "n_over_costlier": int((cd > 0).sum()),
                        "n_under_costlier": int((cd < 0).sum()),
                        "p_sign_test": _sign_test_p(cd)})
                    try:
                        rec_d["p_signed_rank"] = float(_wilcoxon(cd)[1])
                    except Exception:
                        rec_d["p_signed_rank"] = float("nan")
                res["by_octave"][f"{d:g}"] = rec_d
            rng = np.random.default_rng(RANDOM_SEED + 4100)
            boots = [float(np.median(rng.choice(c, size=len(c)))) for _ in range(5000)]
            res["median_ci95"] = [float(np.percentile(boots, 2.5)),
                                  float(np.percentile(boots, 97.5))]
        out[label] = res
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _sign_test_p(c) -> float:
    """Exact two-sided sign test over the non-zero entries of c."""
    from math import comb
    c = np.asarray(c, float)
    n_pos, n_neg = int((c > 0).sum()), int((c < 0).sum())
    m = n_pos + n_neg
    if m == 0:
        return float("nan")
    k = min(n_pos, n_neg)
    return float(min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m))


def _shape_map() -> dict:
    p = os.path.join(ANALYSIS_DIR, "corpus_shape.csv")
    if not os.path.exists(p):
        return {}
    s = pd.read_csv(p)
    return {int(r.dataset_id): r.curve_shape for _, r in s.iterrows()}


def _ols_slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) == 0:
        return np.nan
    return float(np.polyfit(x[m], y[m], 1)[0])


def h3_asymmetry(ok: pd.DataFrame, rng) -> dict:
    """Does over-scaling cost more per unit |log2 delta| than under-scaling?

    Two permutation tests are reported.  The pooled one shuffles the over /
    under label across all cells; it treats the cells as independent, which
    they are not - every dataset contributes many functions and several cuts,
    the same non-independence the LMAPF precondition test documents.  The
    BLOCK version shuffles the label only WITHIN each dataset, preserving the
    within-curve correlation under the null, and is the one to read.
    """
    d = ok[ok.sign.isin(("over", "under")) & ok.log2_delta.notna()
           & ok.regret.notna()].copy()
    d["absl"] = d.log2_delta.abs()
    over, under = d[d.sign == "over"], d[d.sign == "under"]
    s_over = _ols_slope(over.absl, over.regret)
    s_under = _ols_slope(under.absl, under.regret)
    res = {"n_over": len(over), "n_under": len(under),
           "n_datasets": int(d.dataset_label.nunique()),
           "slope_over": s_over, "slope_under": s_under,
           "median_regret_over": float(over.regret.median()) if len(over) else np.nan,
           "median_regret_under": float(under.regret.median()) if len(under) else np.nan,
           "diff": s_over - s_under, "p_perm": np.nan, "p_block": np.nan}
    if len(over) < 3 or len(under) < 3 or not np.isfinite(res["diff"]):
        return res
    labels = d.sign.to_numpy()
    absl, reg = d.absl.to_numpy(), d.regret.to_numpy()

    def _diff(perm):
        return (_ols_slope(absl[perm == "over"], reg[perm == "over"])
                - _ols_slope(absl[perm == "under"], reg[perm == "under"]))

    null = np.array([_diff(rng.permutation(labels)) for _ in range(N_PERM)])
    res["p_perm"] = perm_pvalue(null, res["diff"])

    keys = d.dataset_label.to_numpy()
    blocks = [np.flatnonzero(keys == k) for k in pd.unique(keys)]
    nullb = np.empty(N_PERM)
    for i in range(N_PERM):
        perm = labels.copy()
        for idx in blocks:
            perm[idx] = rng.permutation(labels[idx])
        nullb[i] = _diff(perm)
    res["p_block"] = perm_pvalue(nullb, res["diff"])
    return res


def write_report(cells: pd.DataFrame, win: pd.DataFrame):
    """Return (report text, summary dict).

    The summary dict is the single source of the numbers the paper cites; it
    is written to regret_summary.json and read by report_numbers.py, so no
    headline regret number is ever recomputed by hand or by a second script.
    """
    rng = np.random.default_rng(RANDOM_SEED + 4000)
    shapes = _shape_map()
    SUM: dict = {}
    L = []
    A = L.append

    cl = cells[cells.interp == "linear"]
    wl = win[win.interp == "linear"]
    S_cells, S_win = cl[cl.ladder == "S"], wl[wl.ladder == "S"]
    P_cells, P_win = cl[cl.ladder == "P"], wl[wl.ladder == "P"]
    M_cells, M_win = cl[cl.ladder == "LMAPF"], wl[wl.ladder == "LMAPF"]

    A("=" * 78)
    A("DECISION REGRET  (which scale the selected model tells you to run at)")
    A("=" * 78)
    A("  regret = 1 - P_true(argmax of the truncated fit) / P_true(argmax of")
    A("  the measured curve).  P_true = linear interpolation of the measured")
    A("  points (PCHIP as the pre-registered sensitivity).  x_hat is searched")
    A(f"  on a {N_GRID}-point grid over the FULL measured range plus a bounded")
    A("  refinement; a fit whose maximum lands on a boundary is CENSORED and")
    A("  counted, never dropped.")
    A("")
    for tag, c, w in (("S    ", S_cells, S_win), ("P    ", P_cells, P_win),
                      ("LMAPF", M_cells, M_win)):
        if len(c) == 0:
            A(f"  ladder {tag}: (no cells)")
            continue
        A(f"  ladder {tag}: {len(w):>4d} windows, {len(c):>5d} fits, "
          f"{c.dataset_label.nunique()} curves")
    A("")

    # ---------------- censoring -------------------------------------------
    A("=" * 78)
    A("Censoring and status, all functions (a decision failure mode of its own)")
    A("=" * 78)
    for tag, c in (("S", S_cells), ("P", P_cells), ("LMAPF", M_cells)):
        if not len(c):
            continue
        vc = c.status.value_counts()
        A(f"  ladder {tag}: " + "  ".join(
            f"{k}={int(v)} ({100*v/len(c):.0f}%)" for k, v in vc.items()))
    A("")
    A("  in-window WINNER status (the cell that matters):")
    for tag, w in (("S", S_win), ("P", P_win), ("LMAPF", M_win)):
        if not len(w):
            continue
        vc = w.winner_status.value_counts()
        A(f"  ladder {tag}: " + "  ".join(
            f"{k}={int(v)} ({100*v/len(w):.0f}%)" for k, v in vc.items()))
    A("")
    A("  censoring of the winner by realised asymptotic class (ladder S):")
    if len(S_win):
        for cls, g in S_win.groupby("winner_fit_class"):
            hi = int((g.winner_status == "censored_high").sum())
            A(f"    {str(cls):4s} n={len(g):>3d}  censored_high {hi:>3d} "
              f"({100*hi/len(g):>3.0f}%)  median regret "
              f"{g.winner_regret.median():.3f}")
    A("")

    # ---------------- H1 ---------------------------------------------------
    A("=" * 78)
    A("H1  agreement: does regret measure the same thing as tail nRMSE?")
    A("=" * 78)
    h1 = {}
    for tag, w in (("S", S_win), ("P", P_win), ("LMAPF", M_win)):
        g = w[w.winner_status.isin(RANKABLE) & w.winner_regret.notna()
              & w.winner_tail_nrmse.notna()]
        if len(g) < 5:
            A(f"  ladder {tag}: too few cells ({len(g)})")
            continue
        rho, p = spearmanr(g.winner_tail_nrmse, g.winner_regret)
        h1[tag] = (float(rho), float(p), len(g))
        SUM[f"h1_rho_{tag}"] = float(rho)
        SUM[f"h1_p_{tag}"] = float(p)
        SUM[f"h1_n_{tag}"] = int(len(g))
        A(f"  ladder {tag}: Spearman rho = {rho:+.3f} (p = {p:.3g}, "
          f"n = {len(g)} winner cells)")
    if "S" in h1:
        rho = h1["S"][0]
        A("  verdict: " + (
            "rho < 0.4 — the two scores measure DIFFERENT things; §2.3 must "
            "state both" if rho < 0.4 else
            "rho > 0.7 — regret adds little beyond nRMSE; one sentence"
            if rho > 0.7 else
            "0.4 <= rho <= 0.7 — partial agreement; report both, neither "
            "substitutes for the other"))
    A("")

    # ---------------- H2 ---------------------------------------------------
    A("=" * 78)
    A("H2  class: median regret by REALISED asymptotic class of the fit")
    A("=" * 78)
    A(f"  {'class':6s} {'ladder':6s} {'n':>5s} {'medReg':>7s} {'censHi%':>8s} "
      f"{'censHi% retro':>14s}")
    for tag, c in (("S", S_cells), ("P", P_cells), ("LMAPF", M_cells)):
        if not len(c):
            continue
        cc = c.copy()
        cc["curve_shape"] = cc.dataset_id.map(shapes).fillna("R")
        for cls, g in cc.groupby("fit_class"):
            rk = g[g.status.isin(RANKABLE)]
            retro = g[g["curve_shape"] == "R"]
            ch = 100 * (g.status == "censored_high").mean()
            chr_ = (100 * (retro.status == "censored_high").mean()
                    if len(retro) else np.nan)
            A(f"  {str(cls):6s} {tag:6s} {len(g):>5d} "
              f"{(rk.regret.median() if len(rk) else np.nan):>7.3f} "
              f"{ch:>7.0f}% "
              + (f"{chr_:>13.0f}%" if np.isfinite(chr_) else f"{'—':>14s}"))
    A("")
    A("  prediction (pre-registered): A/F censor high on >80% of retrograde")
    A("  cells; C/D/E median regret < 0.05 on ladder S and < 0.2 on ladder P")
    A("  at f = 0.83.")
    A("")

    # ---------------- H3 ---------------------------------------------------
    A("=" * 78)
    A("H3  asymmetry: does over-scaling cost more than under-scaling?")
    A("=" * 78)
    for tag, c in (("S", S_cells), ("P", P_cells), ("LMAPF", M_cells)):
        if not len(c):
            continue
        cc = c.copy()
        cc["curve_shape"] = cc.dataset_id.map(shapes).fillna("R")
        subsets = [("retrograde", cc[(cc.status == "ok")
                                     & (cc["curve_shape"] == "R")]),
                   ("all cells ", cc[cc.status == "ok"])]
        if len(subsets[0][1]) == len(subsets[1][1]):
            # every curve on this ladder is retrograde (the LMAPF maps), so the
            # pooled row would just repeat the retrograde one
            subsets = subsets[:1]
        for label, sub in subsets:
            if len(sub) < 10:
                continue
            r = h3_asymmetry(sub, rng)
            if tag == "S":
                key3 = "retro" if label.strip() == "retrograde" else "all"
                SUM[f"h3_{key3}"] = {k: (None if not np.isfinite(v) else float(v))
                                     if isinstance(v, (int, float, np.floating))
                                     else v for k, v in r.items()}
            A(f"  ladder {tag}, {label}: slope_over "
              f"{r['slope_over']:+.4f} (n={r['n_over']})   slope_under "
              f"{r['slope_under']:+.4f} (n={r['n_under']})   "
              f"diff {r['diff']:+.4f}")
            A(f"      permutation p: pooled {r['p_perm']:.3f}   "
              f"BLOCK (within dataset, {r['n_datasets']} curves) "
              f"{r['p_block']:.3f}")
            A(f"      median regret: over {r['median_regret_over']:.3f}  "
              f"under {r['median_regret_under']:.3f}")
    A("")
    A("  reading: the slopes are DESCRIPTIVE.  Over/under labels are outcomes")
    A("  of the fits, not random assignments, and cells of one curve share")
    A("  cuts and functions, so neither permutation p is a test of an")
    A("  exchangeable null (review 2026-09-05 item 8).  Both are printed for")
    A("  the record; the shape claim is tested in H3b below.")
    A("")
    # ---------------- H3b -------------------------------------------------
    A("=" * 78)
    A("H3b matched log-distance shape contrast (one paired value per system)")
    A("=" * 78)
    A(f"  regret of over-scaling to x* 2^d minus regret of under-scaling to")
    A(f"  x* / 2^d, d in {SHAPE_OCTAVES}, both inside the measured range, no")
    A("  fitted model involved; systems are the independent units.")
    h3b = shape_contrast(wl, shapes)
    SUM["h3b_shape"] = {k: v for k, v in h3b.items() if k != "per_dataset"}
    for label, name in (("retro", "retrograde curves"), ("all", "all curves")):
        r = h3b.get(label, {})
        if "median_contrast" not in r:
            A(f"  {name}: n = {r.get('n', 0)} (too few)")
            continue
        A(f"  {name}: n = {r['n']} systems   median contrast "
          f"{r['median_contrast']:+.3f}  [cluster-bootstrap 95% CI "
          f"{r['median_ci95'][0]:+.3f}, {r['median_ci95'][1]:+.3f}]")
        A(f"      over-scaling costlier on {r['n_over_costlier']}, under-scaling"
          f" costlier on {r['n_under_costlier']}   Wilcoxon signed-rank "
          f"p = {r['p_signed_rank']:.3g}   exact sign test p = "
          f"{r.get('p_sign_test', float('nan')):.3g}")
        for dk, rd in r.get("by_octave", {}).items():
            A(f"      d = {dk}: eligible {rd['n_eligible']}"
              + (f"   median {rd['median_contrast']:+.3f}   over costlier "
                 f"{rd['n_over_costlier']}, under {rd['n_under_costlier']}   "
                 f"sign p = {rd['p_sign_test']:.3g}   signed-rank p = "
                 f"{rd.get('p_signed_rank', float('nan')):.3g}"
                 if "median_contrast" in rd else "   (too few)"))
    A("")

    # ---------------- H4 ---------------------------------------------------
    A("=" * 78)
    A("H4  window: winner regret as a function of how much is extrapolated")
    A("=" * 78)
    if len(P_win):
        # Three strata from the ACTUAL training support (review 2026-09-05b
        # item 2).  Until 5 Sep 2026 (evening) "pre-peak" meant f <= 1, which
        # put the 19 windows that END at the optimum (f = 1) into the
        # "optimum not observed" group.  before = the optimum has not been
        # observed; at = it is the last observed point; past = at least one
        # point beyond it.  The keys ladder_P_prepeak / ladder_P_postpeak are
        # kept for the macro chain and now mean before / past.
        A("  ladder P, by peak stratum (from the training support, not from f):")
        A(f"  {'stratum':>8s} {'cells':>6s} {'curves':>7s} {'medReg':>7s} "
          f"{'censHi':>7s} {'medNRMSE':>9s} {'med x_max/x_cut':>16s}")
        pwd = P_win.merge(
            P_cells.groupby(["key", "cut"]).extrap_ratio.first().rename("dist"),
            left_on=["key", "cut"], right_index=True, how="left")
        SUM["ladder_P_by_stratum"] = {}
        for st in PEAK_STRATA:
            g = pwd[pwd.peak_stratum == st]
            rk = g[g.winner_regret.notna()]
            rec = {
                "n_cells": int(len(rk)),
                "n_datasets": int(g.dataset_label.nunique()),
                "median_regret": (float(rk.winner_regret.median())
                                  if len(rk) else None),
                "censored_high_frac": (float((rk.winner_status == "censored_high").mean())
                                       if len(rk) else None),
                "median_tail_nrmse": (float(rk.winner_tail_nrmse.median())
                                      if len(rk) else None),
                "median_distance": (float(g.dist.median()) if len(g) else None),
            }
            SUM["ladder_P_by_stratum"][st] = rec
            A(f"  {st:>8s} {len(rk):>6d} {g.dataset_label.nunique():>7d} "
              f"{(rk.winner_regret.median() if len(rk) else np.nan):>7.3f} "
              f"{int((rk.winner_status == 'censored_high').sum()):>7d} "
              f"{(rk.winner_tail_nrmse.median() if len(rk) else np.nan):>9.3f} "
              f"{(g.dist.median() if len(g) else np.nan):>16.2f}")
        SUM["ladder_P_prepeak"] = dict(SUM["ladder_P_by_stratum"]["before"])
        SUM["ladder_P_atpeak"] = dict(SUM["ladder_P_by_stratum"]["at"])
        SUM["ladder_P_postpeak"] = dict(SUM["ladder_P_by_stratum"]["past"])
        A("")
        SUM["ladder_P_by_f"] = {
            f"{float(fac):.2f}": {
                "n": int(len(g)),
                "median_regret": (float(g[g.winner_status.isin(RANKABLE)]
                                        .winner_regret.median())
                                  if len(g) else None),
                "censored_high": int((g.winner_status == "censored_high").sum()),
                "median_tail_nrmse": float(g.winner_tail_nrmse.median()),
            } for fac, g in P_win.groupby("cut")}
        A("  ladder P, by cut fraction f of the peak location:")
        A(f"  {'f':>6s} {'cells':>6s} {'medReg':>7s} {'censHi':>7s} "
          f"{'medNRMSE':>9s} {'med x_max/x_cut':>16s}")
        for fac, g in P_win.groupby("cut"):
            rk = g[g.winner_status.isin(RANKABLE)]
            dist = P_cells[P_cells.cut == fac].groupby("key").extrap_ratio.first()
            A(f"  {fac:>6.2f} {len(g):>6d} "
              f"{(rk.winner_regret.median() if len(rk) else np.nan):>7.3f} "
              f"{int((g.winner_status == 'censored_high').sum()):>7d} "
              f"{g.winner_tail_nrmse.median():>9.3f} "
              f"{dist.median():>16.2f}")
        A("")
        A("  the same cells binned by extrapolation distance x_max / x_cut")
        A("  (the confound documented for the peak-in-window precondition):")
        pw = P_win.merge(
            P_cells.groupby(["key", "cut"]).extrap_ratio.first().rename("dist"),
            left_on=["key", "cut"], right_index=True, how="left")
        # n_datasets is printed beside n_cells because 2.7 argues from these
        # bins: a bin of 16 windows drawn from two curves is a different claim
        # from one drawn from eight (PLAN_FINAL_CHECKS_2026-09 task 4).  The
        # pre/post split within each bin is the matched contrast and lives in
        # analysis_regret_matched.py.
        SUM["ladder_P_by_distance"] = {}
        for lo, hi in ((1, 2), (2, 4), (4, 8), (8, np.inf)):
            g = pw[(pw.dist >= lo) & (pw.dist < hi)]
            if not len(g):
                continue
            rk = g[g.winner_status.isin(RANKABLE)]
            dss = sorted(g.dataset_label.unique())
            label = f"{lo}-{hi if np.isfinite(hi) else 'inf'}x"
            SUM["ladder_P_by_distance"][label] = {
                "n_cells": int(len(g)), "n_datasets": len(dss),
                "median_regret": (float(rk.winner_regret.median())
                                  if len(rk) else None),
                "datasets": dss}
            A(f"    dist {label:<6s} n={len(g):>3d}"
              f"  datasets={len(dss):>2d}"
              f"  median regret "
              f"{(rk.winner_regret.median() if len(rk) else np.nan):.3f}"
              f"  censored_high "
              f"{int((g.winner_status == 'censored_high').sum())}"
              + (f"  [{', '.join(dss)}]" if len(dss) <= 3 else ""))
    if len(M_win):
        A("")
        A("  LMAPF ladder (replicate-mean ground truth), by peak stratum:")
        SUM["ladder_LMAPF_by_stratum"] = {}
        for st in PEAK_STRATA:
            g = M_win[M_win.peak_stratum == st]
            if not len(g):
                continue
            rk = g[g.winner_status.isin(RANKABLE)]
            SUM["ladder_LMAPF_by_stratum"][st] = {
                "n_cells": int(len(g)), "n_maps": int(g.dataset_label.nunique()),
                "median_regret": (float(rk.winner_regret.median())
                                  if len(rk) else None)}
            A(f"    {st:>7s} n={len(g):>3d}  maps={g.dataset_label.nunique()}  median regret "
              f"{(rk.winner_regret.median() if len(rk) else np.nan):.3f}  "
              f"censored_high "
              f"{int((g.winner_status == 'censored_high').sum())}  "
              f"median tail nRMSE {g.winner_tail_nrmse.median():.3f}")
    A("")

    # ---------------- H5 ---------------------------------------------------
    A("=" * 78)
    A("H5  selection vs oracle, decision version")
    A("=" * 78)
    h5 = {}
    for tag, w in (("S", S_win), ("P", P_win), ("LMAPF", M_win)):
        if not len(w):
            continue
        g = w[w.winner_regret.notna() & w.best_regret.notna()]
        if not len(g):
            continue
        frac = float(g.winner_within_five.mean())
        h5[tag] = frac
        SUM[f"ladder_{tag}"] = {
            "n_cells": int(len(w)),
            "n_scored": int(len(g)),
            "n_datasets": int(w.dataset_label.nunique()),
            "winner_median_regret": float(g.winner_regret.median()),
            "best_median_regret": float(g.best_regret.median()),
            "library_median_regret": float(g.median_regret.median()),
            "median_excess_regret": float(g.excess_regret.median()),
            "within_five_frac": frac,
            "n_within_five": int(g.winner_within_five.sum()),
            "is_best_frac": float(g.winner_is_best_regret.mean()),
            "censored_high_frac": float((w.winner_status == "censored_high").mean()),
            "n_censored_high": int((w.winner_status == "censored_high").sum()),
            "censored_low_frac": float((w.winner_status == "censored_low").mean()),
            "flat_frac": float((w.winner_status == "flat").mean()),
            "median_winner_tail_nrmse": float(w.winner_tail_nrmse.median()),
        }
        A(f"  ladder {tag}: winner within {WITHIN} of the best achievable "
          f"regret on {int(g.winner_within_five.sum())}/{len(g)} cells "
          f"({100*frac:.0f}%)")
        A(f"     winner IS the best-regret function: "
          f"{int(g.winner_is_best_regret.sum())}/{len(g)} "
          f"({100*g.winner_is_best_regret.mean():.0f}%)")
        A(f"     median winner regret {g.winner_regret.median():.3f}   "
          f"median best achievable {g.best_regret.median():.3f}   "
          f"median library regret {g.median_regret.median():.3f}")
        A(f"     median excess regret (winner - best) "
          f"{g.excess_regret.median():.3f}")
        # The median is not the whole story: a handful of windows lose most of
        # the achievable performance, so the spread is reported beside it.
        A(f"     winner regret spread: p75 {g.winner_regret.quantile(0.75):.3f}"
          f"   p90 {g.winner_regret.quantile(0.90):.3f}"
          f"   max {g.winner_regret.max():.3f}"
          f"   >0.10 on {int((g.winner_regret > 0.10).sum())}/{len(g)} cells"
          f"   >0.25 on {int((g.winner_regret > 0.25).sum())}/{len(g)}")
        SUM[f"ladder_{tag}"].update({
            "winner_p75_regret": float(g.winner_regret.quantile(0.75)),
            "winner_p90_regret": float(g.winner_regret.quantile(0.90)),
            "winner_max_regret": float(g.winner_regret.max()),
            "n_over_ten_pct": int((g.winner_regret > 0.10).sum()),
            "n_over_quarter": int((g.winner_regret > 0.25).sum()),
        })
    A("")
    A("  compare with the nRMSE analogue in §2.3: the winner exceeds twice")
    A("  the best achievable tail error on 60% of the same windows.")
    A("")

    # ---------------- H6: operational baselines ---------------------------
    A("=" * 78)
    A("H6  operational baselines: is the fitted decision better than not fitting?")
    A("=" * 78)
    A("  observed_best  = recommend the training x with the largest observed y")
    A("  largest_tested = recommend the largest training x")
    A("  fitted_capped  = the fitted recommendation, capped at the largest")
    A("                   training x (never extrapolate the decision)")
    A("  Scored on the same P_true.  CAVEAT (by construction): once the")
    A("  empirical optimum lies inside the training window, observed_best has")
    A("  zero regret because the benchmark reuses those observations as truth;")
    A("  that stratum says nothing about the baseline's value on new outcomes.")
    A("  The pre-peak stratum (ladder P, f <= 1) is the informative one; the")
    A("  replicate-level evaluation (analysis_regret_replicates.py) is the")
    A("  independent version.")
    A("")
    SUM["baselines"] = {}
    for tag, w in (("S", S_win), ("P", P_win), ("LMAPF", M_win)):
        if not len(w):
            continue
        # the same three strata on every ladder (review 2026-09-05b item 2)
        strata = [("all", w)] + [(st, w[w.peak_stratum == st]) for st in PEAK_STRATA]
        for sname, g in strata:
            g = g[g.winner_regret.notna()]
            if len(g) < 3:
                continue
            rec = {"n_cells": int(len(g)),
                   "n_systems": int(g.dataset_label.nunique()),
                   "winner_median": float(g.winner_regret.median())}
            line = (f"  ladder {tag:5s} {sname:22s} n={len(g):>3d}  winner "
                    f"{g.winner_regret.median():.3f}")
            for pol in POLICIES:
                col = f"{pol}_regret"
                gg = g[g[col].notna()]
                if not len(gg):
                    continue
                rec[pol] = {"median": float(gg[col].median()),
                            "n_better_than_winner": int((gg[col] < gg.winner_regret - 1e-12).sum()),
                            "n_worse_than_winner": int((gg[col] > gg.winner_regret + 1e-12).sum()),
                            "n": int(len(gg))}
                line += (f"   {pol} {gg[col].median():.3f} "
                         f"(<w {rec[pol]['n_better_than_winner']}, "
                         f">w {rec[pol]['n_worse_than_winner']})")
                # paired difference policy - winner, ONE value per system
                # (the mean over that system's windows), so a densely cut
                # curve does not dominate (review 2026-09-05b item 6)
                d = (gg[col] - gg.winner_regret)
                per_sys = d.groupby(gg.dataset_label).mean()
                rec[pol].update({
                    "paired_median_diff_cells": float(d.median()),
                    "per_system_n": int(len(per_sys)),
                    "per_system_median_diff": float(per_sys.median()),
                    "per_system_policy_better": int((per_sys < -1e-12).sum()),
                    "per_system_policy_worse": int((per_sys > 1e-12).sum()),
                })
            SUM["baselines"][f"{tag}:{sname}"] = rec
            A(line)
            if sname != "all":
                A("      per-system paired (policy - winner), equal system weight: "
                  + "  ".join(
                      f"{pol} {rec[pol]['per_system_median_diff']:+.3f} "
                      f"[better {rec[pol]['per_system_policy_better']}/"
                      f"{rec[pol]['per_system_n']}]"
                      for pol in POLICIES if pol in rec))
    A("")
    A("  raw-selector failures (winner undefined on the requested horizon):")
    for tag, w in (("S", S_win), ("P", P_win), ("LMAPF", M_win)):
        if len(w) and "fallback_used" in w.columns:
            A(f"    ladder {tag}: {int(w.fallback_used.sum())}/{len(w)} windows"
              " scored with the declared fallback")
            SUM.setdefault("raw_selector_failures", {})[tag] = {
                "n_fallback": int(w.fallback_used.sum()), "n_windows": int(len(w))}
    A("")

    # ---------------- decision rule ---------------------------------------
    A("=" * 78)
    A("DECISION RULE for §2.3 (fixed in the plan §5, applied to ladder S)")
    A("=" * 78)
    if len(S_win):
        g = S_win[S_win.winner_regret.notna() & S_win.best_regret.notna()]
        med = float(g.winner_regret.median()) if len(g) else np.nan
        cens = float((S_win.winner_status == "censored_high").mean())
        f5 = h5.get("S", np.nan)
        A(f"  (i)  winner median regret = {med:.3f}   censoring = "
          f"{100*cens:.0f}% of cells")
        A(f"  (ii) H5 fraction within {WITHIN} = {100*f5:.0f}%")
        stays = (med >= 0.10 or cens >= 0.25) and f5 < 0.60
        soften = med < 0.05 and cens < 0.15 and f5 >= 0.75
        SUM["decision_rule"] = {
            "winner_median_regret": med, "censored_frac": cens,
            "within_five_frac": f5,
            "verdict": ("stays" if stays else "softened" if soften
                        else "disagree"),
        }
        A("  -> §2.3 STAYS AS WRITTEN" if stays else
          "  -> §2.3 IS SOFTENED" if soften else
          "  -> NEITHER: report 'the two scores disagree' with both numbers "
          "and no change to the verdict sentence")
    A("")

    # ---------------- per-dataset table -----------------------------------
    A("=" * 78)
    A("Per-dataset winner decision (ladder S, one line per dataset x cut)")
    A("=" * 78)
    A(f"  {'ds':7s} {'shp':3s} {'pkfr':>5s} {'cut':>4s} {'winner':16s} "
      f"{'class':5s} {'status':13s} {'regret':>7s} {'log2d':>6s} {'best':>6s}")
    pk_of = {}
    for k, g in S_cells.groupby("key"):
        r0 = g.iloc[0]
        pk_of[k] = ((r0.x_opt - r0.x_min) / (r0.x_max - r0.x_min)
                    if r0.x_max > r0.x_min else np.nan)
    for _, r in S_win.sort_values(["dataset_id", "cut"]).iterrows():
        sh = shapes.get(int(r.dataset_id), "?")
        pk = pk_of.get(r.key, np.nan)
        A(f"  {str(r.dataset_label):7s} {sh:3s} "
          + (f"{pk:>5.2f}" if np.isfinite(pk) else f"{'—':>5s}")
          + f" {r.cut:>4.2f} {str(r.inwindow_winner):16s} "
          f"{str(r.winner_fit_class):5s} {str(r.winner_status):13s} "
          + (f"{r.winner_regret:>7.3f}" if np.isfinite(r.winner_regret)
             else f"{'—':>7s}")
          + (f" {r.winner_log2_delta:>6.2f}" if np.isfinite(r.winner_log2_delta)
             else f" {'—':>6s}")
          + (f" {r.best_regret:>6.3f}" if np.isfinite(r.best_regret)
             else f" {'—':>6s}"))
    # ds04 on its own scale
    d4 = cl[(cl.ladder == "S") & (cl.dataset_id == 4)]
    w4 = S_win[S_win.dataset_id == 4]
    if len(w4):
        A("")
        A("  ds04 is a MIN-objective curve stored as (1200 - latency); its regret")
        A("  above is on the raw latency scale, 1 - lat(x*)/lat(x_hat*).  The")
        A("  stored-scale ratio, which depends on the arbitrary 1200, is:")
        for _, r in w4.iterrows():
            m = d4[(d4.cut == r.cut) & (d4.func_name == r.inwindow_winner)]
            v = (float(m.regret_stored_scale.iloc[0])
                 if len(m) and "regret_stored_scale" in m.columns else np.nan)
            A(f"    cut {r.cut:.2f}  {r.inwindow_winner:16s} latency-scale "
              f"regret {r.winner_regret:.3f}   stored-scale "
              + (f"{v:.3f}" if np.isfinite(v) else "—"))
    A("")

    # ---------------- interpolation sensitivity ---------------------------
    A("=" * 78)
    A("Interpolation sensitivity: linear vs PCHIP on every headline number")
    A("=" * 78)
    A(f"  {'quantity':44s} {'linear':>8s} {'pchip':>8s} {'|diff|':>8s}")
    moved = []
    for name, fn in (
        ("ladder S: median winner regret",
         lambda w, c: w[w.ladder == "S"].winner_regret.median()),
        ("ladder S: median best achievable regret",
         lambda w, c: w[w.ladder == "S"].best_regret.median()),
        ("ladder S: fraction winner within 0.05 of best",
         lambda w, c: w[w.ladder == "S"].winner_within_five.mean()),
        ("ladder S: Spearman(nRMSE, regret) of the winner",
         lambda w, c: spearmanr(
             w[(w.ladder == "S") & w.winner_regret.notna()].winner_tail_nrmse,
             w[(w.ladder == "S") & w.winner_regret.notna()].winner_regret)[0]),
        ("ladder P: median winner regret",
         lambda w, c: w[w.ladder == "P"].winner_regret.median()),
        ("LMAPF: median winner regret",
         lambda w, c: w[w.ladder == "LMAPF"].winner_regret.median()),
    ):
        try:
            a = float(fn(win[win.interp == "linear"], cells))
            b = float(fn(win[win.interp == "pchip"], cells))
        except Exception:
            continue
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        A(f"  {name:44s} {a:>8.3f} {b:>8.3f} {abs(a-b):>8.3f}")
        SUM.setdefault("interp_sensitivity", {})[name] = {
            "linear": a, "pchip": b, "abs_diff": abs(a - b)}
        if abs(a - b) > 0.02:
            moved.append((name, a, b))
    A("")
    A("  interpolation choice moves no headline number by more than 0.02."
      if not moved else
      "  MOVED by more than 0.02 (must be reported): "
      + "; ".join(f"{n} {a:.3f} -> {b:.3f}" for n, a, b in moved))
    A("")
    A("  local maxima of the fitted curves (plan §7): "
      f"{int((cl.n_local_maxima > 1).sum())} of {len(cl)} fits have more than "
      "one interior maximum on the search grid.")
    SUM["interp_moved_over_002"] = [m[0] for m in moved]
    SUM["n_multimodal_fits"] = int((cl.n_local_maxima > 1).sum())
    SUM["n_fits_scored"] = int(len(cl))
    SUM["orientation_gate_skipped"] = getattr(build_cells, "skipped", {})
    SUM["definitions"] = {
        "n_grid": N_GRID, "flat_tol": FLAT_TOL, "plateau_tol": PLATEAU_TOL, "dead_band": DEAD_BAND,
        "shape_octaves": list(SHAPE_OCTAVES), "policies": list(POLICIES),
        "min_objective": "performance = 1/raw for direction=min (ds04)",
        "within": WITHIN, "n_perm": N_PERM,
        "p_true": "linear interpolation of the measured points (PCHIP as "
                  "the pre-registered sensitivity)",
    }
    return "\n".join(L) + "\n", SUM


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    print("building regret cells ...")
    cells = build_cells()
    cells.to_csv(os.path.join(ANALYSIS_DIR, "regret_cells.csv"),
                 index=False, float_format="%.6g")
    print(f"  {len(cells)} rows -> regret_cells.csv")

    win = build_winners(cells)
    win.to_csv(os.path.join(ANALYSIS_DIR, "regret_winners.csv"),
               index=False, float_format="%.6g")
    print(f"  {len(win)} rows -> regret_winners.csv")

    report, summary = write_report(cells, win)
    with open(os.path.join(ANALYSIS_DIR, "regret_report.txt"), "w") as fh:
        fh.write(report)
    with open(os.path.join(ANALYSIS_DIR, "regret_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, default=float)
    print(report)
    print(f"Outputs written to {ANALYSIS_DIR}/")


if __name__ == "__main__":
    main()
