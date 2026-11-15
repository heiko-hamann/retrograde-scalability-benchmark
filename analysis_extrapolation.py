"""
analysis_extrapolation.py — Extrapolation benchmark (PROJECT_REVIEW P2.1,
rebuilt Sep 2026 for review findings A1–A3).

LOO-CV measures interpolation.  The practically important scalability question
is extrapolation: fit on the low-x part of the range and predict the high-x
tail ("I measured up to 20 robots; what happens at 50?").

For every dataset and every function:
  - sort by x; for cut in {0.6, 0.7, 0.8} of the x-RANGE, train on
    x <= x_min + cut*(x_max-x_min), test on the held-out upper tail;
  - fit the function on the training portion (COLD by default — see below) and
    record the training SSE, the training AICc and the tail RMSE.

Two selection modes are reported.

  IN-WINDOW (primary, review A1).  The practitioner's question is "select on
  the window, predict the tail".  Per (dataset, cut) the winner is the function
  with the lowest AICc computed on the TRAINING window alone; we report its
  tail error, its rank among the functions scored in that window, and the ratio
  to the best achievable tail error.  The old headline ("winner is exactly the
  best extrapolator on 9/27") compared the FULL-DATA AICc winner against fits
  made on the truncated window, and scored it against a ~4% chance level; both
  are wrong.  Rank and ratio, not exact-match.

  FULL-DATA WINNER (secondary).  Kept, clearly labelled, for continuity with
  the v1 tables: the AICc winner selected on all the data vs the best truncated
  extrapolator.

Optimiser (review 2026-09-05b item 1).  Each window fit has three stages:
generic scale-adaptive seed + N_RESTARTS_EX restarts through curve_fit; a
scaled polish (residuals / y-range, Jacobian parameter scaling) of the best
vector; and, once every form has been fitted on the window, NESTED-MODEL
RESEEDING — every complex form is re-started from the embedded fit of each
simpler form it contains (nesting.py) and keeps the lowest training SSE.  The
column `seed_source` says which stage produced the kept vector.  A window's
fits therefore satisfy SSE(complex) <= SSE(simple) on every nested pair with
a feasible embedding; `verify_consistency.check_nested_windows` asserts it.

Peak strata (review 2026-09-05b item 2).  `peak_stratum` labels every window
from its ACTUAL training support: `before` (largest training x below the
empirical optimum), `at` (ends exactly at the optimum), `past` (contains a
point beyond it).  "Pre-peak" in every downstream table means `before`.

Warm vs cold (review A2).  `_fit_train` used to seed every truncated fit with
the full-data parameters, which have seen the held-out tail.  The default is now
a cold start with N_RESTARTS_EX restarts; `--warm` restores the old behaviour
and `sensitivity_extrap_warmstart.py` writes the paired comparison.

Asymptotic class (review A3, B2).  A fit's large-N class is a property of the
FITTED PARAMETERS, not of the function, so every class statistic here uses
asymptotics.class_of_fit on the truncated fit's own parameters.  The class
comparison is also stratified by curve shape (corpus_shape.csv), because
25 of the 32 v2 curves decline: declining classes winning on this corpus is
partly a statement about the corpus.

Outputs (results/analysis/):
    extrapolation_full.csv     — (dataset, func, cut, n_train, n_test, k,
                                  train_sse, train_aicc, rmse, nrmse, params)
                                  `params` is the JSON list of fitted parameters
                                  of THIS window's fit, in func.param_names
                                  order; analysis_regret.py needs it to locate
                                  each fit's argmax without refitting.
    extrapolation_inwindow.csv — one row per (dataset, cut): in-window winner,
                                  its tail error, rank, best and median tail
    extrapolation_winners.csv  — full-data AICc winner vs extrapolation winner
    extrapolation_report.txt   — summary + "how far can you trust" tail curve
    extrapolation_diagnostics.csv — every (dataset, func, cut) attempt, incl.
        failures the benchmark skips (fit failure, non-finite tail), plus
        catastrophic-prediction flags, window content and extrapolation distance
    extrapolation_by_function.csv — pooled + paired-rank tail error per function
    extrapolation_by_class.csv    — the same aggregated by REALISED asymptotic
        class, with bootstrap CIs over datasets and stratified medians
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares

from config import (RESULTS_DIR, N_DATASETS, DATASET_LABELS, MIN_WINDOW_TRAIN,
                    DATASET_DESCRIPTIONS, RANDOM_SEED, CORPUS_V2_SET)
from functions import FUNCTION_REGISTRY, FUNCTION_MAP
from nesting import NESTED_EMBED, embed_params, interior_start
from fit_all import (load_dataset, prepare_xy, get_p0, scale_p0, random_restarts,
                     curve_fit_kwargs, scaled_least_squares)
from metrics import compute_metrics, aicc_from_sse
from asymptotics import (CLASS_OF, CLASS_NAMES, REALISED_CLASS_NAMES,
                         class_of_fit, horizon_behaviour, pole_locations,
                         HORIZON_LABELS)

ANALYSIS_DIR    = os.path.join(RESULTS_DIR, "analysis")
METRICS_CSV     = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
BEST_FITS_CSV   = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
SHAPE_CSV       = os.path.join(ANALYSIS_DIR, "corpus_shape.csv")
CUTS            = (0.6, 0.7, 0.8)
N_RESTARTS_EX   = 20      # cold start by default, so a real restart budget
MIN_TRAIN_MARGIN = 1      # need n_train > k + MIN_TRAIN_MARGIN
MIN_TEST        = 2       # need at least this many tail points to score


def _warm_params(df_metrics, ds_id, func):
    """Full-data fitted params for (ds, func) from all_metrics.csv, or None."""
    row = df_metrics[(df_metrics["dataset_id"] == ds_id)
                     & (df_metrics["func_name"] == func.name)]
    if row.empty:
        return None
    row = row.iloc[0]
    cols = [f"p_{p}" for p in func.param_names]
    if not all(c in row.index and pd.notna(row[c]) for c in cols):
        return None
    return np.array([float(row[c]) for c in cols])


def train_aicc(sse, n, k):
    """AICc on the training window (metrics.information_criteria, K = k + 1);
    NaN when the correction is undefined or SSE is not positive."""
    if sse is None or not np.isfinite(sse) or sse <= 0:
        return np.nan
    return float(aicc_from_sse(sse, n, k))


def _score_sse(func, x, y, p) -> float:
    """Training SSE of p on (x, y) under the strict common-support rule; inf
    when the prediction is non-finite anywhere or the vector is unusable."""
    try:
        with np.errstate(all="ignore"):
            yp = func.func(x, *p)
        m = compute_metrics(y, yp, func.n_params)
    except Exception:
        return np.inf
    if m["n_used"] < len(x) or not np.isfinite(m["sse"]):
        return np.inf
    return float(m["sse"])


def _cf_kwargs(func, x, y, maxfev: int = 5000) -> dict:
    # y-scaled residuals and relative steps (audit 2026-09-22 A1)
    return curve_fit_kwargs(func, x, y, maxfev)


def _polish(func, x, y, p0):
    """curve_fit from p0 (registry bounds, interior start).  (params, sse)."""
    try:
        p0 = interior_start(func.name, p0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(p0=p0, **_cf_kwargs(func, x, y))
        return np.asarray(popt, float), _score_sse(func, x, y, popt)
    except Exception:
        return None, np.inf


def _scaled_polish(func, x, y, p0, max_nfev: int = 3000):
    """least_squares from p0 on residuals divided by the y-range, with
    Jacobian-based parameter scaling (x_scale="jac").  The unscaled
    curve_fit objective makes the solver's tolerances depend on the units of
    y and on the parameter magnitudes, which on small-y or large-parameter
    windows stops it far from the optimum (review 2026-09-05b item 1).
    Returns (params, sse); sse = inf on failure."""
    p = scaled_least_squares(func, x, y, p0, max_nfev=max_nfev)
    if p is None:
        return None, np.inf
    return p, _score_sse(func, x, y, p)


def _fit_train(func, x, y, ds_id, rng, warm=None):
    """Fit func on (x, y); return (params, train_sse) minimizing train SSE.

    Cold by default: `warm` is prepended to the candidate list only when the
    caller passes it (--warm).  Returns (None, nan) if every candidate failed.

    Stage 1: generic scale-adaptive p0 + N_RESTARTS_EX random restarts,
    curve_fit each, keep the lowest training SSE.  Stage 2: the scaled
    polish (`_scaled_polish`) of that best vector, kept only if it lowers the
    SSE.  Stage 3 — the nested-model reseeding from every simpler form the
    window has fitted — is a property of the whole window, not of one fit,
    and is applied by the caller through `nested_reseed_window`.
    """
    if func.linear_bases is not None:
        cols = []
        for basis in func.linear_bases:
            with np.errstate(all="ignore"):
                cols.append(basis(x).astype(float))
        A = np.column_stack(cols)
        valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
        if valid.sum() <= func.n_params:
            return None, np.nan
        params, _, _, _ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
        sse = _score_sse(func, x, y, params)
        return (params, sse) if np.isfinite(sse) else (None, np.nan)

    # Generic seed policy only: DATASET_P0_OVERRIDES were tuned on the FULL
    # curve and would carry held-out information into a training fit
    # (review 2026-09-05 item 3).
    p0d = scale_p0(get_p0(ds_id, func.name, allow_overrides=False),
                   func.name, x, y)
    candidates = [p0d] + random_restarts(p0d, func.name, N_RESTARTS_EX, 3.0, rng)
    if warm is not None and np.all(np.isfinite(warm)):
        candidates = [warm] + candidates

    # Each start is solved by curve_fit AND by the parameter-scaled,
    # domain-penalised least_squares, as in fit_all.fit_one (audit
    # 2026-09-22 A1/A9): curve_fit alone left sqrt_affine with no valid fit on
    # 15 of the 68 Fig. 3 windows (every solution left its domain b + c x >= 0),
    # so the "whole library" did not compete there.
    cf = _cf_kwargs(func, x, y)
    best_p, best_sse = None, np.inf
    for p0 in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(p0=p0, **cf)
            sse = _score_sse(func, x, y, popt)
            if sse < best_sse:
                best_sse, best_p = sse, np.asarray(popt, float)
        except Exception:
            pass
        p_ls, sse_ls = _scaled_polish(func, x, y, p0)
        if p_ls is not None and sse_ls < best_sse:
            best_sse, best_p = sse_ls, p_ls
    if best_p is None:
        return None, np.nan
    p2, sse2 = _scaled_polish(func, x, y, best_p)
    if p2 is not None and sse2 < best_sse * (1.0 - 1e-12):
        best_p, best_sse = p2, sse2
    return best_p, float(best_sse)


def nested_reseed_window(fits: dict, xy: dict, funcs: dict | None = None,
                         rtol: float = 1e-9):
    """Stage 3 of the window fit: nested-model reseeding (review 2026-09-05b
    item 1).

    fits : {func_name: (params, train_sse)} for every form fitted on this
           window (failed forms absent).
    xy   : {func_name: (x_train, y_train)} — the training points of each
           form (they differ where a form filters x <= 0).
    Returns (fits, sources, violations):
      fits       the same dict with every complex form replaced by the best of
                 {its own fit, the embedded parent fit, curve_fit polish of the
                 embedding, scaled polish of the embedding};
      sources    {func_name: "nested:<parent>"} for the replaced forms;
      violations list of (complex, simple, sse_complex, sse_embedded) that
                 remain after the pass (should be empty — the embedding itself
                 is always a candidate, so a violation can only survive if
                 the embedded vector scores non-finite).

    Two sweeps over the pairs in nesting order so that a chain such as
    power_law -> hamann -> gen_hamann propagates within one call.  Only pairs
    whose training supports are identical are compared: an embedding is a
    valid seed on a different support, but the SSE inequality only holds on
    the same points.
    """
    funcs = funcs or FUNCTION_MAP
    sources: dict[str, str] = {}
    for _sweep in range(2):
        for cx, sp, _fn in NESTED_EMBED:
            if cx not in fits or sp not in fits:
                continue
            xc, yc = xy[cx]
            xs, _ys = xy[sp]
            if len(xc) != len(xs) or not np.array_equal(xc, xs):
                continue
            p_cx, sse_cx = fits[cx]
            p_e = embed_params(cx, sp, fits[sp][0])
            if p_e is None:
                continue
            func = funcs[cx]
            sse_e = _score_sse(func, xc, yc, p_e)
            if not np.isfinite(sse_e) or sse_e >= sse_cx * (1.0 - rtol):
                continue
            best_p, best_sse = p_e, sse_e
            if func.linear_bases is None:
                for p_try, sse_try in (_polish(func, xc, yc, p_e),
                                       _scaled_polish(func, xc, yc, p_e)):
                    if p_try is not None and sse_try < best_sse * (1.0 - 1e-12):
                        best_p, best_sse = p_try, sse_try
            fits[cx] = (np.asarray(best_p, float), float(best_sse))
            sources[cx] = f"nested:{sp}"
    violations = []
    for cx, sp, _fn in NESTED_EMBED:
        if cx not in fits or sp not in fits:
            continue
        xc, yc = xy[cx]
        xs, _ys = xy[sp]
        if len(xc) != len(xs) or not np.array_equal(xc, xs):
            continue
        p_e = embed_params(cx, sp, fits[sp][0])
        if p_e is None:
            continue
        sse_e = _score_sse(funcs[cx], xc, yc, p_e)
        if np.isfinite(sse_e) and fits[cx][1] > sse_e * (1.0 + 1e-6):
            violations.append((cx, sp, fits[cx][1], sse_e))
    return fits, sources, violations


def peak_stratum(x_train, x_peak: float) -> str:
    """Where the training window ends relative to the empirical optimum
    (review 2026-09-05b item 2).  Three strata from the ACTUAL training
    support, never from the nominal cut fraction:

        before  the largest training x lies below the optimum's location —
                the optimum has not been observed; the decision requires
                extrapolation;
        at      the largest training x IS the optimum's location — the
                optimum is the last point observed; the descending side is
                not;
        past    at least one training point lies beyond the optimum.

    x_peak is the smallest measured x attaining the curve's maximum (the
    declared tie rule; np.argmax on the x-sorted curve), so a window "at" the
    peak ends exactly there and a window containing a tied later maximum is
    "past".
    """
    x_max = float(np.max(x_train))
    if x_max < x_peak:
        return "before"
    if x_max == x_peak:
        return "at"
    return "past"


PEAK_STRATA = ("before", "at", "past")


def replicate_means(x, y):
    """(distinct x ascending, mean y at each).  Repeated measurements at one
    size are replicates of one operating point, so the optimum, P_true and
    the peak strata are computed on their mean (audit 2026-09-22 C5, author
    decision 8 Nov 2026; before, one high replicate could define the
    optimum: v1 ds24 at x = 14 has 13.19 and 19.61)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xu, idx = np.unique(x, return_inverse=True)
    ym = np.bincount(idx, weights=y, minlength=len(xu)) / np.bincount(idx, minlength=len(xu))
    return xu, ym


def empirical_optimum(x, y):
    """(x_peak, P_peak): the smallest distinct x whose replicate mean attains
    the maximum mean, and that mean.  Identical to x[argmax(y)], max(y) on
    curves without repeated x."""
    xu, ym = replicate_means(x, y)
    i = int(np.argmax(ym))
    return float(xu[i]), float(ym[i])


def scored_windows(x, plan, min_train: int = MIN_WINDOW_TRAIN,
                   verbose: bool = True) -> list:
    """The windows of one ladder that are scored at all (audit 2026-09-22).

    plan : [(key, threshold), ...] in ascending threshold order; a window
    trains on x <= threshold.  A window is kept when it has at least
    `min_train` training points, so the whole library competes (K = k + 1
    needs n >= 7 for the four-parameter forms), and when its training set
    differs from every smaller kept window's.  Two thresholds with no
    measured x between them are the SAME window; counting it twice
    double-weights one decision.  Returns [(key, threshold, n_train)]."""
    xs = np.sort(np.asarray(x, float))
    out, seen = [], set()
    for key, thr in plan:
        n_tr = int(np.sum(xs <= thr))
        if n_tr < min_train:
            if verbose:
                print(f"  window {key}: {n_tr} training points < {min_train}, not scored")
            continue
        if n_tr in seen:
            if verbose:
                print(f"  window {key}: same {n_tr} training points as a smaller "
                      "window, not scored")
            continue
        seen.add(n_tr)
        out.append((key, thr, n_tr))
    return out


def main(warm_start: bool = False, out_suffix: str = "",
         seed_offset: int = 3000):
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    # seed_offset is 3000 for the reported benchmark; the regret analysis
    # re-runs it at 3001 to ask whether a cell's recommended scale is an
    # optimiser artefact (PLAN_REGRET_ANALYSIS Phase 3.2).
    # One independent, recorded random stream per (dataset, function, cut):
    # the restart budget of a cell never depends on what ran before it
    # (review 2026-09-05 item 3).  seed_offset keeps the two benchmark runs
    # (3000 reported, 3001 sensitivity) distinct.
    def cell_rng(ds_id, func_idx, cut_idx):
        return np.random.default_rng([RANDOM_SEED + seed_offset, ds_id,
                                      func_idx, cut_idx])

    df_metrics = pd.read_csv(METRICS_CSV)
    df_best = pd.read_csv(BEST_FITS_CSV) if os.path.exists(BEST_FITS_CSV) else None

    full_rows, winner_rows, diag_rows = [], [], []
    n_nested_total, n_viol_total = 0, 0

    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        try:
            x_raw, y_raw = load_dataset(ds_id)
        except Exception as e:
            print(f"  SKIP {ds_label}: {e}")
            continue

        y_range = float(np.max(y_raw) - np.min(y_raw)) or 1.0
        print(f"\n{ds_label} (n={len(x_raw)})")

        # tail nRMSE per function, averaged over the cuts it can be scored on
        per_func_scores: dict[str, list[float]] = {}

        # per-function prepared data, once
        prepared = []
        for func_idx, func in enumerate(FUNCTION_REGISTRY):
            xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
            order = np.argsort(xf)
            xf, yf = xf[order], yf[order]
            if len(xf) < 6:
                continue
            prepared.append((func_idx, func, xf, yf))

        # Which cuts are scored at all (audit 2026-09-22): a window needs
        # MIN_WINDOW_TRAIN points so the whole library competes, and a cut
        # whose training set equals a smaller cut's is the SAME window (the
        # grid has no point between the two thresholds) and would be counted
        # twice; the smallest such cut is kept.
        x0, x1 = float(np.min(x_raw)), float(np.max(x_raw))
        scored_cuts = [(i, CUTS[i]) for i, _thr, _n in scored_windows(
            x_raw, [(i, x0 + c * (x1 - x0)) for i, c in enumerate(CUTS)])]

        # WINDOW-MAJOR order: every form is fitted on the window first, then
        # the nested-model pass can seed each complex form from the simpler
        # forms it contains (review 2026-09-05b item 1).
        for cut_idx, cut in scored_cuts:
            ctx: dict[str, dict] = {}
            fits: dict[str, tuple] = {}
            xy: dict[str, tuple] = {}
            for func_idx, func, xf, yf in prepared:
                xmin, xmax = xf.min(), xf.max()
                warm = _warm_params(df_metrics, ds_id, func) if warm_start else None
                x_peak = empirical_optimum(xf, yf)[0]       # empirical peak location (C5)
                thr = xmin + cut * (xmax - xmin)
                tr = xf <= thr
                n_train, n_test = int(tr.sum()), int((~tr).sum())
                diag = {
                    "dataset_id": ds_id, "dataset_label": ds_label,
                    "func_name": func.name,
                    # nominal class (property of the function, library table)
                    "func_class": CLASS_OF[func.name],
                    # realised class (property of THIS fit) — filled below
                    "fit_class": "",
                    "cut": cut, "n_train": n_train, "n_test": n_test,
                    "k": func.n_params,
                    "train_sse": np.nan, "train_aicc": np.nan,
                    # window content wrt the empirical peak of the FULL curve
                    # (legacy three-way label kept for the by-class tables)
                    "window": ("post_peak" if np.any(xf[tr] > x_peak) else
                               "peak_only" if thr >= x_peak else "no_peak"),
                    # the declared stratum from the actual training support
                    "peak_stratum": (peak_stratum(xf[tr], x_peak) if tr.any()
                                     else ""),
                    "x_peak": x_peak,
                    # extrapolation distance: how far past the training range
                    "extrap_ratio": (float(np.max(xf) / np.max(xf[tr]))
                                     if tr.any() and np.max(xf[tr]) > 0 else np.nan),
                    "status": "", "tail_nrmse": np.nan,
                    "pred_negative": False, "pred_explosive": False,
                    # the SECOND property of a fit (review 2026-09-05 item 6):
                    # what it does over the requested horizon [x_cut, x_max]
                    "x_train_max": (float(np.max(xf[tr])) if tr.any() else np.nan),
                    "horizon": "", "horizon_rel_change": np.nan,
                    "pole_x": np.nan,
                    # fitted parameters of THIS window's fit (review: the
                    # regret analysis re-uses them instead of refitting)
                    "params": "",
                    # which stage produced the kept vector: restart | nested:<parent>
                    "seed_source": "",
                }
                if n_train <= func.n_params + MIN_TRAIN_MARGIN or n_test < MIN_TEST:
                    diag["status"] = "not_evaluable"
                    diag_rows.append(diag)
                    continue
                rng = cell_rng(ds_id, func_idx, cut_idx)
                params, tr_sse = _fit_train(func, xf[tr], yf[tr], ds_id, rng,
                                            warm=warm)
                ctx[func.name] = dict(func=func, xf=xf, yf=yf, tr=tr, diag=diag,
                                      xmax=xmax, x_peak=x_peak)
                if params is None:
                    continue
                fits[func.name] = (np.asarray(params, float), float(tr_sse))
                xy[func.name] = (xf[tr], yf[tr])

            fits, sources, viol = nested_reseed_window(fits, xy)
            n_nested_total += len(sources)
            n_viol_total += len(viol)
            for v in viol:
                print(f"  !! nested violation left {ds_label}@{cut}: "
                      f"{v[0]} ⊇ {v[1]}  SSE {v[2]:.6g} > embedded {v[3]:.6g}")

            for name, c in ctx.items():
                func, xf, yf, tr, diag = c["func"], c["xf"], c["yf"], c["tr"], c["diag"]
                xmax, x_peak = c["xmax"], c["x_peak"]
                n_train, n_test = diag["n_train"], diag["n_test"]
                y_nonneg = bool(np.min(yf) >= 0.0)
                y_absmax = float(np.max(np.abs(yf)))
                if name not in fits:
                    diag["status"] = "fit_failed"
                    diag_rows.append(diag)
                    continue
                params, tr_sse = fits[name]
                diag["train_sse"] = tr_sse
                diag["train_aicc"] = train_aicc(tr_sse, n_train, func.n_params)
                diag["params"] = json.dumps([float(v) for v in params])
                diag["seed_source"] = sources.get(name, "restart")
                try:
                    diag["fit_class"] = class_of_fit(func.name, params,
                                                     float(np.max(xf[tr])),
                                                     float(np.min(xf[tr])))
                except Exception:
                    diag["fit_class"] = CLASS_OF[func.name]
                poles = pole_locations(func.name, params) \
                    if func.name in ("gunther", "hayes") else []
                diag["pole_x"] = poles[0] if poles else np.nan
                hz = horizon_behaviour(func.name, params, float(np.max(xf[tr])),
                                       float(xmax), y_range, y_absmax=y_absmax,
                                       y_nonneg=y_nonneg)
                diag["horizon"], diag["horizon_rel_change"] = \
                    hz["behaviour"], hz["rel_change"]
                row = {
                    "dataset_id": ds_id, "dataset_label": ds_label,
                    "func_name": func.name, "cut": cut,
                    "n_train": n_train, "n_test": n_test, "k": func.n_params,
                    "train_sse": tr_sse, "train_aicc": diag["train_aicc"],
                    "fit_class": diag["fit_class"], "horizon": diag["horizon"],
                    "status": "", "tail_rmse": np.nan, "tail_nrmse": np.nan,
                    "x_peak": x_peak, "x_train_max": diag["x_train_max"],
                    "peak_stratum": diag["peak_stratum"],
                    "extrap_ratio": diag["extrap_ratio"],
                    "seed_source": diag["seed_source"],
                    "params": diag["params"],
                }
                with np.errstate(all="ignore"):
                    y_hat = func.func(xf[~tr], *params)
                if not np.all(np.isfinite(y_hat)):
                    diag["status"] = "nonfinite_tail"
                    diag_rows.append(diag)
                    # The fit EXISTS and has a training AICc: it stays in the
                    # candidate table with an undefined tail, so the raw
                    # in-window selector can pick it and be counted as a
                    # failure (review 2026-09-05 item 4).
                    row["status"], row["horizon"] = "nonfinite_tail", "undefined"
                    full_rows.append(row)
                    continue
                # catastrophic-prediction flags (fit succeeded, tail finite)
                diag["pred_negative"] = bool(
                    y_nonneg and np.min(y_hat) < -0.05 * y_range)
                diag["pred_explosive"] = bool(
                    np.max(np.abs(y_hat)) > np.max(np.abs(yf)) + 10.0 * y_range)
                rmse = float(np.sqrt(np.mean((yf[~tr] - y_hat) ** 2)))
                nrmse = rmse / y_range
                diag["status"], diag["tail_nrmse"] = "ok", nrmse
                diag_rows.append(diag)
                row["status"], row["tail_rmse"], row["tail_nrmse"] = "ok", rmse, nrmse
                full_rows.append(row)
                per_func_scores.setdefault(func.name, []).append(nrmse)

        # extrapolation winner = lowest mean tail nRMSE (needs >= 2 cuts scored)
        ranked = sorted(
            ((f, float(np.mean(v))) for f, v in per_func_scores.items() if len(v) >= 2),
            key=lambda t: t[1],
        )
        extrap_winner = ranked[0][0] if ranked else None
        extrap_nrmse  = ranked[0][1] if ranked else None

        aicc_winner = None
        if df_best is not None:
            r = df_best[df_best["dataset_id"] == ds_id]
            if not r.empty:
                aicc_winner = r.iloc[0].get("best_aicc_func")
        aicc_extrap_nrmse = (float(np.mean(per_func_scores[aicc_winner]))
                             if aicc_winner in per_func_scores
                             and len(per_func_scores[aicc_winner]) >= 2 else None)

        winner_rows.append({
            "dataset_id": ds_id, "dataset_label": ds_label,
            "n_data": len(x_raw),
            "aicc_winner": aicc_winner,
            "extrap_winner": extrap_winner,
            "extrap_winner_nrmse": extrap_nrmse,
            "aicc_winner_extrap_nrmse": aicc_extrap_nrmse,
            "agree": (aicc_winner == extrap_winner
                      if (aicc_winner and extrap_winner) else None),
            "excluded": ds_id not in CORPUS_V2_SET,
        })
        print(f"  AICc winner={aicc_winner}  extrap winner={extrap_winner}"
              f"  (nRMSE={extrap_nrmse:.4g})" if extrap_nrmse is not None else
              f"  AICc winner={aicc_winner}  extrap winner={extrap_winner}")

    print(f"\nnested reseeding replaced {n_nested_total} window fits; "
          f"violations left after the pass: {n_viol_total}")

    full_df = pd.DataFrame(full_rows)
    win_df  = pd.DataFrame(winner_rows)
    diag_df = pd.DataFrame(diag_rows)
    sfx = out_suffix
    full_df.sort_values(["dataset_id", "cut", "tail_nrmse"]).to_csv(
        os.path.join(ANALYSIS_DIR, f"extrapolation_full{sfx}.csv"),
        index=False, float_format="%.6g")
    win_df.to_csv(os.path.join(ANALYSIS_DIR, f"extrapolation_winners{sfx}.csv"),
                  index=False, float_format="%.6g")

    # ---- in-window selection (the primary result, review A1) ----
    inw_df = _inwindow_table(full_df)
    inw_df.to_csv(os.path.join(ANALYSIS_DIR, f"extrapolation_inwindow{sfx}.csv"),
                  index=False, float_format="%.6g")

    # ---- report ----
    lines = _inwindow_report(inw_df, warm_start)
    lines += [f"  nested-model reseeding replaced {n_nested_total} window fits "
              f"(seed_source column); violations left: {n_viol_total}", ""]
    lines += _fulldata_report(win_df, full_df)

    report = "\n".join(lines) + "\n"
    report += _class_extension(diag_df, sfx)
    with open(os.path.join(ANALYSIS_DIR, f"extrapolation_report{sfx}.txt"), "w") as fh:
        fh.write(report)
    print("\n" + report)
    print(f"Outputs written to {ANALYSIS_DIR}/")


# ---------------------------------------------------------------------------
# In-window selection (review A1)
# ---------------------------------------------------------------------------

def _inwindow_table(full_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, cut): who wins on the window, how the tail goes.

    SELECTION RULE (declared; review 2026-09-05 item 4).  The requested
    prediction horizon is the held-out tail (x_cut, x_max], fixed before any
    outcome is read.  The RAW selector is "minimum training AICc over every
    form that fitted the window".  If the raw winner's prediction is
    undefined somewhere on the requested horizon, the raw selector has
    FAILED for that window; the declared FALLBACK is "minimum training AICc
    among the forms whose prediction is finite on the requested horizon".
    Both are recorded: `raw_winner`, `raw_defined`, `fallback_used`, and the
    reported `inwindow_winner` is the fallback policy's choice.  Rejecting an
    undefined forecast uses the x-values of the horizon only, never the
    held-out y.  Ties in training AICc (hamann/gamma_peak on a shared
    optimum) resolve alphabetically — no test outcome enters the choice.

    The candidate set for RANKS is the functions with a finite training AICc
    and a finite tail, collapsed to FAMILIES (PLAN_FINAL_CHECKS_2026-09 task
    2), so `n_ranked` is the chance denominator for "winner is exactly the
    best".  A family's REPRESENTATIVE is the registration with the lower
    training AICc — a deployable choice made without any test outcome.  Until
    5 Sep 2026 (evening) the representative was the registration with the
    lower TAIL error, an oracle step (review 2026-09-05b item 8); on the
    archived tables the two rules give identical ranks on all 89 windows, and
    the change is a design repair, not a numerical one.
    """
    from functions import canonical_func_name
    if full_df.empty:
        return pd.DataFrame()
    d = full_df[full_df.dataset_id.isin(CORPUS_V2_SET)
                & full_df.train_aicc.notna()
                & np.isfinite(full_df.train_aicc)].copy()
    if "status" not in d.columns:
        d["status"] = np.where(d.tail_nrmse.notna(), "ok", "nonfinite_tail")
    rows = []
    for (ds, cut), g in d.groupby(["dataset_id", "cut"]):
        g = g.sort_values(["train_aicc", "func_name"], kind="mergesort")
        fin = g[g.tail_nrmse.notna()]
        if len(fin) < 3:
            continue
        raw = g.iloc[0]
        raw_defined = bool(pd.notna(raw.tail_nrmse))
        win = raw if raw_defined else fin.iloc[0]
        # collapse the merged pairs, then rank the families
        fam = fin.copy()
        fam["family"] = fam.func_name.map(canonical_func_name)
        fam = (fam.sort_values(["train_aicc", "func_name"], kind="mergesort")
               .groupby("family", sort=False).first().reset_index())
        ranks = fam.tail_nrmse.rank(method="min")
        wfam = canonical_func_name(win.func_name)
        wrank = int(ranks[fam.family == wfam].iloc[0])
        rows.append({
            "dataset_id": int(ds),
            "dataset_label": g.dataset_label.iloc[0],
            "cut": float(cut),
            "n_train": int(win.n_train), "n_test": int(win.n_test),
            "peak_stratum": (str(win.peak_stratum)
                             if "peak_stratum" in win.index else ""),
            "raw_winner": raw.func_name,
            "raw_defined": raw_defined,
            "fallback_used": not raw_defined,
            "inwindow_winner": win.func_name,
            "inwindow_winner_family": wfam,
            "winner_k": int(win.k),
            "winner_fit_class": win.fit_class,
            "winner_horizon": (win.horizon if "horizon" in win.index else ""),
            "tail_nrmse": float(win.tail_nrmse),
            "best_tail_nrmse": float(fam.tail_nrmse.min()),
            "median_tail_nrmse": float(fam.tail_nrmse.median()),
            "winner_rank": wrank,
            "n_ranked": int(len(fam)),
            "n_forms": int(len(fin)),
            "n_forms_fitted": int(len(g)),
            "ratio_to_best": (float(win.tail_nrmse / fam.tail_nrmse.min())
                              if fam.tail_nrmse.min() > 0 else np.nan),
            "beats_median": bool(win.tail_nrmse < fam.tail_nrmse.median()),
            "is_best": bool(wrank == 1),
        })
    return pd.DataFrame(rows)


def _inwindow_report(inw: pd.DataFrame, warm_start: bool) -> list[str]:
    lines = [
        "=" * 72,
        "IN-WINDOW SELECTION  (select on the training window, predict the tail)",
        "=" * 72,
        f"  start: {'WARM (seeded from the full-data fit)' if warm_start else 'COLD'}"
        f"   restarts: {N_RESTARTS_EX}   cuts: {CUTS}",
    ]
    if inw.empty:
        return lines + ["  (no evaluable cells)"]
    n = len(inw)
    chance = float((1.0 / inw.n_ranked).mean())
    n_fb = int(inw.fallback_used.sum()) if "fallback_used" in inw.columns else 0
    lines += [
        f"  cells (dataset x cut): {n}   datasets: {inw.dataset_id.nunique()}",
        f"  RAW selector (min training AICc over every fitted form) undefined on",
        f"  the requested horizon: {n_fb}/{n} windows"
        + (" -> " + ", ".join(f"{r.dataset_label}@{r.cut:g} ({r.raw_winner})"
                              for _, r in inw[inw.fallback_used].iterrows())
           if n_fb else "")
        + ".  Numbers below use the declared fallback (next AICc among forms",
        "  finite on the horizon) on those windows and the raw winner elsewhere.",
        "",
        f"  median tail nRMSE, in-window AICc winner : "
        f"{inw.tail_nrmse.median():.3f}",
        f"  median tail nRMSE, best achievable       : "
        f"{inw.best_tail_nrmse.median():.3f}",
        f"  median tail nRMSE, median function       : "
        f"{inw.median_tail_nrmse.median():.3f}",
        "",
        f"  winner beats the median function : {int(inw.beats_median.sum())}/{n}"
        f"  ({100*inw.beats_median.mean():.0f}%)",
        f"  winner IS the best extrapolator  : {int(inw.is_best.sum())}/{n}"
        f"  ({100*inw.is_best.mean():.0f}%)   chance level "
        f"{100*chance:.0f}% (mean 1/n_ranked over cells)",
        f"  winner more than 2x the best     : "
        f"{int((inw.ratio_to_best > 2).sum())}/{n}"
        f"  ({100*(inw.ratio_to_best > 2).mean():.0f}%)",
        f"  median rank of the winner        : "
        f"{inw.winner_rank.median():.0f} of {inw.n_ranked.median():.0f}"
        f"   (median normalised rank "
        f"{float(((inw.winner_rank - 1) / (inw.n_ranked - 1)).median()):.2f})",
        f"  median ratio winner / best       : {inw.ratio_to_best.median():.2f}x",
        "",
        "  Reading: in-window AICc selection carries real predictive",
        "  information — the winner sits in the top fifth of the library and its",
        "  tail error is a fraction of a typical function's — and it is far from",
        "  an oracle: a few times the best achievable error, on most windows.",
        "  Prediction requires information beyond in-window fit.",
        "",
    ]
    return lines


def _fulldata_report(win_df: pd.DataFrame, full_df: pd.DataFrame) -> list[str]:
    inc = win_df[~win_df["excluded"]]
    cmp = inc[inc["agree"].notna()]
    n_agree = int(cmp["agree"].sum())
    lines = [
        "=" * 72,
        "SECONDARY: full-data AICc winner vs truncated-window fits",
        "=" * 72,
        "  (v1 design, kept for continuity.  The selector here has seen the",
        "   held-out tail, so this is NOT the practitioner's question.)",
        f"  Datasets scored: {len(inc)}",
        f"  full-data AICc winner == extrapolation winner: {n_agree}/{len(cmp)}"
        + (f"  ({100*n_agree/max(len(cmp),1):.0f}%)" if len(cmp) else ""),
        "",
        f"  {'ds':8s} {'n':>4s}  {'AICc winner':16s}  {'extrap winner':16s}  {'agree':5s}",
        "-" * 72,
    ]
    for _, r in inc.iterrows():
        ag = ("yes" if r["agree"] else "NO") if pd.notna(r["agree"]) else "N/A"
        lines.append(f"  {r['dataset_label']:8s} {int(r['n_data']):4d}  "
                     f"{str(r['aicc_winner'] or '—'):16s}  "
                     f"{str(r['extrap_winner'] or '—'):16s}  {ag:5s}")

    # "how far can you trust" — mean tail nRMSE vs cut across datasets
    lines += ["", "=" * 72,
              "Tail error vs training fraction (median tail nRMSE across datasets)",
              "=" * 72]
    if not full_df.empty:
        f2 = full_df[full_df.dataset_id.isin(CORPUS_V2_SET)
                     & full_df.tail_nrmse.notna()]
        for cut in CUTS:
            sub = f2[f2["cut"] == cut]
            lines.append(f"  train={int(cut*100)}% of x-range -> "
                         f"median tail nRMSE = {sub['tail_nrmse'].median():.4f} "
                         f"(over {sub['dataset_id'].nunique()} datasets, "
                         f"{len(sub)} fits)")
    return lines


# ---------------------------------------------------------------------------
# Asymptotic-class extension (consumes the diagnostics collected above)
# ---------------------------------------------------------------------------

RATIO_BINS   = ((1.0, 1.25), (1.25, 1.5), (1.5, np.inf))
N_BOOT       = 2000


def _shape_map() -> dict:
    """dataset_id -> curve_shape letter (R / m / S), from corpus_shape.csv."""
    if not os.path.exists(SHAPE_CSV):
        return {}
    s = pd.read_csv(SHAPE_CSV)
    return {int(r.dataset_id): r.curve_shape for _, r in s.iterrows()}


def _class_extension(diag: pd.DataFrame, sfx: str = "") -> str:
    """Write diagnostics + per-function / per-class summaries; return report text."""
    diag.to_csv(os.path.join(ANALYSIS_DIR, f"extrapolation_diagnostics{sfx}.csv"),
                index=False, float_format="%.6g")

    d = diag[diag["dataset_id"].isin(CORPUS_V2_SET)].copy()
    shapes = _shape_map()
    d["curve_shape"] = d["dataset_id"].map(shapes).fillna("?")
    # class of the cell = REALISED class of that fit (review B2); fall back to
    # the nominal one only where no fit was produced.
    d["cell_class"] = np.where(d["fit_class"].astype(str).str.len() > 0,
                               d["fit_class"], d["func_class"])
    ok = d[d["status"] == "ok"].copy()
    # paired ranks within each (dataset, cut): 1 = best tail prediction there
    ok["rank"] = ok.groupby(["dataset_id", "cut"])["tail_nrmse"] \
                   .rank(method="average")
    ok["n_ranked"] = ok.groupby(["dataset_id", "cut"])["tail_nrmse"] \
                       .transform("size")
    ok["norm_rank"] = np.where(ok["n_ranked"] > 1,
                               (ok["rank"] - 1) / (ok["n_ranked"] - 1), 0.5)
    # catastrophic = evaluable attempt that failed or produced impossible output
    ev = d[d["status"] != "not_evaluable"].copy()
    ev["catastrophic"] = ((ev["status"] != "ok") | ev["pred_negative"]
                          | ev["pred_explosive"])

    def _summarise(group_col):
        rows = []
        for key, g in ok.groupby(group_col):
            e = ev[ev[group_col] == key]
            rows.append({
                group_col: key,
                "n_scored": len(g),
                "n_datasets": g["dataset_id"].nunique(),
                "median_tail_nrmse": g["tail_nrmse"].median(),
                "mean_tail_nrmse": g["tail_nrmse"].mean(),
                "mean_rank": g["rank"].mean(),
                "mean_norm_rank": g["norm_rank"].mean(),
                "n_evaluable": len(e),
                "n_catastrophic": int(e["catastrophic"].sum()),
                "catastrophic_rate": e["catastrophic"].mean() if len(e) else np.nan,
                "n_negative": int(e["pred_negative"].sum()),
                "n_explosive": int(e["pred_explosive"].sum()),
                "n_nonfinite_or_failed": int((e["status"] != "ok").sum()),
            })
        return pd.DataFrame(rows)

    by_func = _summarise("func_name")
    by_func.insert(1, "func_class", by_func["func_name"].map(CLASS_OF))
    by_func = by_func.sort_values("mean_norm_rank")
    by_func.to_csv(os.path.join(ANALYSIS_DIR,
                                f"extrapolation_by_function{sfx}.csv"),
                   index=False, float_format="%.6g")

    by_class = _summarise("cell_class")
    # Bootstrap CI over datasets for the class median of per-dataset mean nRMSE.
    # The POINT ESTIMATE printed beside it must be the same estimand (review A3):
    # median over datasets of the per-dataset mean, not the pooled median.
    rngb = np.random.default_rng(RANDOM_SEED + 3100)
    ds_ids = sorted(ok["dataset_id"].unique())
    per_ds = ok.groupby(["cell_class", "dataset_id"])["tail_nrmse"] \
               .mean().unstack(level=0)
    lo, hi = {}, {}
    for cls in per_ds.columns:
        meds = []
        vals = per_ds[cls]
        for _ in range(N_BOOT):
            sample = vals.loc[rngb.choice(ds_ids, size=len(ds_ids))].dropna()
            if len(sample):
                meds.append(float(sample.median()))
        lo[cls] = float(np.percentile(meds, 2.5)) if meds else np.nan
        hi[cls] = float(np.percentile(meds, 97.5)) if meds else np.nan
    by_class["median_perds_nrmse"] = by_class["cell_class"].map(
        per_ds.median().to_dict())
    by_class["boot_lo"] = by_class["cell_class"].map(lo)
    by_class["boot_hi"] = by_class["cell_class"].map(hi)
    # stratified medians: window content and extrapolation distance
    for w in ("no_peak", "peak_only", "post_peak"):
        by_class[f"median_nrmse_{w}"] = by_class["cell_class"].map(
            ok[ok["window"] == w].groupby("cell_class")["tail_nrmse"]
            .median().to_dict())
    for a, b in RATIO_BINS:
        m = ok[(ok["extrap_ratio"] > a) & (ok["extrap_ratio"] <= b)]
        by_class[f"median_nrmse_r{a}_{'inf' if np.isinf(b) else b}"] = \
            by_class["cell_class"].map(
                m.groupby("cell_class")["tail_nrmse"].median().to_dict())
    # stratification by curve shape (review A3: the circularity, made visible)
    retro = ok[ok["curve_shape"] == "R"]
    nonretro = ok[ok["curve_shape"].isin(("m", "S"))]
    by_class["median_nrmse_retrograde"] = by_class["cell_class"].map(
        retro.groupby("cell_class")["tail_nrmse"].median().to_dict())
    by_class["median_nrmse_nonretrograde"] = by_class["cell_class"].map(
        nonretro.groupby("cell_class")["tail_nrmse"].median().to_dict())
    by_class["norm_rank_retrograde"] = by_class["cell_class"].map(
        retro.groupby("cell_class")["norm_rank"].mean().to_dict())
    by_class["norm_rank_nonretrograde"] = by_class["cell_class"].map(
        nonretro.groupby("cell_class")["norm_rank"].mean().to_dict())
    by_class.to_csv(os.path.join(ANALYSIS_DIR, f"extrapolation_by_class{sfx}.csv"),
                    index=False, float_format="%.6g")
    # The second property: what the fit DOES over the requested horizon
    # (review 2026-09-05 item 6).  Same summariser, keyed on `horizon`.
    if "horizon" in ok.columns:
        by_hz = _summarise("horizon")
        by_hz.to_csv(os.path.join(ANALYSIS_DIR,
                                  f"extrapolation_by_horizon{sfx}.csv"),
                     index=False, float_format="%.6g")
    else:
        by_hz = pd.DataFrame()

    def _cname(c):
        return REALISED_CLASS_NAMES.get(c, CLASS_NAMES.get(c, c))

    out = ["", "=" * 78,
           "REALISED asymptotic class of the truncated fit: tail error and failures",
           "=" * 78,
           "  (class from asymptotics.class_of_fit on the fitted parameters of",
           "   THIS window's fit — not from the function's nominal class)",
           "",
           f"  {'class':40s} {'rank':>5s} {'medER':>6s} {'CI95':>15s} "
           f"{'catastr.':>9s}"]
    for _, r in by_class.sort_values("mean_norm_rank").iterrows():
        cls = r["cell_class"]
        out.append(
            f"  {cls:3s} {_cname(cls)[:35]:35s} {r['mean_norm_rank']:5.2f} "
            f"{r['median_perds_nrmse']:6.3f} "
            f"[{r['boot_lo']:5.3f}, {r['boot_hi']:5.3f}] "
            f"{int(r['n_catastrophic']):4d}/{int(r['n_evaluable']):4d}")
    out += ["",
            "  (rank = mean paired normalised rank in [0,1], 0 = best in its",
            "   window — the PRIMARY column, immune to class membership counts;",
            "   medER and CI95 are the same estimand: the median over datasets of",
            "   each dataset's mean tail nRMSE in that class;",
            "   catastrophic = fit/NaN failure, negative or explosive tail)",
            "",
            f"  Stratified by curve shape ({len(set(retro.dataset_id))} retrograde"
            f" vs {len(set(nonretro.dataset_id))} non-retrograde datasets):",
            "  the class ranking on this corpus is partly a statement ABOUT the",
            "  corpus — 25 of 32 curves decline, so declining classes are favoured.",
            "",
            f"  {'class':6s} {'rank R':>8s} {'rank m/S':>9s} "
            f"{'medER R':>9s} {'medER m/S':>10s}"]
    for _, r in by_class.sort_values("mean_norm_rank").iterrows():
        def _f(v, w=8):
            return f"{v:{w}.3f}" if pd.notna(v) else " " * (w - 1) + "—"
        out.append(f"  {r['cell_class']:6s} {_f(r['norm_rank_retrograde'])} "
                   f"{_f(r['norm_rank_nonretrograde'], 9)} "
                   f"{_f(r['median_nrmse_retrograde'], 9)} "
                   f"{_f(r['median_nrmse_nonretrograde'], 10)}")
    if len(by_hz):
        out += ["", "  Finite-horizon behaviour of the SAME fits over the requested",
                "  horizon (x_cut, x_max] — the property the tail statistic",
                "  actually measures (exact limit class above, horizon here):",
                f"  {'behaviour':12s} {'n':>5s} {'rank':>5s} {'medER':>6s}"]
        for _, r in by_hz.sort_values("mean_norm_rank").iterrows():
            out.append(f"  {str(r['horizon']):12s} {int(r['n_scored']):5d} "
                       f"{r['mean_norm_rank']:5.2f} {r['median_tail_nrmse']:6.3f}"
                       f"   {HORIZON_LABELS.get(r['horizon'], '')}")
    out += ["", "  Best functions by paired within-dataset rank:"]
    for _, r in by_func.head(8).iterrows():
        out.append(f"    {r['func_name']:16s} (nominal {r['func_class']})  "
                   f"norm-rank {r['mean_norm_rank']:.2f}  "
                   f"median nRMSE {r['median_tail_nrmse']:.3f}")
    return "\n".join(out) + "\n"


def rebuild_inwindow(sfx: str = "") -> pd.DataFrame:
    """Recompute extrapolation_inwindow{sfx}.csv and refresh the report.

    The in-window table is a pure function of extrapolation_full{sfx}.csv, so
    a change to the ranking rule (task 2: rank families, not forms) does not
    need the fits re-run.  The report text is rebuilt from the three stored
    frames so the .txt never disagrees with the .csv beside it.

    CAVEAT: the stored frame is written with float_format="%.6g", so a
    quantity computed here from two already-rounded columns can differ from
    the same quantity computed by main() in the last significant digit --
    `ratio_to_best` on 30 of 89 cells, `median_tail_nrmse` on a couple.  No
    winner, rank, n_ranked or boolean is affected, and no macro moves, but a
    FULL RUN is authoritative and its output should be the one committed
    (PLAN_FINAL_CHECKS_2026-09 task 7 verified this and adopted it).
    """
    full = pd.read_csv(os.path.join(ANALYSIS_DIR,
                                    f"extrapolation_full{sfx}.csv"))
    inw = _inwindow_table(full)
    inw.to_csv(os.path.join(ANALYSIS_DIR, f"extrapolation_inwindow{sfx}.csv"),
               index=False, float_format="%.6g")
    # Splice the in-window section back into the report, and ONLY that
    # section: the secondary and per-class sections are built from in-memory
    # frames in main() and do not survive a CSV round trip byte for byte
    # (float_format, empty-vs-NaN), so rebuilding them here would put drift
    # into the archive that a full run would not produce.
    rp = os.path.join(ANALYSIS_DIR, f"extrapolation_report{sfx}.txt")
    if os.path.exists(rp):
        body = open(rp).read()
        marker = "SECONDARY: full-data AICc winner"
        if marker in body:
            tail_start = body.rfind("=" * 72, 0, body.index(marker))
            head = "\n".join(_inwindow_report(inw, warm_start=sfx == "_warm"))
            with open(rp, "w") as fh:
                fh.write(head + "\n" + body[tail_start:])
    print(f"  rebuilt extrapolation_inwindow{sfx}.csv "
          f"({len(inw)} cells, median n_ranked {inw.n_ranked.median():.0f})")
    return inw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--paper-figure", action="store_true",
                    help="build paper Figure 3 (in-window rank vs tail error, "
                         "plus the ladder-P regret panel) from the stored "
                         "tables; implemented in paper/fig3_extrapolation.py "
                         "so it shares paper/figstyle.py with the other "
                         "paper figures")
    ap.add_argument("--rebuild-inwindow", action="store_true",
                    help="recompute the in-window tables and reports from the "
                         "stored extrapolation_full*.csv without refitting")
    ap.add_argument("--warm", action="store_true",
                    help="seed each truncated fit with the full-data parameters "
                         "(the pre-2026-09 behaviour; leaks the held-out tail "
                         "into the optimiser start)")
    ap.add_argument("--suffix", default="",
                    help="suffix for the output filenames (sensitivity runs)")
    ap.add_argument("--seed-offset", type=int, default=3000,
                    help="offset added to config.RANDOM_SEED for the restart "
                         "generator (3000 = the reported benchmark)")
    a = ap.parse_args()
    if a.paper_figure:
        import runpy
        here = os.path.dirname(os.path.abspath(__file__))
        runpy.run_path(os.path.join(here, "paper", "fig3_extrapolation.py"),
                       run_name="__main__")
    elif a.rebuild_inwindow:
        import glob
        for path in sorted(glob.glob(os.path.join(
                ANALYSIS_DIR, "extrapolation_full*.csv"))):
            base = os.path.basename(path)[len("extrapolation_full"):-len(".csv")]
            if base == "_peak":       # ladder P has its own consumers
                continue
            rebuild_inwindow(base)
    else:
        main(warm_start=a.warm, out_suffix=a.suffix, seed_offset=a.seed_offset)
