"""
study_common.py — shared machinery for the Phase C studies
(docs/PLAN_NASCH_REVISIT.md C2-C6).

Provides sim-module loading (spawn-safe, cached per process) and library
fitting in the two conventions used by the suite:
  - fit_library():           SSE-form AICc (unknown variance) via fit_all.fit_one
  - fit_library_weighted():  chi2-form AICc with known per-point sigma
                             (same convention as benchmarks/ds22_sysbench/compare_ds22.py)
"""
import importlib.util
import os
import sys
import warnings

import numpy as np

STUDIES = os.path.dirname(os.path.abspath(__file__))
SIMS = os.path.dirname(STUDIES)
ROOT = os.path.dirname(SIMS)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SIM_PATHS = {
    "nasch":  os.path.join(SIMS, "nasch", "nasch_traffic.py"),
    "vdr":    os.path.join(SIMS, "nasch_vdr", "nasch_vdr.py"),
    "krauss": os.path.join(SIMS, "nasch_krauss", "nasch_krauss.py"),
}

_sim_cache = {}


def load_sim(key):
    if key not in _sim_cache:
        spec = importlib.util.spec_from_file_location(f"sim_{key}", SIM_PATHS[key])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _sim_cache[key] = mod
    return _sim_cache[key]


def summary_stats(vals):
    """(mean, sample std, sem) of a list."""
    n = len(vals)
    mean = sum(vals) / n
    std = (sum((v - mean) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return mean, std, std / n ** 0.5


def fit_library(x, y, ds_id, rng, funcs=None):
    """SSE-form AICc fits of the (full) function library.

    Returns a list of dicts sorted by AICc (converged, finite-AICc fits first),
    each: {func, display, aicc, r2, sse, params, converged}.
    """
    from functions import FUNCTION_REGISTRY
    from fit_all import prepare_xy, fit_one

    out = []
    for func in (funcs or FUNCTION_REGISTRY):
        x_fit, y_fit = prepare_xy(np.asarray(x, float), np.asarray(y, float),
                                  func, ds_id=ds_id)
        if len(x_fit) <= func.n_params:
            continue
        r = fit_one(ds_id, func, x_fit, y_fit, rng)
        out.append(dict(func=func.name, display=func.display_name,
                        aicc=r.aicc, r2=r.r2, sse=r.sse,
                        params=(list(r.params) if r.params is not None else None),
                        converged=r.converged))
    ok = [d for d in out if d["converged"] and d["aicc"] is not None
          and np.isfinite(d["aicc"])]
    rest = [d for d in out if d not in ok]
    ok.sort(key=lambda d: d["aicc"])
    return ok + rest


def chi2_aicc(chi2, n, k):
    """AICc of a chi^2-form fit with a KNOWN per-point sigma.

    Likelihood: independent Gaussians with the given sigma_i, so
    -2 ln L = chi^2 + const and the estimated parameters are the k
    mean-function parameters ONLY (no variance is estimated: K = k, unlike
    metrics.information_criteria where sigma^2 is fitted and K = k + 1).
    AIC = chi^2 + 2k.  The small-sample term 2k(k+1)/(n-k-1) is the generic
    Sugiura/Hurvich-Tsai correction applied with K = k; it is not exact for
    this likelihood and is kept for continuity with the unweighted ranking.
    Its size (< 2 for k <= 4 at n >= 20) is orders of magnitude below the
    chi^2 differences the weighted studies report, so no weighted winner in
    this project depends on it (verified by re-ranking without the term:
    c6/c7/LMAPF A2 rankings unchanged).
    The sigma_i are themselves replicate estimates (s.e.m. over n_rep seeds),
    so "known" is an approximation; the studies say so.
    """
    if chi2 is None or not np.isfinite(chi2) or n <= k + 1:
        return np.nan
    return float(chi2 + 2 * k + 2 * k * (k + 1) / (n - k - 1))


def fit_library_weighted(x, y, sigma, ds_id, rng, n_restarts=50, funcs=None):
    """chi2-form AICc with known sigma: AIC = chi2 + 2k (see chi2_aicc).

    Returns a list of dicts sorted by AICc: {func, display, aicc, chi2,
    red_chi2, r2, params}.

    sigma handling: a non-positive or non-finite sigma (a point whose
    replicates were identical, e.g. flow exactly zero at jam density) cannot
    enter chi^2.  Such points get the MEDIAN of the positive sigmas of the same
    curve — the generative assumption being that their true scatter is typical
    of the curve, not zero.  The number of replaced points is returned in
    every entry as `n_sigma_replaced` so a study can report it.
    """
    from functions import FUNCTION_REGISTRY
    from fit_all import prepare_xy, get_p0, scale_p0, random_restarts, REL_DIFF_STEP
    from metrics import compute_metrics
    from scipy.optimize import curve_fit

    x = np.asarray(x, float); y = np.asarray(y, float)
    sigma = np.asarray(sigma, float)
    bad = ~(np.isfinite(sigma) & (sigma > 0))
    n_sigma_replaced = int(bad.sum())
    sigma = np.where(~bad, sigma,
                     np.nanmedian(sigma[~bad]) if np.any(~bad) else 1.0)

    out = []
    for func in (funcs or FUNCTION_REGISTRY):
        x_fit, y_fit = prepare_xy(x, y, func, ds_id=ds_id)
        if len(x_fit) <= func.n_params + 1:
            continue
        # prepare_xy may drop points (e.g. x<=0); align sigma by matching x
        sig = sigma[np.isin(x, x_fit)] if len(x_fit) != len(x) else sigma
        n, k = len(x_fit), func.n_params

        if func.linear_bases is not None:
            # weighted linear least squares
            with np.errstate(all="ignore"):
                A = np.column_stack([b(x_fit).astype(float) for b in func.linear_bases])
            valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y_fit)
            if valid.sum() <= k + 1:
                continue
            Aw = A[valid] / sig[valid, None]
            yw = y_fit[valid] / sig[valid]
            params, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
            with np.errstate(all="ignore"):
                yp = func.func(x_fit, *params)
            chi2 = float(np.sum(((y_fit[valid] - yp[valid]) / sig[valid]) ** 2))
            nn = int(valid.sum())
            aicc = chi2_aicc(chi2, nn, k)
            m = compute_metrics(y_fit, yp, k, allow_masked=True)
            out.append(dict(func=func.name, display=func.display_name,
                            aicc=aicc, chi2=chi2, red_chi2=chi2 / max(nn - k, 1),
                            r2=m.get("r2"), params=list(params),
                            n_sigma_replaced=n_sigma_replaced))
            continue

        p0 = scale_p0(get_p0(ds_id, func.name), func.name, x_fit, y_fit)
        cands = [p0] + random_restarts(p0, func.name, n_restarts, 3.0, rng)
        cf = dict(f=func.func, xdata=x_fit, ydata=y_fit, sigma=sig,
                  absolute_sigma=True, maxfev=5000)
        if func.bounds is not None:
            # relative finite-difference steps (audit 2026-09-22 A1); the
            # sigma-weighted residuals are already O(1)
            cf["bounds"], cf["method"] = func.bounds, "trf"
            cf["diff_step"] = REL_DIFF_STEP
        else:
            cf["method"] = "lm"
        best = None
        best_chi2 = np.inf
        for c in cands:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt, _ = curve_fit(p0=c, **cf)
                with np.errstate(all="ignore"):
                    yp = func.func(x_fit, *popt)
                mask = np.isfinite(yp)
                # Reject NaN-masking fits outright (review B6): a parameter
                # vector whose prediction is non-finite at ANY point would have
                # its chi2 computed over a smaller support and could win the
                # weighted ranking unfairly.  Common support or nothing.
                if mask.sum() < len(y_fit) or mask.sum() <= k + 1:
                    continue
                chi2 = float(np.sum(((y_fit[mask] - yp[mask]) / sig[mask]) ** 2))
                if np.isfinite(chi2) and chi2 < best_chi2:
                    nn = int(mask.sum())
                    aicc = chi2_aicc(chi2, nn, k)
                    m = compute_metrics(y_fit, yp, k)
                    best_chi2 = chi2
                    best = dict(func=func.name, display=func.display_name,
                                aicc=aicc, chi2=chi2,
                                red_chi2=chi2 / max(nn - k, 1),
                                r2=m.get("r2"), params=list(popt),
                                n_sigma_replaced=n_sigma_replaced)
            except Exception:
                continue
        if best is not None:
            out.append(best)
    out.sort(key=lambda d: (not np.isfinite(d["aicc"]), d["aicc"]))
    return out


def format_ranking(ranked, top=5, weighted=False):
    lines = []
    for d in ranked[:top]:
        if d.get("aicc") is None or not np.isfinite(d.get("aicc", np.nan)):
            continue
        extra = (f"red_chi2={d['red_chi2']:9.3g}" if weighted
                 else f"R2={d['r2']:.4f}" if d.get("r2") is not None else "")
        lines.append(f"    {d['func']:<16} AICc={d['aicc']:10.1f}  {extra}")
    return "\n".join(lines)
