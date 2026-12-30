"""
fit_all.py — Main fitting orchestration.

Usage:
    python3 fit_all.py

Fits all 26 functions to all 33 datasets using scipy.optimize.curve_fit
with multiple random restarts and a differential_evolution fallback.

Data are cleaned once at load (clean_dataset drops x <= 0 / non-finite rows)
so every function is fitted to the identical point set per dataset, keeping
cross-function AICc comparisons valid.

Output structure:
    results/
      plots/
        per_dataset/ds{N:02d}/  — 26 individual PNGs (one per function)
        summary_per_dataset/    — 33 summary PNGs (grids)
        overview/               — r2_heatmap.png, best_fits.png
      metrics/
        all_metrics.csv         — 858 rows (one per dataset × function)
        best_fits.csv           — 33 rows (best function per dataset)
      params/
        fitted_params.json      — nested dict: ds → func → params/metrics
        fitted_params.csv       — flat version of the above
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from math import isnan, isinf

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, differential_evolution, least_squares

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import (
    BASE_DIR, DATASET_DIR, RESULTS_DIR, N_DATASETS,
    DATASET_LABELS, DATASET_Y_LABELS, DATASET_DESCRIPTIONS,
    DEFAULT_P0, DATASET_P0_OVERRIDES, DE_BOUNDS, PARAM_BOUNDS,
    scaled_de_bounds,
    N_RESTARTS, RESTART_SPREAD, MAX_FEVAL,
    DE_MAXITER, DE_POPSIZE, DE_TOL,
    RANDOM_SEED, SUPPLIED_DIR, GENERATED_DIR, DE_TRIGGER_R2,
)
from functions import FUNCTION_REGISTRY, FUNCTION_MAP, FUNC_COLORS
from metrics import FitResult, compute_metrics, summarize_dataset
from plot_utils import (
    plot_individual, plot_summary_dataset,
    plot_r2_heatmap, plot_best_fits_summary,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def clean_dataset(x: np.ndarray, y: np.ndarray,
                  ds_id=None, verbose: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Enforce one common support per dataset.

    Drops non-finite rows and rows with x <= 0 *once*, for every function, so
    that all models are fitted to the identical point set and cross-function
    AICc comparisons are valid.  The x <= 0 points in the corpus (ds07 x=-0.0077,
    ds14 (0,0)) are digitization artifacts of the origin, not real observations.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0)
    if verbose and not keep.all():
        dropped = [(float(a), float(b)) for a, b, k in zip(x, y, keep) if not k]
        pts = ", ".join(f"({a:.5g}, {b:.5g})" for a, b in dropped)
        tag = f"ds{ds_id}" if ds_id is not None else "dataset"
        print(f"  [clean] {tag}: dropped {len(dropped)} row(s) with x<=0 or "
              f"non-finite: {pts}")
    return x[keep], y[keep]


def load_dataset(ds_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Load the corpus CSV for ds_id, clean it, and return (x, y) arrays.

    Looks in datasets/digitized/ first, then datasets/supplied/ (exact values
    provided by the original authors, e.g. the LMAPF-R2 curves ds35-ds40).
    A y_sd column, where present, is ignored here and used by the weighted
    analyses via the source CSV.
    """
    path = os.path.join(DATASET_DIR, f"{ds_id}.csv")
    if not os.path.exists(path):
        path = os.path.join(SUPPLIED_DIR, f"{ds_id}.csv")
    if not os.path.exists(path):
        # our own generated data registered as a numbered dataset (e.g. ds41,
        # the ARGoS stick-pulling envelope)
        path = os.path.join(GENERATED_DIR, f"{ds_id}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"dataset {ds_id}: no {ds_id}.csv in datasets/digitized, supplied or "
            "generated" + (" -- the LMAPF curves ds35-ds40 were supplied by their "
                           "authors and are withheld from the public release"
                           if 35 <= ds_id <= 40 else ""))
    df   = pd.read_csv(path)
    df.columns = df.columns.str.strip()   # tolerate "x, y" headers with spaces
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    return clean_dataset(x, y, ds_id=ds_id)


# ---------------------------------------------------------------------------
# Initial parameter preparation
# ---------------------------------------------------------------------------

def get_p0(ds_id: int, func_name: str, allow_overrides: bool = True) -> np.ndarray:
    """Return the starting parameter vector for this (dataset, function) pair.

    allow_overrides=False ignores DATASET_P0_OVERRIDES, the hand-tuned seeds
    that were found on the FULL curve.  Every validation fitter (truncation
    ladders, hold-out, model averaging, noise sweeps) passes False so that no
    information from held-out points reaches the optimiser, not even a seed
    (review 2026-09-05 item 3).  The full-curve campaign in fit_all.main keeps
    the overrides: there the whole curve is training data.
    """
    if allow_overrides:
        overrides = DATASET_P0_OVERRIDES.get(ds_id, {})
        if func_name in overrides:
            return overrides[func_name].copy()
    return DEFAULT_P0[func_name].copy()


def effective_overrides(ds_id: int, x: np.ndarray, y: np.ndarray) -> list[str]:
    """The functions whose hand-tuned seed for ds_id actually reaches the
    optimiser.  scale_p0 rewrites most parameters from the data, so for many
    functions (every gumbel override, for example) the override and the
    default seed scale to the same start and the override is inert.  Counting
    registered overrides therefore overstated how many fits depend on a hand
    seed (audit 2026-09-22 A7)."""
    out = []
    for name, p in DATASET_P0_OVERRIDES.get(ds_id, {}).items():
        a = scale_p0(np.asarray(p, float).copy(), name, x, y)
        b = scale_p0(DEFAULT_P0[name].copy(), name, x, y)
        if not np.allclose(a, b, rtol=1e-12, atol=0.0, equal_nan=True):
            out.append(name)
    return sorted(out)


def scale_p0(p0: np.ndarray, func_name: str,
             x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Rescale default initial parameters to the data's magnitude.

    For functions where the default p0 was tuned to large-scale data
    (e.g. dataset 8 has y ~ 0.003 but default f.a7 = 165), this
    dramatically improves convergence.

    Strategy per function
    ----------------------
    gunther :  scale c1 to y_max; keep a1, b1 (dimensionless)
    hamann  :  scale a2 to y_max/x_max; keep b2 (shape), c2 (decay rate)
    hamel   :  scale b3 ≈ 1/y_max (since hamel → 1/(b3·x) for large x)
    electrolyte / electrolyte2 : scale a ≈ y_max / x_max
    hayes   :  peak ≈ 1/(2*sqrt(a6*b6)) at x = sqrt(a6/b6);
               set a6 ≈ x_med, b6 ≈ 1/(y_max * x_med)
    f       :  peak of a7·x·exp(-b7·x) at x=1/b7, height=a7/(b7·e)
               → b7 = 1/x_peak (≈ 1/x_median), a7 = y_max * b7 * e
    g       :  use lstsq to solve exactly (this function is linear)
    gumbel  :  set mu = x at max(y), beta = x_range/6, c9 ≈ y_max * beta
    """
    p = p0.copy()
    y_max  = float(np.max(np.abs(y))) if len(y) > 0 else 1.0
    x_max  = float(np.max(x))         if len(x) > 0 else 1.0
    x_min  = float(np.min(x[x > 0]))  if np.any(x > 0) else 1.0
    x_med  = float(np.median(x[x > 0])) if np.any(x > 0) else x_max / 2.0
    x_peak = x[np.argmax(y)] if len(y) > 0 else x_med

    if y_max == 0 or not np.isfinite(y_max):
        return p

    if func_name == "gunther":
        # p = [a1, b1, c1]; scale c1 to y_max
        p[2] = y_max
    elif func_name == "hamann":
        # p = [a2, b2, c2]; scale a2 so that a2 * x_med^b2 ≈ y_max
        b2 = p[1]
        if x_med > 0 and abs(b2) < 10:
            try:
                p[0] = y_max / (x_med ** b2)
            except Exception:
                p[0] = y_max
        else:
            p[0] = y_max
        # Scale c2: peaked data → put hamann peak at x_peak (peak at x = -b/c);
        #           saturation data (peak near end) → gentle half-life at x_max
        if x_peak < 0.85 * x_max:
            p[2] = -b2 / max(x_peak, 1e-9)
        else:
            p[2] = -np.log(2.0) / max(x_max, 1e-9)
    elif func_name == "hamel":
        # hamel = (1-exp(-a3·x²))/(b3·x); peak at x* = sqrt(1.25/a3)
        # Set peak at x_peak: a3 = 1.25/x_peak²
        # At peak: hamel ≈ 0.713/(b3·x_peak) → b3 = 0.713/(y_max·x_peak)
        a3 = 1.25 / max(x_peak ** 2, 1e-300)
        b3 = 0.713 / max(y_max * x_peak, 1e-300)
        p[0] = max(a3, 1e-300)
        p[1] = max(b3, 1e-300)
    elif func_name in ("electrolyte", "electrolyte2"):
        # Dominant term a*x; a ≈ y_max / x_max
        p[0] = y_max / max(x_max, 1e-9)
        # b: secondary correction; keep small
        p[1] = abs(p[0]) * 0.01
        if func_name == "electrolyte2" and len(p) > 2:
            p[2] = abs(p[0]) * 0.0001
    elif func_name == "hayes":
        # Peak of x/(a+b·x²) at x=sqrt(a/b), height = 1/(2*sqrt(a·b))
        # Set peak location ≈ x_peak, peak height ≈ y_max
        # → a/b = x_peak², 1/(2*sqrt(ab)) = y_max
        # → sqrt(ab) = 1/(2*y_max) → ab = 1/(4*y_max²)
        # → b = 1/(4*y_max²) / a; with a = x_peak²*b → b² = 1/(4*y_max²*x_peak²)
        # → sqrt(a·b) = 1/(2·y_max) and a = x_peak²·b → x_peak·b = 1/(2·y_max)
        # → b = 1/(2·y_max·x_peak).  (Until 5 Sep 2026 this squared the
        #   right-hand side — review 2026-09-05 item 16; the archived Hayes
        #   fits were refit from the corrected start and compared.)
        if x_peak > 0 and y_max > 0:
            b6 = 1.0 / (2.0 * y_max * x_peak)
            a6 = x_peak ** 2 * b6
            p[0] = max(a6, 1e-9)
            p[1] = max(b6, 1e-9)
    elif func_name == "f":
        # f(x) = a7·x·exp(-b7·x); peak at x=1/b7, height=a7/(b7·e)
        # → b7 = 1/x_peak, a7 = y_max * b7 * e
        b7 = 1.0 / max(x_peak, 1e-9)
        a7 = y_max * b7 * np.e
        p[0] = max(a7, 1e-9)
        p[1] = max(b7, 1e-9)
    elif func_name == "g":
        # Linear model — solved exactly by lstsq; just return zeros as placeholder
        pass  # fit_one handles this with lstsq
    elif func_name == "gumbel":
        x_range = x_max - float(np.min(x))
        beta = max(x_range / 6.0, 1e-6)
        mu   = float(x_peak)
        # At mode x=mu: gumbel = (c9/β)·exp(-1) → c9 = y_max·β·e
        c9   = max(y_max * beta * np.e, 1e-9)
        p[0] = beta
        p[1] = mu
        p[2] = c9
    elif func_name == "power_law":
        # Estimate a, b via log-log regression (only for x>0, y>0)
        mask = (x > 0) & (y > 0)
        if mask.sum() > 2:
            lx = np.log(x[mask])
            ly = np.log(y[mask])
            A  = np.column_stack([np.ones_like(lx), lx])
            coef, _, _, _ = np.linalg.lstsq(A, ly, rcond=None)
            p[0] = max(np.exp(coef[0]), 1e-300)
            p[1] = float(coef[1])
        else:
            p[0] = y_max
            p[1] = 1.0
    elif func_name == "amdahl":
        # Half-saturation at x_med: (1-alpha)/alpha ≈ x_med → alpha ≈ 1/(1+x_med)
        # Asymptote σ/α ≈ y_max → σ = y_max * alpha
        alpha = 1.0 / max(1.0 + x_med, 1e-9)
        sigma = y_max * alpha
        p[0] = max(sigma, 1e-300)
        p[1] = min(max(alpha, 0.0), 1.0)
    elif func_name == "mm":
        p[0] = y_max   # Vmax ≈ y_max
        p[1] = x_med   # Km: half-saturation at median x
    elif func_name == "neg_exp":
        p[0] = y_max
        p[1] = max(1.0 / x_med, 1e-9)   # so that f(x_med) ≈ 0.63 * y_max
    elif func_name == "hill":
        p[0] = y_max   # Vmax
        p[1] = x_med   # K (half-saturation)
        p[2] = 2.0     # Hill coefficient: start cooperative
    elif func_name == "logistic":
        x_range = x_max - float(np.min(x))
        p[0] = y_max                              # L (upper asymptote)
        p[1] = max(6.0 / max(x_range, 1e-9), 1e-9)  # k: covers range in ~6 units
        p[2] = float(x_peak)                     # x0: inflection near peak
    elif func_name == "gompertz":
        p[0] = y_max                              # a (upper asymptote)
        p[2] = max(3.0 / max(x_med, 1e-9), 1e-9) # c (growth rate)
        p[1] = max(np.exp(p[2] * x_peak), 1e-9)  # b = exp(c * x_inflection)
    elif func_name == "weibull":
        p[0] = y_max   # a (upper asymptote)
        p[1] = x_med   # b (scale parameter)
        p[2] = 1.5     # c (shape: >1 gives sigmoidal onset)
    elif func_name == "double_power":
        # peak of a·x^b/(1+(x/K)^c) at x_peak ≈ K·(b/(c-b))^(1/c)
        # → set K ≈ x_peak, b≈1.5, c≈3, a from y_max
        p[2] = max(x_peak, 1e-9)           # K near peak
        p[1] = 1.5                          # moderate growth exponent
        p[3] = 3.0                          # moderate suppression sharpness
        # at peak: f ≈ a·K^b / 2 ≈ y_max
        p[0] = max(y_max * 2.0 / max(x_peak ** 1.5, 1e-9), 1e-9)
    elif func_name == "gen_hamann":
        # If d ≠ 1 the p0 came from a dataset-specific override targeting the
        # small-d basin; preserve it exactly — do NOT rescale.
        if abs(p[3] - 1.0) > 0.01:
            pass  # custom seed: keep all four params unchanged
        else:
            # Default d=1 path: scale a and c to the data
            b_val = p[1]
            if x_med > 0 and abs(b_val) < 10:
                try:
                    p[0] = y_max / (x_med ** b_val)
                except Exception:
                    p[0] = y_max
            else:
                p[0] = y_max
            # Scale c: peaked data → put peak at x_peak (d=1, peak at x=-b/c);
            #          saturation data (peak near end) → gentle half-life at x_max
            if x_peak < 0.85 * x_max:
                p[2] = -b_val / max(x_peak, 1e-9)
            else:
                p[2] = -np.log(2.0) / max(x_max, 1e-9)
            p[3] = 1.0                      # d=1 starts at hamann
    elif func_name == "planck":
        # If b differs substantially from default (2.0) the p0 came from a
        # dataset-specific override; preserve it exactly.
        if abs(p[1] - 2.0) > 0.5:
            pass  # custom seed: keep all three params unchanged
        else:
            # Default: c·x_peak ≈ 2 (near onset of overhead)
            c_est = 2.0 / max(x_peak, 1e-9)
            b_val = p[1]
            p[2] = max(c_est, 1e-7)
            p[0] = max(y_max * np.exp(c_est * x_peak) / max(x_peak ** b_val, 1e-9), 1e-9)
    elif func_name == "richards":
        # p = [L, k, x0, nu]; start as standard logistic (nu=1)
        x_range = x_max - float(np.min(x))
        p[0] = y_max                                    # L ≈ upper asymptote
        p[1] = max(6.0 / max(x_range, 1e-9), 1e-9)    # k: covers range in ~6 units
        p[2] = float(x_peak)                            # x0: inflection near peak
        p[3] = 1.0                                      # nu=1: start as logistic
    elif func_name == "lognormal_peak":
        # p = [a, mu, sigma]; peak at x = exp(mu - sigma^2)
        # If sigma > 1 the p0 came from a dataset-specific override targeting a
        # peak outside the data range (e.g. monotone-declining datasets); preserve it.
        if p[2] > 1.0:
            pass  # custom wide-sigma seed: keep all three params unchanged
        else:
            # Default: mu ≈ log(x_peak), moderate sigma
            p[0] = y_max
            p[1] = float(np.log(max(x_peak, 1e-9)))
            p[2] = 0.5   # moderate log-scale width
    elif func_name == "gamma_peak":
        # p = [a, b, c]; peak at x_peak = b/c → c = b/x_peak
        b_val = p[1]   # keep shape parameter
        c_val = b_val / max(x_peak, 1e-9)
        # Height at peak = a * x_peak^b * exp(-b); → a = y_max * exp(b) / x_peak^b
        p[0] = max(y_max * np.exp(b_val) / max(x_peak ** b_val, 1e-9), 1e-9)
        p[2] = max(c_val, 1e-9)
    elif func_name == "sqrt_affine":
        # p = [a, b, c, d]; (a+sqrt(b+c·x))·(d+x) ≈ sqrt(c·x)·x for large x
        # → sqrt(c·x_max)·x_max ≈ y_max; b = c·x_med keeps the inner shift
        # at data scale (and b + c·x > 0 over the whole support)
        c_val = (y_max / max(x_max, 1e-9)) ** 2 / max(x_max, 1e-9)
        p[0] = 0.0
        p[1] = max(c_val * x_med, 1e-9)
        p[2] = c_val
        p[3] = 0.0
    elif func_name in ("gen_lamb_oseen", "gen_planck"):
        # p = [a, b, K, d].  Start from b=1 and the default d (2 for the
        # Lamb-Oseen case, 1 for the Planck case).  The maximum sits at
        # K·u*^(1/d) with u* ~ 1.26 (gen_lamb_oseen, b=1, d=2) or ~ 1.59
        # (gen_planck, b=d=1); put it at the data's peak, and a so that
        # f(K) = a K^b · frac(1) ~ y_max.
        b_val = p[1]
        if func_name == "gen_lamb_oseen":
            k_val = x_peak / 1.12
            frac1 = 1.0 - np.exp(-1.0)          # (1 - e^-1)/1
        else:
            k_val = x_peak / 1.59
            frac1 = 1.0 / (np.e - 1.0)          # 1/(e - 1)
        p[2] = max(k_val, 1e-9)
        p[0] = max(y_max / (frac1 * max(p[2] ** b_val, 1e-300)), 1e-300)
    elif func_name in ("hill_survival", "weibull_survival"):
        # p = [C, b, K, d, L]: activation half-way at K = x_peak/2, survival
        # e^{-0.3} at the peak (L = 1.5 x_peak), C so that f(x_peak) = y_max.
        from functions import FUNCTION_MAP as _FM
        p[2] = max(0.5 * x_peak, 1e-9)
        p[4] = max(1.5 * x_peak, 1e-9)
        p[0] = 1.0
        shape = float(_FM[func_name].func(np.array([max(x_peak, 1e-9)]), *p)[0])
        p[0] = max(y_max / shape, 1e-300) if np.isfinite(shape) and shape > 0 else y_max
    elif func_name == "broken_power":
        # p = [A, x0, p, q]: break at the data's peak, height y_max
        p[0] = max(y_max, 1e-300)
        p[1] = max(float(x_peak), 1e-9)
    elif func_name == "floor_double_power":
        # p = [y0, a, b, K, c]: y0 from the first (smallest-x) point, K at the
        # peak, a so that f(K) = y0 + a K^b / 2 ~ y_max.  A curve that starts
        # near its maximum starts from its minimum instead.
        y_first = float(y[np.argmin(x)]) if len(y) > 0 else 0.0
        if y_first > 0.9 * y_max:
            y_first = float(np.min(y))
        p[0] = max(y_first, 1e-3 * y_max)
        p[3] = max(float(x_peak), 1e-9)
        p[1] = max(2.0 * (y_max - p[0]) / max(p[3] ** p[2], 1e-300), 1e-300)
    elif func_name == "double_gompertz":
        # p = [a, b, c]; plateau ≈ a for small |b|; collapse where
        # e^(c·x) ~ ln(1/|b|) → with b=-0.02, put it at ~2/3 of the range:
        # c ≈ ln(ln(50)) / (0.67·x_max) ≈ 2/x_max
        p[0] = max(y_max, 1e-9)
        p[1] = -0.02
        p[2] = 2.0 / max(x_max, 1e-9)

    return p


def random_restarts(p0_scaled: np.ndarray, func_name: str,
                    n: int, spread: float,
                    rng: np.random.Generator) -> list[np.ndarray]:
    """
    Generate n random perturbations of p0_scaled.

    Positive parameters are perturbed in log-space (multiplicative noise).
    Sign-free parameters are perturbed in linear space.

    Restarts are clipped to the CURVE_FIT box (config.PARAM_BOUNDS, i.e.
    func.bounds), not to the DE search box (review B7).  DE_BOUNDS is a
    deliberately narrow region for the global-search fallback; using it to clip
    restarts pinned every one of the 50 starts to the same wall whenever the
    archived optimum lay outside it (gen_hamann a, rate parameters on the
    small-x datasets, gunther b1), leaving only the seed informative.  Functions
    with bounds=None (the LM path) are now left unclipped, as LM intends.
    DE_BOUNDS is still consulted for the positivity test when there is no
    curve_fit box.

    Returns a list of n parameter vectors (excluding the original p0_scaled).
    """
    candidates = []
    de_bounds = DE_BOUNDS.get(func_name, [])
    clip = PARAM_BOUNDS.get(func_name)          # (lo_list, hi_list) or None

    for _ in range(n):
        p = p0_scaled.copy()
        for j in range(len(p)):
            val = p[j]
            # Determine if this param has a positivity constraint
            if clip is not None and j < len(clip[0]):
                lo = clip[0][j]
            else:
                lo = de_bounds[j][0] if j < len(de_bounds) else -np.inf
            positive_only = lo >= 0

            if positive_only and val > 0:
                # Log-space perturbation: multiply by exp(U[-spread, spread])
                log_perturb = rng.uniform(-spread, spread)
                p[j] = val * np.exp(log_perturb)
            else:
                # Linear perturbation: add Gaussian noise scaled to val
                scale = abs(val) * (np.exp(spread) - 1.0) if val != 0 else 1.0
                p[j] = val + rng.normal(0, scale)

            # Clip to the curve_fit box (never to DE_BOUNDS — review B7)
            if clip is not None and j < len(clip[0]):
                c_lo, c_hi = clip[0][j], clip[1][j]
                p[j] = np.clip(
                    p[j],
                    c_lo + 1e-300 if np.isfinite(c_lo) else -np.inf,
                    c_hi - 1e-300 if np.isfinite(c_hi) else np.inf)

        candidates.append(p)
    return candidates


# ---------------------------------------------------------------------------
# Data preparation per (function, dataset)
# ---------------------------------------------------------------------------

def prepare_xy(x_raw: np.ndarray, y_raw: np.ndarray,
               func, ds_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply domain filters and return the (x, y) arrays to fit."""
    x, y = x_raw.copy(), y_raw.copy()

    # Belt-and-braces: data is already cleaned at load (clean_dataset drops
    # x <= 0 / non-finite once per dataset), so these filters are normally
    # no-ops.  They remain as a guard for callers that pass raw arrays
    # (e.g. the perturbation analysis, which jitters x before fitting).
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    # hamel divides by x; hamann / power_law / hill / log_linear / gen_hamann /
    # planck / double_power / lognormal_peak / gamma_peak take x^b or ln(x).
    if func.name == "hamel" or func.requires_positive_x:
        mask = x > 0
        x, y = x[mask], y[mask]

    return x, y


# ---------------------------------------------------------------------------
# Solver scaling (audit 2026-09-22 A1)
# ---------------------------------------------------------------------------
# SciPy's least-squares tolerances are absolute: gtol = 1e-8 on the gradient
# of the RAW residuals, and the default finite-difference step is
# sqrt(eps) * max(1, |p|), i.e. absolute for |p| < 1.  On a curve with
# y ~ 1e-7 (v1 ds32) the gradient is ~1e-10, so TRF stopped at its first
# evaluation, and on a parameter of size 1e-9 (v1 ds22 gen_hamann c) the
# step is larger than the parameter.  Every fitter therefore works on
# residuals divided by the y-range (uniform sigma: same optimum, and with
# absolute_sigma=False the same covariance) and with steps relative to |p|.

REL_DIFF_STEP = float(np.sqrt(np.finfo(float).eps))


def residual_scale(y: np.ndarray) -> float:
    """The y-range of the fitted points (max |y| for a constant curve, 1 as
    a last resort): the unit the solver measures residuals in."""
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return 1.0
    s = float(np.ptp(y))
    if s > 0:
        return s
    m = float(np.max(np.abs(y)))
    return m if m > 0 else 1.0


def curve_fit_kwargs(func, x: np.ndarray, y: np.ndarray,
                     maxfev: int = MAX_FEVAL) -> dict:
    """curve_fit keywords for `func` on (x, y), free of the units of y and of
    the parameter magnitudes.  Pass p0 separately."""
    cf = dict(f=func.func, xdata=x, ydata=y, maxfev=maxfev, full_output=False,
              sigma=np.full(len(y), residual_scale(y)), absolute_sigma=False)
    if func.bounds is not None:
        cf.update(bounds=func.bounds, method="trf", diff_step=REL_DIFF_STEP)
    else:
        # leastsq (MINPACK lm) already steps relative to |p| (epsfcn)
        cf["method"] = "lm"
    return cf


def scaled_least_squares(func, x: np.ndarray, y: np.ndarray, p0,
                         max_nfev: int = 3000):
    """least_squares from p0 on residuals divided by the y-range, with
    Jacobian-based parameter scaling (x_scale="jac") and relative steps.
    Complements curve_fit from the same start: on large-x curves (v1 ds32,
    x ~ 1e6) curve_fit's unscaled parameter space leaves richards and
    double_power far from their optimum, and this stage reaches it.
    Returns the parameter vector, or None on failure.  Non-finite residuals
    are penalised, never masked."""
    from nesting import interior_start
    s = residual_scale(y)

    def resid(p):
        with np.errstate(all="ignore"):
            r = (func.func(x, *p) - y) / s
        return np.where(np.isfinite(r), r, 1e6)

    try:
        start = interior_start(func.name, p0)
        bounds = func.bounds if func.bounds is not None else (-np.inf, np.inf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt = least_squares(resid, start, bounds=bounds, x_scale="jac",
                                diff_step=REL_DIFF_STEP, max_nfev=max_nfev)
        return np.asarray(opt.x, float)
    except Exception:
        return None


POLISH_TOL_AICC = 0.01      # stop when one pass lowers AICc by less than this
POLISH_MAX_PASSES = 400


def polish_to_fixed_point(func, x, y, p0, sse_of, n_obs=None,
                          tol_aicc=POLISH_TOL_AICC, max_passes=POLISH_MAX_PASSES):
    """Repeat scaled_least_squares from its own output until one pass lowers
    AICc by less than tol_aicc (n * ln(SSE ratio), the AICc change at fixed
    k).  One pass is not enough on slow valleys: gen_hamann on v1 ds16, ds30,
    ds31 still improved by 0.1-0.3 AICc per pass after the single stage-3
    polish (rerun of 8 Nov 2026).  sse_of(p) must return np.inf for vectors
    that are not finite on the full support.  Returns (params, sse, passes);
    params is p0 itself when no pass improves it."""
    n = len(x) if n_obs is None else n_obs
    p, sse = np.asarray(p0, float), float(sse_of(p0))
    passes = 0
    while passes < max_passes:
        q = scaled_least_squares(func, x, y, p)
        passes += 1
        if q is None:
            break
        s = float(sse_of(q))
        if not (np.isfinite(s) and s < sse):
            break
        gain = n * np.log(sse / s) if s > 0 else np.inf
        p, sse = np.asarray(q, float), s
        if gain < tol_aicc:
            break
    return p, sse, passes


# ---------------------------------------------------------------------------
# Core fitting function
# ---------------------------------------------------------------------------

def fit_linear_model(func, x: np.ndarray, y: np.ndarray) -> tuple:
    """
    Solve any function that is linear in its parameters via lstsq.
    Uses func.linear_bases to build the design matrix.
    Returns (params, stderr, pcov).
    """
    cols = []
    for basis in func.linear_bases:
        with np.errstate(all="ignore"):
            col = basis(x).astype(float)
        cols.append(col)
    A = np.column_stack(cols)

    # Drop rows with any nan in A (e.g. log_linear when x=0 slips through)
    valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
    A, yv = A[valid], y[valid]

    k = func.n_params
    params, _, _, _ = np.linalg.lstsq(A, yv, rcond=None)

    y_pred = A @ params
    sse    = float(np.sum((yv - y_pred) ** 2))
    n      = len(yv)
    sigma2 = sse / max(n - k, 1)
    try:
        ATA_inv = np.linalg.inv(A.T @ A)
        pcov    = sigma2 * ATA_inv
        stderr  = np.sqrt(np.diag(pcov))
    except np.linalg.LinAlgError:
        pcov   = np.full((k, k), np.nan)
        stderr = np.full(k, np.nan)

    return params, stderr, pcov


def fit_one(ds_id: int, func, x: np.ndarray, y: np.ndarray,
            rng: np.random.Generator) -> FitResult:
    """
    Fit a single (dataset, function) pair.

    Strategy
    --------
    1. If `g`: solve exactly via lstsq and return.
    2. Build a scale-adaptive p0 from the data.
    3. Try curve_fit with p0 + N_RESTARTS random perturbations.
       Keep the attempt with the lowest SSE.
    4. If all curve_fit attempts fail: fall back to differential_evolution.
    5. Record all metadata in a FitResult.
    """
    func_name = func.name
    n_pts     = len(x)
    n_params  = func.n_params

    base_kwargs = dict(
        x_data=x, y_data=y,
        dataset_id=ds_id, func_name=func_name,
        n_points=n_pts, n_params=n_params,
    )

    # ---- Special case: linear-in-parameters functions (g, linear, log_linear, quad_peak)
    if func.linear_bases is not None:
        try:
            params, stderr, pcov = fit_linear_model(func, x, y)
            with np.errstate(all="ignore"):
                y_pred = func.func(x, *params)
            mets = compute_metrics(y, y_pred, n_params)
            return FitResult(
                **base_kwargs,
                params=params, stderr=stderr, pcov=pcov,
                converged=True, fallback_used=False,
                n_restarts_tried=0, best_restart_index=0,
                y_pred=y_pred,
                **mets,
            )
        except Exception as e:
            return FitResult(
                **base_kwargs,
                params=None, stderr=None, pcov=None,
                converged=False, fallback_used=False,
                n_restarts_tried=0, best_restart_index=-1,
                y_pred=None,
                sse=None, rmse=None, r2=None, aic=None, bic=None,
                reduced_chi2=None,
                error_msg=f"lstsq failed: {e}",
            )

    # ---- Scale-adaptive initial parameters -----------------------------------
    p0_default = get_p0(ds_id, func_name)
    p0_scaled  = scale_p0(p0_default, func_name, x, y)
    candidates = [p0_scaled] + random_restarts(
        p0_scaled, func_name, N_RESTARTS, RESTART_SPREAD, rng)

    cf_kwargs = curve_fit_kwargs(func, x, y, MAX_FEVAL)

    best_params = None
    best_stderr = None
    best_pcov   = None
    best_sse    = np.inf
    best_idx    = -1
    n_tried     = 0

    def _stderr(pcov_raw):
        diag = np.diag(pcov_raw)
        if np.any(diag < 0) or np.any(~np.isfinite(diag)):
            return np.full(n_params, np.nan)
        return np.sqrt(diag)

    def _full_support_sse(p):
        # Reject vectors that NaN-mask points: a prediction non-finite at
        # some x would have its SSE computed over a smaller point set and
        # could win unfairly (P0.3).
        with np.errstate(all="ignore"):
            m = compute_metrics(y, func.func(x, *p), n_params)
        if m["n_used"] < n_pts or not np.isfinite(m["sse"]):
            return np.inf
        return float(m["sse"])

    # Each start is solved twice: curve_fit, and the parameter-scaled
    # least_squares (audit 2026-09-22 A1).  The lower SSE wins; a
    # least_squares winner has no covariance, so it is polished by curve_fit
    # below, and the polish is kept only if it is not worse.
    best_from_ls = False
    for idx, p0 in enumerate(candidates):
        n_tried += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, pcov_raw = curve_fit(p0=p0, **cf_kwargs)
            sse_try = _full_support_sse(popt)
            if sse_try < best_sse:
                best_sse, best_params = sse_try, np.asarray(popt, float)
                best_stderr, best_pcov = _stderr(pcov_raw), pcov_raw
                best_idx, best_from_ls = idx, False
        except (RuntimeError, ValueError, OverflowError):
            pass
        p_ls = scaled_least_squares(func, x, y, p0)
        if p_ls is not None:
            sse_ls = _full_support_sse(p_ls)
            if sse_ls < best_sse:
                best_sse, best_params = sse_ls, p_ls
                best_stderr = np.full(n_params, np.nan)
                best_pcov = np.full((n_params, n_params), np.nan)
                best_idx, best_from_ls = idx, True


    # ---- Stage 2: differential_evolution ---------------------------------------
    # Runs when every local attempt failed, OR when the best local attempt is
    # poor (R^2 below DE_TRIGGER_R2): a converged-but-bad local optimum used to
    # be accepted without ever trying the global search (review 2026-09-05
    # item 14).  Its result is kept only if it lowers the SSE.
    fallback_used = False
    local_r2 = float("nan")
    if best_params is not None:
        with np.errstate(all="ignore"):
            local_r2 = compute_metrics(y, func.func(x, *best_params), n_params)["r2"]
    run_de = best_params is None or not (np.isfinite(local_r2)
                                         and local_r2 >= DE_TRIGGER_R2)
    if run_de:
        # x-scale-adaptive DE box (review B7): the static DE_BOUNDS exclude the
        # optimum for rate/scale parameters on the very small- and large-x
        # datasets.  scaled_de_bounds only widens, never narrows.
        de_bnds = scaled_de_bounds(func_name, func.param_names, x)
        if de_bnds is not None:
            try:
                y_unit = residual_scale(y)

                def de_obj(params):
                    # Reject NaN-masking parameter vectors the way the
                    # curve_fit path does (review B6).  Masking used to let a
                    # fit that is non-finite at 63 of 66 points report
                    # SSE ~ 1e-26 and land in the source-of-truth archive.
                    # SSE in units of the y-range, so DE's L-BFGS-B polish
                    # does not stop on an absolute gradient (audit A1).
                    with np.errstate(all="ignore"):
                        y_pred = func.func(x, *params)
                    mask = np.isfinite(y_pred) & np.isfinite(y)
                    if mask.sum() < len(y):
                        return 1e30
                    return float(np.sum(((y[mask] - y_pred[mask]) / y_unit) ** 2))

                de_result = differential_evolution(
                    de_obj, de_bnds,
                    seed=int(rng.integers(0, 2**31)),
                    maxiter=DE_MAXITER,
                    popsize=DE_POPSIZE,
                    tol=DE_TOL,
                    polish=True,
                    workers=1,
                )
                de_fun = float(de_result.fun) * y_unit ** 2
                if (de_result.success or de_result.fun < 1e29) \
                        and np.isfinite(de_fun) and de_fun < best_sse:
                    popt    = np.asarray(de_result.x, float)
                    de_sse  = de_fun
                    de_pcov = np.full((n_params, n_params), np.nan)
                    de_se   = np.full(n_params, np.nan)
                    # curve_fit polish for a covariance estimate.  The polished
                    # vector replaces the DE vector ONLY if its SSE is not
                    # worse (review 2026-09-05 item 14: no blind replacement).
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            popt2, pcov_raw = curve_fit(p0=popt, **cf_kwargs)
                        with np.errstate(all="ignore"):
                            m2 = compute_metrics(y, func.func(x, *popt2), n_params)
                        if m2["n_used"] == n_pts and np.isfinite(m2["sse"]) \
                                and m2["sse"] <= de_sse:
                            popt, de_sse, de_pcov = np.asarray(popt2, float), \
                                float(m2["sse"]), pcov_raw
                            diag = np.diag(pcov_raw)
                            if not (np.any(diag < 0) or np.any(~np.isfinite(diag))):
                                de_se = np.sqrt(diag)
                    except Exception:
                        pass

                    best_params   = popt
                    best_stderr   = de_se
                    best_pcov     = de_pcov
                    best_sse      = de_sse
                    fallback_used = True
                    best_idx      = -1
                    best_from_ls  = False

            except Exception as e:
                pass   # DE also failed; will mark as not converged

    # ---- Stage 3: scaled polish of the kept vector (audit 2026-09-22 A1) ----
    # Y-scaled, parameter-scaled least_squares passes from wherever the
    # search ended, repeated to a fixed point, so the archived vector is one a
    # further polish cannot improve (verify_consistency.check_solver_polish).
    if best_params is not None:
        p_pol, sse_pol, _ = polish_to_fixed_point(func, x, y, best_params,
                                                  _full_support_sse)
        if p_pol is not None:
            if sse_pol < best_sse * (1.0 - 1e-12):
                best_sse, best_params = sse_pol, p_pol
                best_stderr = np.full(n_params, np.nan)
                best_pcov = np.full((n_params, n_params), np.nan)
                best_from_ls = True

    # a least_squares vector has no covariance: polish it with curve_fit and
    # keep the polish only if it is not worse
    if best_params is not None and best_from_ls:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, pcov_raw = curve_fit(p0=best_params, **cf_kwargs)
            sse_cov = _full_support_sse(popt)
            if sse_cov <= best_sse:
                best_sse, best_params = sse_cov, np.asarray(popt, float)
                best_stderr, best_pcov = _stderr(pcov_raw), pcov_raw
        except (RuntimeError, ValueError, OverflowError):
            pass

    # ---- Assemble result -----------------------------------------------------
    if best_params is None:
        return FitResult(
            **base_kwargs,
            params=None, stderr=None, pcov=None,
            converged=False, fallback_used=fallback_used,
            n_restarts_tried=n_tried, best_restart_index=-1,
            y_pred=None,
            sse=None, rmse=None, r2=None, aic=None, bic=None,
            reduced_chi2=None,
            error_msg=f"all {n_tried} restarts + DE fallback failed",
        )

    with np.errstate(all="ignore"):
        y_pred = func.func(x, *best_params)
    mets = compute_metrics(y, y_pred, n_params)

    # Validity gate: a fit whose best parameters still NaN-mask points (can
    # slip through via the DE fallback, whose objective masks non-finite
    # predictions) is not a valid fit on the common support (P0.3).
    n_masked = n_pts - int(mets["n_used"])
    is_valid = n_masked <= 0

    return FitResult(
        **base_kwargs,
        params=best_params,
        stderr=best_stderr,
        pcov=best_pcov,
        converged=is_valid,
        fallback_used=fallback_used,
        n_restarts_tried=n_tried,
        best_restart_index=best_idx,
        y_pred=y_pred,
        error_msg=(None if is_valid
                   else f"non-finite predictions at {n_masked} point(s)"),
        **mets,
    )


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_all_metrics_csv(all_results: list[FitResult], path: str):
    """Write the master metrics table (one row per dataset × function)."""
    rows = []
    for r in all_results:
        func = FUNCTION_MAP[r.func_name]
        row  = {
            "dataset_id":     r.dataset_id,
            "func_name":      r.func_name,
            "n_points":       r.n_points,
            "n_params":       r.n_params,
            "sse":            r.sse,
            "rmse":           r.rmse,
            "r2":             r.r2,
            "aic":            r.aic,
            "aicc":           r.aicc,
            "bic":            r.bic,
            "reduced_chi2":   r.reduced_chi2,
            "converged":      r.converged,
            "fallback_used":  r.fallback_used,
            "n_restarts":     r.n_restarts_tried,
        }
        # Parameter values
        if r.params is not None:
            for pname, val in zip(func.param_names, r.params):
                row[f"p_{pname}"] = val
        else:
            for pname in func.param_names:
                row[f"p_{pname}"] = np.nan
        # Standard errors
        if r.stderr is not None:
            for pname, val in zip(func.param_names, r.stderr):
                row[f"se_{pname}"] = val
        else:
            for pname in func.param_names:
                row[f"se_{pname}"] = np.nan
        rows.append(row)

    # Round-trippable double precision: %.8g lost enough digits to change the
    # represented model on replay (review 2026-09-05 item 1).
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.17g")


def write_params_json(all_results: list[FitResult], path: str):
    """Write nested JSON: {ds01: {gunther: {params, stderr, metrics}}}."""

    def _safe(v):
        if v is None:
            return None
        if isinstance(v, (np.ndarray, list)):
            return [_safe(x) for x in v]
        try:
            f = float(v)
            return None if (isnan(f) or isinf(f)) else f
        except Exception:
            return None

    out = {}
    for r in all_results:
        ds_key   = f"ds{r.dataset_id:02d}"
        func     = FUNCTION_MAP[r.func_name]
        if ds_key not in out:
            out[ds_key] = {}

        params_d = {}
        stderr_d = {}
        for i, pname in enumerate(func.param_names):
            params_d[pname] = _safe(r.params[i])  if r.params  is not None else None
            stderr_d[pname] = _safe(r.stderr[i]) if r.stderr is not None else None

        out[ds_key][r.func_name] = {
            "converged":     r.converged,
            "fallback_used": r.fallback_used,
            "n_points":      r.n_points,
            "params":        params_d,
            "stderr":        stderr_d,
            "metrics": {
                "sse":          _safe(r.sse),
                "rmse":         _safe(r.rmse),
                "r2":           _safe(r.r2),
                "aic":          _safe(r.aic),
                "aicc":         _safe(r.aicc),
                "bic":          _safe(r.bic),
                "reduced_chi2": _safe(r.reduced_chi2),
            },
        }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Fit every registered function to every registered dataset.")
    ap.add_argument("--only", default=None,
                    help="comma-separated function names to fit (default: all). "
                         "Partial runs are safe: curate_fits merges them into the "
                         "archive and resyncs the derived CSVs.")
    ap.add_argument("--datasets", default=None,
                    help="comma-separated dataset ids to fit (default: all)")
    ap.add_argument("--no-plots", action="store_true",
                    help="skip per-fit and per-dataset plots (much faster)")
    args = ap.parse_args(argv)

    only_funcs = ([f.strip() for f in args.only.split(",") if f.strip()]
                  if args.only else None)
    if only_funcs:
        unknown = [f for f in only_funcs if f not in FUNCTION_MAP]
        if unknown:
            raise SystemExit(f"unknown function(s): {unknown}")
    funcs_to_fit = [f for f in FUNCTION_REGISTRY
                    if only_funcs is None or f.name in only_funcs]
    ds_to_fit = ([int(v) for v in args.datasets.split(",")] if args.datasets
                 else list(range(1, N_DATASETS + 1)))
    make_plots = not args.no_plots
    partial = only_funcs is not None or args.datasets is not None

    # Create output directories
    for sub in [
        "plots/per_dataset",
        "plots/summary_per_dataset",
        "plots/overview",
        "metrics",
        "params",
    ]:
        os.makedirs(os.path.join(RESULTS_DIR, sub), exist_ok=True)

    all_results: list[FitResult] = []
    func_names  = [f.name for f in FUNCTION_REGISTRY]
    func_color_map = {f.name: FUNC_COLORS[i]
                      for i, f in enumerate(FUNCTION_REGISTRY)}

    # -----------------------------------------------------------------------
    # Main fitting loop
    # -----------------------------------------------------------------------
    for ds_id in ds_to_fit:
        ds_label = DATASET_LABELS[ds_id]
        y_label  = DATASET_Y_LABELS.get(ds_id, "y")
        ds_desc  = DATASET_DESCRIPTIONS.get(ds_id, "")

        print(f"\n{'='*64}")
        print(f"  Dataset {ds_id:02d}  ({ds_label})  —  {ds_desc}")
        print(f"{'='*64}")

        try:
            x_raw, y_raw = load_dataset(ds_id)
        except Exception as e:
            print(f"  ERROR loading dataset {ds_id}: {e}")
            continue

        print(f"  n={len(x_raw)}  x=[{x_raw.min():.4g}, {x_raw.max():.4g}]"
              f"  y=[{y_raw.min():.4g}, {y_raw.max():.4g}]")

        ds_results: list[FitResult] = []

        for func in funcs_to_fit:
            print(f"    {func.display_name:22s} ... ", end="", flush=True)

            x_fit, y_fit = prepare_xy(x_raw, y_raw, func, ds_id)

            # Skip if too few points after filtering
            if len(x_fit) <= func.n_params:
                msg = f"SKIP  (only {len(x_fit)} pts after filter, need >{func.n_params})"
                print(msg)
                result = FitResult(
                    dataset_id=ds_id, func_name=func.name,
                    x_data=x_fit, y_data=y_fit, y_pred=None,
                    params=None, stderr=None, pcov=None,
                    converged=False, fallback_used=False,
                    n_restarts_tried=0, best_restart_index=-1,
                    n_points=len(x_fit), n_params=func.n_params,
                    sse=None, rmse=None, r2=None, aic=None, bic=None,
                    reduced_chi2=None,
                    error_msg="insufficient data after domain filter",
                )
                ds_results.append(result)
                all_results.append(result)
                continue

            # One independent stream per (dataset, function): a partial run
            # (--only / --datasets) then draws exactly the restarts a full run
            # draws, so the fitting schedule is reproducible pair by pair.
            rng = np.random.default_rng([RANDOM_SEED, ds_id,
                                         FUNCTION_REGISTRY.index(func)])
            result = fit_one(ds_id, func, x_fit, y_fit, rng)

            # Status line
            status = "OK"
            if not result.converged:
                status = "FAILED"
            elif result.fallback_used:
                status = "OK (DE fallback)"
            r2_str = (f"R²={result.r2:.4f}"
                      if result.r2 is not None and np.isfinite(result.r2)
                      else "R²=N/A")
            print(f"{status:<22s} {r2_str}")

            ds_results.append(result)
            all_results.append(result)

            # Individual plot
            if not make_plots:
                continue
            plot_path = os.path.join(
                RESULTS_DIR, "plots", "per_dataset", ds_label,
                f"{ds_label}_{func.name}.png"
            )
            color = FUNC_COLORS[FUNCTION_REGISTRY.index(func)]
            plot_individual(
                result=result,
                func=func,
                color=color,
                output_path=plot_path,
                y_label=y_label,
                dataset_description=ds_desc,
            )

        # Summary plot for this dataset (3×3 grid)
        if not make_plots:
            continue
        summary_path = os.path.join(
            RESULTS_DIR, "plots", "summary_per_dataset",
            f"{ds_label}_all_fits.png"
        )
        plot_summary_dataset(
            results=ds_results,
            funcs=FUNCTION_REGISTRY,
            colors=FUNC_COLORS,
            dataset_label=ds_label,
            dataset_description=ds_desc,
            output_path=summary_path,
            y_label=y_label,
        )

    # -----------------------------------------------------------------------
    # Global outputs
    # -----------------------------------------------------------------------
    print("\n" + "="*64)
    print("  Writing global outputs …")
    print("="*64)

    # Master metrics CSV
    metrics_path = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
    write_all_metrics_csv(all_results, metrics_path)
    print(f"  Wrote {metrics_path}")

    # Best fits per dataset CSV.  On a PARTIAL run this would only see the
    # functions/datasets just fitted, so it is skipped: curate_fits.update_archive
    # below rewrites best_fits.csv from the full archive.
    best_rows = []
    for ds_id in (range(1, N_DATASETS + 1) if not partial else []):
        ds_res = [r for r in all_results if r.dataset_id == ds_id]
        summary = summarize_dataset(ds_res)
        summary["dataset_id"] = ds_id
        best_rows.append(summary)
    best_csv_path = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
    if best_rows:
        pd.DataFrame(best_rows).to_csv(best_csv_path, index=False,
                                       float_format="%.6g")
        print(f"  Wrote {best_csv_path}")

    # JSON params
    json_path = os.path.join(RESULTS_DIR, "params", "fitted_params.json")
    write_params_json(all_results, json_path)
    print(f"  Wrote {json_path}")

    # Flat params CSV (reuse all_metrics writer — same data)
    flat_csv_path = os.path.join(RESULTS_DIR, "params", "fitted_params.csv")
    write_all_metrics_csv(all_results, flat_csv_path)
    print(f"  Wrote {flat_csv_path}")

    # Overview plots: full, plotting runs only (a partial run has no full matrix)
    if make_plots and not partial:
        r2_matrix = np.full((N_DATASETS, len(FUNCTION_REGISTRY)), np.nan)
        for r in all_results:
            i = r.dataset_id - 1
            j = func_names.index(r.func_name)
            if r.r2 is not None and np.isfinite(r.r2):
                r2_matrix[i, j] = r.r2

        heatmap_path = os.path.join(RESULTS_DIR, "plots", "overview",
                                    "r2_heatmap.png")
        plot_r2_heatmap(
            r2_matrix=r2_matrix,
            dataset_labels=[DATASET_LABELS[i] for i in range(1, N_DATASETS + 1)],
            func_labels=[f.display_name for f in FUNCTION_REGISTRY],
            output_path=heatmap_path,
        )
        print(f"  Wrote {heatmap_path}")

        bar_path = os.path.join(RESULTS_DIR, "plots", "overview", "best_fits.png")
        plot_best_fits_summary(
            dataset_ids=list(range(1, N_DATASETS + 1)),
            best_r2_funcs=[row["best_r2_func"] for row in best_rows],
            best_r2_values=[row["best_r2_value"] for row in best_rows],
            func_color_map=func_color_map,
            output_path=bar_path,
        )
        print(f"  Wrote {bar_path}")

    # Final summary
    n_converged = sum(1 for r in all_results if r.converged)
    n_fallback  = sum(1 for r in all_results if r.fallback_used)
    n_total     = len(all_results)
    print(f"\n  Fits: {n_converged}/{n_total} converged"
          f"  ({n_fallback} used DE fallback)")

    # Update best-ever archive (preserves best results across runs)
    try:
        from curate_fits import update_archive
        update_archive(new_csv_path=metrics_path,
                       source_script=os.path.basename(__file__))
    except Exception as _e:
        print(f"  WARNING: archive curation failed: {_e}")

    print(f"\nDone.  Results are in:  {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
