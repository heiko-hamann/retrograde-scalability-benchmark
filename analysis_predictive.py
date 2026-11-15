"""
analysis_predictive.py — Predictive validation via cross-validation.

For every (dataset, model) pair where n > k + 1:
  - Leave-one-out CV (LOO-CV): fit on n-1 points, predict left-out point.
    LOOCV-RMSE = sqrt(mean squared prediction error over all folds).
    Failed folds (optimizer failure / non-finite prediction) are charged the
    predict-the-training-mean error rather than skipped, so all functions are
    scored over the same n folds (fairness fix, PROJECT_REVIEW P1.7).

For datasets with n >= 15:
  - Repeated holdout (80/20 split, N_HOLDOUT_REPS repeats).
    Holdout-RMSE = mean RMSE over held-out folds.

Compares AICc winners vs LOO-CV winners per dataset and reports agreement.
Uses a reduced restart count (N_RESTARTS_CV) to keep runtime feasible.

Usage:
    python3 analysis_predictive.py

Outputs (in results/analysis/):
    predictive_loocv.csv       — LOOCV-RMSE per (dataset, model)
    predictive_holdout.csv     — Holdout-RMSE per (dataset, model) [n >= 15 only]
    predictive_winners.csv     — AICc winner vs CV winner per dataset
    predictive_report.txt      — interpretation
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, differential_evolution

from config import (
    RESULTS_DIR, N_DATASETS, DATASET_LABELS, DATASET_DESCRIPTIONS,
    RANDOM_SEED, DE_BOUNDS, CORPUS_V2_SET,
)
from functions import FUNCTION_REGISTRY, canonical_func_name, FUNCTION_MAP
from fit_all import (load_dataset, prepare_xy, get_p0, scale_p0,
                     random_restarts, curve_fit_kwargs)
from metrics import compute_metrics

ANALYSIS_DIR       = os.path.join(RESULTS_DIR, "analysis")
# Validation layer (not the primary fit): a light restart budget keeps LOO over
# stiff 4-param functions tractable.  The data-driven p0 (scale_p0) already lands
# in the right basin, so 5 restarts suffices to rank functions fairly per fold.
N_RESTARTS_CV      = 5
RESTART_SPREAD_CV  = 3.0
N_HOLDOUT_REPS     = 50     # number of repeated holdout splits
HOLDOUT_FRAC       = 0.20   # fraction held out
MIN_N_LOOCV        = 5      # minimum n for LOO-CV (need n > k+1 per fold)
MIN_N_HOLDOUT      = 15     # minimum n for repeated holdout
MAX_LOO_FOLDS      = 40     # for n>40, evaluate a 40-fold random subsample of the
                           # leave-one-out folds — the LOO-RMSE ranking is
                           # statistically equivalent and keeps large-n datasets
                           # (ds02 n=275) tractable in this validation layer.


def _fit_fast(func, x: np.ndarray, y: np.ndarray,
              ds_id: int, rng: np.random.Generator) -> tuple[np.ndarray | None, float]:
    """
    Lightweight fit (reduced restarts, no DE fallback) returning (params, sse).
    Returns (None, inf) on failure.
    """
    if func.linear_bases is not None:
        # Solve linear model exactly
        cols = []
        for basis in func.linear_bases:
            with np.errstate(all="ignore"):
                col = basis(x).astype(float)
            cols.append(col)
        A = np.column_stack(cols)
        valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
        if valid.sum() <= func.n_params:
            return None, float("inf")
        params, _, _, _ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
        with np.errstate(all="ignore"):
            y_pred = func.func(x, *params)
        sse = float(np.sum((y - y_pred) ** 2))
        return params, sse if np.isfinite(sse) else float("inf")

    # generic seeds only: the hand-tuned overrides were found on the full
    # curve and must not reach a fold's optimiser (review 2026-09-05 item 3)
    p0_default = get_p0(ds_id, func.name, allow_overrides=False)
    p0_scaled  = scale_p0(p0_default, func.name, x, y)
    candidates = [p0_scaled] + random_restarts(
        p0_scaled, func.name, N_RESTARTS_CV, RESTART_SPREAD_CV, rng)

    cf_kwargs = curve_fit_kwargs(func, x, y, 2000)   # audit 2026-09-22 A1

    best_params = None
    best_sse    = float("inf")

    for p0 in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(p0=p0, **cf_kwargs)
            with np.errstate(all="ignore"):
                y_pred = func.func(x, *popt)
            sse = float(np.sum((y - y_pred) ** 2))
            if np.isfinite(sse) and sse < best_sse:
                best_sse    = sse
                best_params = popt
        except Exception:
            continue

    return best_params, best_sse


def loocv_rmse(func, x: np.ndarray, y: np.ndarray,
               ds_id: int, rng: np.random.Generator,
               fold_x: np.ndarray | None = None) -> tuple[float, int]:
    """
    Leave-one-out cross-validation RMSE (fairness-corrected).

    Fits on n-1 points, predicts the left-out point, over all n folds.  A fold
    that cannot be fitted (too few points, optimizer failure, or a non-finite
    prediction) is *not skipped* — it is charged the squared error of the
    predict-the-training-mean baseline.  This scores every function over the
    identical n folds, removing the previous bias that favoured functions which
    silently dropped their hardest folds (PROJECT_REVIEW P1.7).

    On datasets with n > MAX_LOO_FOLDS the folds are SUBSAMPLED.  The subset is
    drawn ONCE PER DATASET by the caller and passed in as `fold_x` (the x-values
    of the held-out points), so every function is scored on identical folds
    (review D5).  Drawing it inside this function — which is called once per
    function — gave each function its own folds and silently undid the fairness
    correction the paragraph above describes.

    Returns (rmse_over_all_folds, n_penalized_folds).
    """
    n = len(x)
    sq_errors = []
    n_penalized = 0

    # For large n, subsample the leave-one-out folds (see MAX_LOO_FOLDS).
    if n <= MAX_LOO_FOLDS:
        fold_indices = range(n)
    elif fold_x is not None:
        sel = np.flatnonzero(np.isin(x, fold_x))
        fold_indices = (sorted(sel)[:MAX_LOO_FOLDS] if len(sel)
                        else sorted(rng.choice(n, MAX_LOO_FOLDS, replace=False)))
    else:
        fold_indices = sorted(rng.choice(n, MAX_LOO_FOLDS, replace=False))

    for i in fold_indices:
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        x_train, y_train = x[mask], y[mask]
        x_test,  y_test  = x[[i]], y[[i]]

        baseline = float(np.mean(y_train)) if len(y_train) else float(np.mean(y))
        y_hat_val = None

        if len(x_train) > func.n_params:
            params, _ = _fit_fast(func, x_train, y_train, ds_id, rng)
            if params is not None:
                with np.errstate(all="ignore"):
                    y_hat = func.func(x_test, *params)
                if np.all(np.isfinite(y_hat)):
                    y_hat_val = float(y_hat[0])

        if y_hat_val is None:            # failed fold -> mean-prediction penalty
            y_hat_val = baseline
            n_penalized += 1

        sq_errors.append(float((y_test[0] - y_hat_val) ** 2))

    return float(np.sqrt(np.mean(sq_errors))), n_penalized


def holdout_splits(n: int, ds_id: int) -> list:
    """The N_HOLDOUT_REPS permutations for one dataset, drawn ONCE from a
    dataset-keyed stream and shared by every function, so the holdout
    comparison across functions is paired (review 2026-09-05 item 9)."""
    r = np.random.default_rng([RANDOM_SEED + 1100, ds_id])
    return [r.permutation(n) for _ in range(N_HOLDOUT_REPS)]


def holdout_rmse(func, x: np.ndarray, y: np.ndarray,
                 ds_id: int, rng: np.random.Generator,
                 splits: list | None = None) -> tuple[float, int]:
    """
    Repeated random holdout RMSE on SHARED splits.
    Splits data into 80/20 train/test N_HOLDOUT_REPS times (the same splits
    for every function of a dataset, see holdout_splits).
    Returns (mean RMSE over reps, number of reps in which the fit failed or
    predicted non-finitely and the mean baseline was substituted).
    """
    n = len(x)
    n_test  = max(1, int(round(n * HOLDOUT_FRAC)))
    n_train = n - n_test
    rmse_vals = []
    n_penalized = 0
    if splits is None:
        splits = holdout_splits(n, ds_id)

    for idx in splits:
        train_idx = idx[n_test:]
        test_idx  = idx[:n_test]

        x_train, y_train = x[train_idx], y[train_idx]
        x_test,  y_test  = x[test_idx],  y[test_idx]

        baseline = float(np.mean(y_train)) if len(y_train) else float(np.mean(y))

        if n_train <= func.n_params:
            params = None
        else:
            params, _ = _fit_fast(func, x_train, y_train, ds_id, rng)

        if params is None:
            y_hat = np.full(len(x_test), baseline)
            n_penalized += 1
        else:
            with np.errstate(all="ignore"):
                y_hat = func.func(x_test, *params)
            # non-finite test predictions get the mean-prediction penalty so
            # every rep is scored over all n_test points (P1.7); the rep is
            # counted so the hybrid model-plus-fallback score is visible
            if not np.all(np.isfinite(y_hat)):
                n_penalized += 1
            y_hat = np.where(np.isfinite(y_hat), y_hat, baseline)

        rmse = float(np.sqrt(np.mean((y_test - y_hat) ** 2)))
        if np.isfinite(rmse):
            rmse_vals.append(rmse)

    return (float(np.mean(rmse_vals)) if rmse_vals else float("nan")), n_penalized


def mean_baseline_scores(x, y, fold_x, splits) -> tuple[float, float]:
    """LOO and holdout RMSE of predicting the training mean — the reference
    a hybrid model-plus-fallback score has to beat (review item 9)."""
    n = len(x)
    if n <= MAX_LOO_FOLDS:
        folds = range(n)
    else:
        sel = np.flatnonzero(np.isin(x, fold_x)) if fold_x is not None else []
        folds = sorted(sel)[:MAX_LOO_FOLDS]
    sq = []
    for i in folds:
        m = np.ones(n, bool); m[i] = False
        sq.append(float((y[i] - np.mean(y[m])) ** 2))
    loo = float(np.sqrt(np.mean(sq))) if sq else float("nan")
    n_test = max(1, int(round(n * HOLDOUT_FRAC)))
    hs = []
    for idx in splits:
        te, tr = idx[:n_test], idx[n_test:]
        hs.append(float(np.sqrt(np.mean((y[te] - np.mean(y[tr])) ** 2))))
    return loo, (float(np.mean(hs)) if hs else float("nan"))


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED + 1000)   # separate seed from fitting

    # Load AICc winners for comparison
    metrics_path  = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
    best_fits_path = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
    df_metrics = pd.read_csv(metrics_path)
    df_best    = pd.read_csv(best_fits_path) if os.path.exists(best_fits_path) else None

    loocv_rows    = []
    holdout_rows  = []
    winner_rows   = []

    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        ds_desc  = DATASET_DESCRIPTIONS.get(ds_id, "")

        try:
            x_raw, y_raw = load_dataset(ds_id)
        except Exception as e:
            print(f"  SKIP ds{ds_id:02d}: {e}")
            continue

        n_ds = len(x_raw)
        print(f"\n{ds_label} (n={n_ds}) {ds_desc[:40]}")

        # LOO fold subset: drawn ONCE per dataset, shared by every function
        # (review D5).  Seeded from the dataset id so it is reproducible and
        # independent of the order functions are evaluated in.
        fold_rng = np.random.default_rng(RANDOM_SEED + 1000 + ds_id)
        ux = np.unique(x_raw)
        fold_x = (fold_rng.choice(ux, size=min(MAX_LOO_FOLDS, len(ux)),
                                  replace=False)
                  if n_ds > MAX_LOO_FOLDS else None)

        # Retrieve the AICc winner for this dataset
        aicc_winner = None
        if df_best is not None and "best_aicc_func" in df_best.columns:
            row = df_best[df_best["dataset_id"] == ds_id]
            if not row.empty:
                aicc_winner = row.iloc[0].get("best_aicc_func")

        best_loocv   = None
        best_loocv_rmse = float("inf")
        best_holdout = None
        best_holdout_rmse = float("inf")
        split_cache: dict = {}

        # the mean-prediction reference, on the same folds and splits
        x_b, y_b = prepare_xy(x_raw, y_raw, FUNCTION_REGISTRY[0], ds_id)
        n_b = len(x_b)
        if n_b >= MIN_N_HOLDOUT:
            split_cache[n_b] = holdout_splits(n_b, ds_id)
        loo_base, ho_base = mean_baseline_scores(
            x_b, y_b, fold_x, split_cache.get(n_b, []))
        loocv_rows.append({"dataset_id": ds_id, "dataset_label": ds_label,
                           "func_name": "mean_baseline", "n_points": n_b,
                           "loocv_rmse": loo_base, "n_penalized": 0})
        if n_b >= MIN_N_HOLDOUT:
            holdout_rows.append({"dataset_id": ds_id, "dataset_label": ds_label,
                                 "func_name": "mean_baseline", "n_points": n_b,
                                 "holdout_rmse": ho_base, "n_penalized": 0,
                                 "n_reps": N_HOLDOUT_REPS})

        for func in FUNCTION_REGISTRY:
            x_fit, y_fit = prepare_xy(x_raw, y_raw, func, ds_id)
            n_fit = len(x_fit)

            # LOO-CV
            loocv_val = float("nan")
            loocv_pen = 0
            if n_fit >= MIN_N_LOOCV and n_fit > func.n_params + 1:
                print(f"    LOO-CV  {func.name:<16s}", end="", flush=True)
                loocv_val, loocv_pen = loocv_rmse(func, x_fit, y_fit, ds_id, rng,
                                                  fold_x=fold_x)
                print(f"  LOOCV-RMSE = {loocv_val:.4g}"
                      + (f"  ({loocv_pen} penalized folds)" if loocv_pen else ""))
                if np.isfinite(loocv_val) and loocv_val < best_loocv_rmse:
                    best_loocv_rmse = loocv_val
                    best_loocv = func.name

            loocv_rows.append({
                "dataset_id":   ds_id,
                "dataset_label": ds_label,
                "func_name":    func.name,
                "n_points":     n_fit,
                "loocv_rmse":   loocv_val,
                "n_penalized":  loocv_pen,
            })

            # Holdout (only for larger datasets), on splits shared by all functions
            if n_fit >= MIN_N_HOLDOUT:
                if n_fit not in split_cache:
                    split_cache[n_fit] = holdout_splits(n_fit, ds_id)
                holdout_val, holdout_pen = holdout_rmse(
                    func, x_fit, y_fit, ds_id, rng, splits=split_cache[n_fit])
                if np.isfinite(holdout_val) and holdout_val < best_holdout_rmse:
                    best_holdout_rmse = holdout_val
                    best_holdout = func.name
                holdout_rows.append({
                    "dataset_id":    ds_id,
                    "dataset_label": ds_label,
                    "func_name":     func.name,
                    "n_points":      n_fit,
                    "holdout_rmse":  holdout_val,
                    "n_penalized":   holdout_pen,
                    "n_reps":        N_HOLDOUT_REPS,
                })

        winner_rows.append({
            "dataset_id":        ds_id,
            "dataset_label":     ds_label,
            "description":       ds_desc,
            "n_data":            n_ds,
            "aicc_winner":       aicc_winner,
            "loocv_winner":      best_loocv,
            "loocv_best_rmse":   best_loocv_rmse if np.isfinite(best_loocv_rmse) else None,
            "holdout_winner":    best_holdout,
            "holdout_best_rmse": best_holdout_rmse if np.isfinite(best_holdout_rmse) else None,
            # by FAMILY (audit 2026-09-22 A4): amdahl/mm and hamann/gamma_peak
            # are one model, and an exact LOO tie between them is broken by
            # registry order, not by the data
            "aicc_loocv_agree":  (canonical_func_name(aicc_winner)
                                  == canonical_func_name(best_loocv)
                                  if (aicc_winner and best_loocv) else None),
            "loocv_mean_baseline_rmse": loo_base,
            "holdout_mean_baseline_rmse": ho_base if n_b >= MIN_N_HOLDOUT else None,
            "excluded":          ds_id not in CORPUS_V2_SET,
        })

    # -------------------------------------------------------------------------
    # Save results
    # -------------------------------------------------------------------------
    loocv_path    = os.path.join(ANALYSIS_DIR, "predictive_loocv.csv")
    holdout_path  = os.path.join(ANALYSIS_DIR, "predictive_holdout.csv")
    winners_path  = os.path.join(ANALYSIS_DIR, "predictive_winners.csv")
    report_path   = os.path.join(ANALYSIS_DIR, "predictive_report.txt")

    pd.DataFrame(loocv_rows).sort_values(
        ["dataset_id", "loocv_rmse"]).to_csv(loocv_path, index=False, float_format="%.6g")
    if holdout_rows:
        pd.DataFrame(holdout_rows).sort_values(
            ["dataset_id", "holdout_rmse"]).to_csv(holdout_path, index=False, float_format="%.6g")

    winner_df = pd.DataFrame(winner_rows)
    winner_df.to_csv(winners_path, index=False, float_format="%.6g")

    # -------------------------------------------------------------------------
    # Text report
    # -------------------------------------------------------------------------
    # Agreement statistic covers corpus v2 (config.CORPUS_V2_SET).
    inc = winner_df[~winner_df["excluded"]]
    excluded_present = sorted(winner_df.loc[winner_df["excluded"], "dataset_label"])
    n_compared   = int(inc["aicc_loocv_agree"].notna().sum())
    n_agree      = int(inc["aicc_loocv_agree"].sum())

    lines = [
        "=" * 72,
        "Predictive Validation Report  (LOO-CV + Holdout)",
        "=" * 72,
        "",
        f"Datasets with LOO-CV performed   : {winner_df['loocv_winner'].notna().sum()}",
        f"Datasets with holdout performed  : {winner_df['holdout_winner'].notna().sum()}",
        f"  (n >= {MIN_N_HOLDOUT} required for holdout)",
        f"Excluded from agreement stat     : "
        f"{', '.join(excluded_present) if excluded_present else 'none'}",
        "",
        f"AICc winner == LOO-CV winner     : {int(n_agree)}/{int(n_compared)}"
        + (f"  ({100*n_agree/max(n_compared,1):.0f}%)" if n_compared > 0 else ""),
        "",
        "Protocol notes (review 2026-09-05 item 9):",
        f"  - LOO on n > {MAX_LOO_FOLDS} points uses a {MAX_LOO_FOLDS}-fold random",
        "    SUBSAMPLE of the leave-one-out folds, shared by every function;",
        "    it is a subsampled estimate, not full LOO.",
        "  - holdout splits are drawn once per dataset and shared by every",
        "    function (paired comparison); `n_penalized` in the tables counts",
        "    the folds/reps in which a fit failed or predicted non-finitely and",
        "    the training mean was substituted, i.e. the score is that of the",
        "    model-plus-fallback policy.  `mean_baseline` rows give the",
        "    reference that policy has to beat.",
        "  - every fold fit starts from the generic scale-adaptive seed; the",
        "    hand-tuned full-curve seeds are disabled here.",
        "",
        "=" * 72,
        "Per-dataset summary",
        "=" * 72,
        f"  {'ds':8s} {'n':>4s}  {'AICc winner':18s}  {'LOO-CV winner':18s}  {'agree':6s}  {'holdout winner':16s}",
        "-" * 72,
    ]
    for _, row in winner_df.iterrows():
        aicc_w    = str(row["aicc_winner"] or "—")
        loocv_w   = str(row["loocv_winner"] or "—")
        agree_s   = ("yes" if row["aicc_loocv_agree"] else "NO")  if pd.notna(row["aicc_loocv_agree"]) else "N/A"
        holdout_w = str(row["holdout_winner"] or "—")
        lines.append(
            f"  {row['dataset_label']:8s} {int(row['n_data']):4d}  "
            f"{aicc_w:18s}  {loocv_w:18s}  {agree_s:6s}  {holdout_w}"
        )

    lines += ["",
              f"Files written to: {ANALYSIS_DIR}/",
              f"  {loocv_path}",
              f"  {winners_path}",
              ""]
    report_text = "\n".join(lines)
    with open(report_path, "w") as fh:
        fh.write(report_text)

    print("\n" + report_text)


if __name__ == "__main__":
    main()
