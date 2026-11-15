"""
sensitivity_logspace.py — Loss-function sensitivity (PROJECT_REVIEW P1.5 / plan 2.4c).

All main fits minimize unweighted SSE in linear y.  Throughput-like y plausibly
has mean-scaling variance, for which minimizing SSE of ln(y) (equivalently a
constant-relative-error / Poisson-ish loss) is more appropriate.  This script
refits the top-6 AICc functions per dataset (datasets with all y > 0) in
log-y space, warm-started from the linear-space fit, and reports how many
dataset winners move.

Log-space AICc uses the residual sum of squares of (ln y - ln f) with the same
small-sample correction, so the 6 candidates (which differ in k) are compared
fairly.

Output: results/analysis/sensitivity_logspace.csv
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from config import RESULTS_DIR, N_DATASETS, DATASET_LABELS, CORPUS_V2_SET
from functions import FUNCTION_REGISTRY, FUNCTION_MAP, canonical_func_name
from fit_all import load_dataset, prepare_xy, REL_DIFF_STEP

METRICS_CSV = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
OUT = os.path.join(RESULTS_DIR, "analysis", "sensitivity_logspace.csv")
TOP_K = 6
FLOOR = 1e-300


def _warm(df, ds_id, func):
    row = df[(df["dataset_id"] == ds_id) & (df["func_name"] == func.name)]
    if row.empty:
        return None
    row = row.iloc[0]
    cols = [f"p_{p}" for p in func.param_names]
    if not all(c in row.index and pd.notna(row[c]) for c in cols):
        return None
    return np.array([float(row[c]) for c in cols])


def _aicc(sse, n, k):
    """Project AICc convention (metrics.information_criteria, K = k + 1)."""
    from metrics import aicc_from_sse
    if not (np.isfinite(sse) and sse > 0):
        return np.nan
    return aicc_from_sse(sse, n, k)


def _fit_logspace(func, x, y, p0):
    """Minimize sum (ln y - ln f(x))^2, warm-started at p0. Returns (params, sse_log)."""
    ly = np.log(y)

    def resid(theta):
        with np.errstate(all="ignore"):
            f = func.func(x, *theta)
        f = np.where(np.isfinite(f) & (f > 0), f, FLOOR)
        return ly - np.log(f)

    if func.bounds is not None:
        lo, hi = np.array(func.bounds[0], float), np.array(func.bounds[1], float)
    else:
        lo, hi = -np.inf, np.inf
    p0c = np.clip(p0, (lo + 1e-12) if np.ndim(lo) else p0,
                  (hi - 1e-12) if np.ndim(hi) else p0) if np.ndim(lo) else p0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = least_squares(resid, p0c, bounds=(lo, hi), max_nfev=5000,
                                diff_step=REL_DIFF_STEP)   # audit 2026-09-22 A1
        sse = float(np.sum(res.fun ** 2))
        return res.x, sse if np.isfinite(sse) else np.inf
    except Exception:
        return None, np.inf


def main():
    df = pd.read_csv(METRICS_CSV)
    conv = df[df["converged"] == True]

    rows = []
    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        x_raw, y_raw = load_dataset(ds_id)
        all_pos = bool(np.all(y_raw > 0))

        sub = conv[(conv["dataset_id"] == ds_id) & conv["aicc"].notna()]
        sub = sub[np.isfinite(sub["aicc"])]
        if sub.empty:
            continue
        # the archive's tie rule: exact AICc ties resolve alphabetically,
        # as in best_fits.csv (audit 2026-09-22 A5)
        linear_winner = sub.sort_values(["aicc", "func_name"],
                                        kind="mergesort").iloc[0]["func_name"]

        logspace_winner, log_aicc_best = None, np.inf
        if all_pos:
            top6 = sub.sort_values("aicc").head(TOP_K)["func_name"].tolist()
            for fname in top6:
                func = FUNCTION_MAP[fname]
                xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
                if len(xf) <= func.n_params + 1 or np.any(yf <= 0):
                    continue
                warm = _warm(df, ds_id, func)
                if warm is None:
                    continue
                params, sse_log = _fit_logspace(func, xf, yf, warm)
                if params is None:
                    continue
                a = _aicc(sse_log, len(xf), func.n_params)
                if np.isfinite(a) and a < log_aicc_best:
                    log_aicc_best, logspace_winner = a, fname

        rows.append({
            "dataset_id":       ds_id,
            "dataset_label":    ds_label,
            "all_y_positive":   all_pos,
            "linear_winner":    linear_winner,
            "logspace_winner":  logspace_winner,
            # a change of FAMILY; amdahl <-> mm or hamann <-> gamma_peak is a
            # reparametrisation, not a different model (audit 2026-09-22 A5)
            "changed":          (all_pos and logspace_winner is not None
                                 and canonical_func_name(linear_winner)
                                 != canonical_func_name(logspace_winner)),
            "excluded":         ds_id not in CORPUS_V2_SET,
        })
        note = "" if all_pos else "  (y has non-positive values -> skipped)"
        print(f"  {ds_label}: linear={linear_winner}  log={logspace_winner}{note}")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)

    inc = out[(~out["excluded"]) & out["all_y_positive"] & out["logspace_winner"].notna()]
    changed = inc[inc["changed"]]
    print(f"\nLog-space refit evaluated on {len(inc)} all-positive datasets.")
    print(f"Winners that move under log-space loss: {len(changed)}")
    for _, r in changed.iterrows():
        print(f"    {r['dataset_label']}: {r['linear_winner']} -> {r['logspace_winner']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
