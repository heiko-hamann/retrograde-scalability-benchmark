"""
bootstrap_winners.py — winner re-selection rate under a wild bootstrap
(plan 2.4d; rebuilt Sep 2026 for review D7).

For each dataset we regenerate the data from the AICc winner's own fit, refit
the top-5 AICc FAMILIES (hamann/gamma_peak and amdahl/mm count once; both
registrations of a shortlisted family are refit and the family scores its
better member), and record how often the winner is selected again.

The rate is winner re-selections divided by ALL N_REPS attempts: a replicate
in which every competitor's refit failed counts as "not re-selected" and is
reported separately (`n_all_failed`), not silently dropped from the
denominator (review 2026-09-05 item 9).  A failed refit of the ORIGINAL
winner lowers its rate; a failed competitor refit raises it; both counts are
logged per dataset so the direction of any bias is visible.

WHAT THIS QUANTITY IS.  The generator IS the winner, so this is
    P(winner re-selected | winner true)
— a STABILITY measure of the selection procedure, not evidence that the winner
is correct.  The CSV column is named `winner_reselection_rate` to stop that
being read the other way (review D7).

WILD BOOTSTRAP (review D7).  i.i.d. resampling of residuals assumes
homoscedasticity, which these curves violate: on a rise-then-fall curve the
scatter concentrates near the optimum.  We therefore keep each residual at its
own x and flip its sign,
    y*_i = yhat_i + r_i * eps_i,   eps_i in {-1, +1} with equal probability
(Rademacher weights), which preserves the residual magnitude at every x.

Competitors are refit with N_RESTARTS_BOOT random restarts around their
full-data parameters, not a single warm start.  A competitor whose refit fails
counts as NOT SELECTED (it cannot win a comparison it did not enter), and the
per-dataset failure rate is logged so that can be checked.

Output: results/analysis/bootstrap_winners.csv
"""

from __future__ import annotations

import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import RESULTS_DIR, N_DATASETS, DATASET_LABELS, CORPUS_V2_SET, RANDOM_SEED
from functions import FUNCTION_REGISTRY, FUNCTION_MAP, canonical_func_name
from fit_all import load_dataset, prepare_xy, random_restarts, curve_fit_kwargs
from metrics import compute_metrics

METRICS_CSV   = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
BEST_FITS_CSV = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
OUT = os.path.join(RESULTS_DIR, "analysis", "bootstrap_winners.csv")
N_REPS = 200
TOP_K  = 5
N_RESTARTS_BOOT = 3       # restarts per competitor per replicate (review D7)
RESTART_SPREAD_BOOT = 1.5


def _params(df, ds_id, func):
    row = df[(df["dataset_id"] == ds_id) & (df["func_name"] == func.name)]
    if row.empty:
        return None
    row = row.iloc[0]
    cols = [f"p_{p}" for p in func.param_names]
    if not all(c in row.index and pd.notna(row[c]) for c in cols):
        return None
    return np.array([float(row[c]) for c in cols])


def _fit_aicc(func, x, y, warm, rng=None):
    """Best AICc over N_RESTARTS_BOOT restarts around `warm`; None if all fail.

    Rejects NaN-masking parameter vectors (common support or nothing).
    """
    cf = curve_fit_kwargs(func, x, y, 5000)     # audit 2026-09-22 A1
    cands = [warm]
    if rng is not None and N_RESTARTS_BOOT > 0:
        cands += random_restarts(np.asarray(warm, float), func.name,
                                 N_RESTARTS_BOOT, RESTART_SPREAD_BOOT, rng)
    best_a, best_sse = None, np.inf
    for p0 in cands:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(p0=p0, **cf)
            with np.errstate(all="ignore"):
                yp = func.func(x, *popt)
            m = compute_metrics(y, yp, func.n_params)
            if m["n_used"] < len(x):
                continue
            sse, a = m["sse"], m["aicc"]
            if (sse is not None and np.isfinite(sse) and sse < best_sse
                    and a is not None and np.isfinite(a)):
                best_sse, best_a = sse, float(a)
        except Exception:
            continue
    return best_a


def _fit_aicc_linear(func, x, y):
    cols = []
    for basis in func.linear_bases:
        with np.errstate(all="ignore"):
            cols.append(basis(x).astype(float))
    A = np.column_stack(cols)
    valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
    if valid.sum() <= func.n_params:
        return None
    params, _, _, _ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
    with np.errstate(all="ignore"):
        yp = func.func(x, *params)
    m = compute_metrics(y, yp, func.n_params)
    a = m["aicc"]
    return float(a) if a is not None and np.isfinite(a) else None


def main():
    df   = pd.read_csv(METRICS_CSV)
    conv = df[df["converged"] == True]
    df_best = pd.read_csv(BEST_FITS_CSV)

    rows = []
    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        rng = np.random.default_rng(RANDOM_SEED + 4000 + ds_id)
        x_raw, y_raw = load_dataset(ds_id)

        sub = conv[(conv["dataset_id"] == ds_id) & conv["aicc"].notna()]
        sub = sub[np.isfinite(sub["aicc"])].sort_values("aicc")
        if sub.empty:
            continue
        aicc_winner = sub.iloc[0]["func_name"]
        # shortlist = top-K FAMILIES, expanded to every registration of each
        fams = []
        for f in sub["func_name"]:
            cf = canonical_func_name(f)
            if cf not in fams:
                fams.append(cf)
            if len(fams) == TOP_K:
                break
        top5 = [f for f in sub["func_name"] if canonical_func_name(f) in fams]

        win_func = FUNCTION_MAP[aicc_winner]
        wp = _params(df, ds_id, win_func)
        xw, yw = prepare_xy(x_raw, y_raw, win_func, ds_id)
        if wp is None or len(xw) == 0:
            continue
        with np.errstate(all="ignore"):
            y_hat = win_func.func(xw, *wp)
        resid = yw - y_hat
        if not np.all(np.isfinite(resid)):
            continue

        # warm params + prepared data per candidate (on its own support, but
        # after cleaning all supports equal the full set)
        cand = []
        for fname in top5:
            f = FUNCTION_MAP[fname]
            xf, yf = prepare_xy(x_raw, y_raw, f, ds_id)
            warm = _params(df, ds_id, f)
            if f.linear_bases is None and warm is None:
                continue
            cand.append((f, xf, warm))

        counts = Counter()
        fail = Counter()
        attempts = Counter()
        n_all_failed = 0
        for _ in range(N_REPS):
            # WILD bootstrap: keep each residual at its own x, flip its sign
            eps = rng.choice((-1.0, 1.0), size=len(resid))
            y_star = y_hat + resid * eps
            best_f, best_a = None, np.inf
            for f, xf, warm in cand:
                # winner defines the resampled y on its support (xw == xf here)
                ys = y_star if len(xf) == len(y_star) else None
                if ys is None:
                    continue
                attempts[f.name] += 1
                a = (_fit_aicc_linear(f, xf, ys) if f.linear_bases is not None
                     else _fit_aicc(f, xf, ys, warm, rng))
                if a is None:
                    # a competitor that fails to refit cannot be selected; this
                    # can only inflate the winner's rate, so it is logged
                    fail[f.name] += 1
                    continue
                if a < best_a:
                    best_a, best_f = a, f.name
            if best_f is not None:
                counts[best_f] += 1
            else:
                n_all_failed += 1

        total = N_REPS                      # every attempt is in the denominator
        ranked = counts.most_common()
        mode_w, mode_c = (ranked[0] if ranked else (None, 0))
        second = ranked[1] if len(ranked) > 1 else (None, 0)
        dist = "  ".join(f"{f}:{c}" for f, c in ranked)
        # The headline quantity: how often the REPORTED winner (its family) is
        # re-selected when the data are regenerated from its own fit.
        wfam = canonical_func_name(aicc_winner)
        resel = sum(c for f, c in counts.items()
                    if canonical_func_name(f) == wfam)
        fail_rate = (sum(fail.values()) / max(sum(attempts.values()), 1))
        fail_detail = "  ".join(
            f"{f}:{fail[f]}/{attempts[f]}" for f in sorted(attempts)
            if fail[f]) or "none"

        rows.append({
            "dataset_id":     ds_id,
            "dataset_label":  ds_label,
            "aicc_winner":    aicc_winner,
            "n_reps":         total,
            "n_all_failed":   n_all_failed,
            "winner_refit_failures": int(fail.get(aicc_winner, 0)),
            "shortlist":      " ".join(top5),
            # PRIMARY (review D7): P(winner re-selected | winner true)
            "winner_reselection_rate": (resel / total) if total else None,
            "mode_winner":    mode_w,
            "mode_freq":      (mode_c / total) if total else None,
            "second_winner":  second[0],
            "second_freq":    (second[1] / total) if total else None,
            "winner_matches_aicc": (canonical_func_name(mode_w) == wfam
                                    if mode_w else False),
            "competitor_refit_failure_rate": round(fail_rate, 4),
            "competitor_failures": fail_detail,
            "scheme":         "wild (Rademacher), generator = AICc winner fit",
            "distribution":   dist,
            "excluded":       ds_id not in CORPUS_V2_SET,
        })
        print(f"  {ds_label}: AICc={aicc_winner}  reselection="
              f"{resel}/{total}  mode={mode_w} ({mode_c}/{total})   [{dist}]"
              f"   refit-fail {fail_rate:.1%}")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")

    inc = out[~out["excluded"]]
    confident = inc[inc["winner_reselection_rate"] >= 0.8]
    print(f"\nDatasets whose reported winner is re-selected in >=80% of reps: "
          f"{len(confident)}/{len(inc)}")
    print(f"reported winner == bootstrap modal winner: "
          f"{int(inc['winner_matches_aicc'].sum())}/{len(inc)}")
    print(f"median competitor refit-failure rate: "
          f"{inc['competitor_refit_failure_rate'].median():.2%}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
