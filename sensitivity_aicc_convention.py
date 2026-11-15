"""
sensitivity_aicc_convention.py — AICc convention sensitivity.

Since 5 Sep 2026 (review item 2) the project's AICc counts the estimated
residual variance as a parameter, K = k + 1 (metrics.information_criteria),
which is the Burnham & Anderson form for least-squares regression.  The
earlier convention K = k differs only in the small-sample correction
2K(K+1)/(n-K-1), which can flip the winner on small-n datasets.

This script recomputes each dataset's AICc winner under BOTH conventions
directly from the stored (n, SSE, k) in all_metrics.csv and reports which
datasets flip.  `winner_primary` is the K = k + 1 winner (what the paper
reports), `winner_alt` the K = k winner.  No refitting.

Output: results/analysis/sensitivity_aicc_convention.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from config import RESULTS_DIR, N_DATASETS, DATASET_LABELS, CORPUS_V2_SET
from functions import canonical_func_name

METRICS = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
OUT     = os.path.join(RESULTS_DIR, "analysis", "sensitivity_aicc_convention.csv")


def _aicc(sse, n, K):
    """AICc with an EFFECTIVE parameter count K (already including sigma^2
    where the convention says so); the formula of metrics.information_criteria."""
    if not (np.isfinite(sse) and sse > 0) or n <= K + 1:
        return np.nan
    aic = n * np.log(sse / n) + 2.0 * K
    return aic + 2.0 * K * (K + 1) / (n - K - 1)


def _winner(sub, kcol):
    """argmin-AICc func over converged, finite rows using effective k = kcol(row)."""
    best_f, best_v = None, np.inf
    for _, r in sub.iterrows():
        k_eff = kcol(int(r["n_params"]))
        v = _aicc(float(r["sse"]), int(r["n_points"]), k_eff)
        if np.isfinite(v) and v < best_v:
            best_v, best_f = v, r["func_name"]
    return best_f, (best_v if np.isfinite(best_v) else np.nan)


def main():
    df = pd.read_csv(METRICS)
    df = df[df["converged"] == True]

    rows = []
    for ds in range(1, N_DATASETS + 1):
        sub = df[df["dataset_id"] == ds]
        if sub.empty:
            continue
        w_k1, v_k1 = _winner(sub, lambda k: k + 1)    # PRIMARY: sigma^2 counted (K = k + 1)
        w_k,  v_k  = _winner(sub, lambda k: k)        # alternative: K = k (pre-Sep-2026)
        rows.append({
            "dataset_id":      ds,
            "dataset_label":   DATASET_LABELS.get(ds, f"ds{ds:02d}"),
            "n":               int(sub["n_points"].max()),
            "winner_primary":  w_k1,
            "aicc_primary":    v_k1,
            "winner_alt":      w_k,
            "aicc_alt":        v_k,
            # kept under the old names too, so older consumers keep reading
            "winner_k":        w_k,
            "winner_kplus1":   w_k1,
            "flipped":         (canonical_func_name(w_k) != canonical_func_name(w_k1)),
            "excluded":        ds not in CORPUS_V2_SET,
        })

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")

    inc = out[~out["excluded"]]
    flips = inc[inc["flipped"]]
    print(f"AICc convention sensitivity ({len(inc)} datasets, excl "
          f"{sorted(out.loc[out['excluded'],'dataset_label'])}):")
    print(f"  family winner differs between K=k+1 (primary) and K=k: {len(flips)}")
    for _, r in flips.iterrows():
        print(f"    {r['dataset_label']} (n={r['n']}): "
              f"primary {r['winner_primary']}  vs  K=k {r['winner_alt']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
