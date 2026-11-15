"""
curve_descriptors.py — Measurable curve-shape descriptors per dataset (plan 3.3).

The tech report's "modes of collective overload" section previously assigned
datasets to modes by educated guess (PROJECT_REVIEW P0.5).  This script computes
objective, reproducible shape descriptors from the raw (cleaned) curve so the
mode discussion can be grounded in measurements rather than eyeballing.  The 5
toy datasets (known mechanisms) provide labelled anchors.

Descriptors per dataset (computed on a lightly smoothed curve):
  n                 number of points
  peak_pos_frac     (x_peak - x_min)/(x_max - x_min); ~1 => monotone/saturating
  tail_ratio        y(x_max)/y(x_peak); 1 => no decline, <1 => post-peak decline
  rise_frac_10_90   fraction of x-range to rise 10%->90% of (peak-y_start);
                    small => sharp onset
  decline_frac      fraction of post-peak x-range over which y falls to 50% of
                    peak (nan if it never does); small => sharp collapse
  spearman_xy       monotonicity of y vs x (rank corr); ~1 => monotone increasing
  prepeak_convexity sign of the quadratic coefficient of a pre-peak quad fit
  shape_hint        heuristic label (monotone_saturating / sharp_peak /
                    broad_peak / declining / noisy) — a STARTING POINT for
                    interpretation, not a conclusion

Output: results/analysis/curve_descriptors.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from config import RESULTS_DIR, N_DATASETS, DATASET_DESCRIPTIONS, GENERATED_DIR
from fit_all import load_dataset, clean_dataset

OUT = os.path.join(RESULTS_DIR, "analysis", "curve_descriptors.csv")

TOYS = {
    101: "toy_sharp_onset.csv", 102: "toy_distributed_interference.csv",
    103: "toy_nasch_traffic.csv", 104: "toy_nasch_vdr.csv",
    105: "toy_nasch_krauss.csv", 106: "toy_nasch_p001.csv",
    107: "toy_stick_pulling_total.csv", 108: "toy_stick_pulling_per_robot.csv",
    109: "toy_stick_pulling_envelope.csv",
}


def _smooth(y, k=5):
    if len(y) < k or k < 2:
        return y.astype(float)
    kernel = np.ones(k) / k
    return np.convolve(y, kernel, mode="same")


def _spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def descriptors(x, y):
    order = np.argsort(x)
    x, y = x[order], y[order]
    ys = _smooth(y, k=min(5, max(2, len(y) // 10)))
    n = len(x)
    xr = x.max() - x.min()
    ipeak = int(np.argmax(ys))
    x_peak, y_peak = x[ipeak], ys[ipeak]
    y_start = ys[0]
    y_end = ys[-1]

    peak_pos_frac = float((x_peak - x.min()) / xr) if xr > 0 else np.nan
    tail_ratio = float(y_end / y_peak) if y_peak != 0 else np.nan

    # rise 10%->90% of (peak - start) span, as fraction of x-range
    rise_frac = np.nan
    amp = y_peak - y_start
    if amp > 0 and ipeak > 0:
        lo, hi = y_start + 0.1 * amp, y_start + 0.9 * amp
        xs_lo = next((x[i] for i in range(ipeak + 1) if ys[i] >= lo), None)
        xs_hi = next((x[i] for i in range(ipeak + 1) if ys[i] >= hi), None)
        if xs_lo is not None and xs_hi is not None and xr > 0:
            rise_frac = float((xs_hi - xs_lo) / xr)

    # decline to 50% of peak after the peak, as fraction of post-peak x-range
    decline_frac = np.nan
    post_xr = x.max() - x_peak
    if ipeak < n - 1 and post_xr > 0:
        half = 0.5 * y_peak
        xd = next((x[i] for i in range(ipeak, n) if ys[i] <= half), None)
        if xd is not None:
            decline_frac = float((xd - x_peak) / post_xr)

    spear = _spearman(x, y)

    # pre-peak convexity: sign of quadratic coefficient
    convex = np.nan
    if ipeak >= 3:
        try:
            c2 = np.polyfit(x[:ipeak + 1], y[:ipeak + 1], 2)[0]
            convex = float(np.sign(c2))
        except Exception:
            pass

    # heuristic shape hint (starting point only)
    if peak_pos_frac > 0.85 and (np.isnan(tail_ratio) or tail_ratio > 0.9):
        hint = "monotone_saturating"
    elif peak_pos_frac < 0.15:
        hint = "declining"
    elif (not np.isnan(rise_frac) and rise_frac < 0.2) and \
         (not np.isnan(tail_ratio) and tail_ratio < 0.7):
        hint = "sharp_peak"
    elif not np.isnan(tail_ratio) and tail_ratio < 0.95:
        hint = "broad_peak"
    else:
        hint = "noisy"

    return dict(n=n, peak_pos_frac=peak_pos_frac, tail_ratio=tail_ratio,
                rise_frac_10_90=rise_frac, decline_frac=decline_frac,
                spearman_xy=spear, prepeak_convexity=convex, shape_hint=hint)


def main():
    rows = []
    for ds in range(1, N_DATASETS + 1):
        x, y = load_dataset(ds)
        d = descriptors(x, y)
        rows.append({"dataset_id": ds, "label": f"ds{ds:02d}",
                     "description": DATASET_DESCRIPTIONS.get(ds, ""), **d})
    for tid, fname in TOYS.items():
        df = pd.read_csv(os.path.join(GENERATED_DIR, fname))
        df.columns = df.columns.str.strip()
        x, y = clean_dataset(df["x"].to_numpy(float), df["y"].to_numpy(float),
                             ds_id=tid, verbose=False)
        d = descriptors(x, y)
        rows.append({"dataset_id": tid, "label": fname.replace(".csv", ""),
                     "description": "TOY (known mechanism)", **d})

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")
    print(f"Wrote {OUT}")
    print("\nToy anchors (known mechanisms):")
    print(out[out.dataset_id >= 101][["label", "peak_pos_frac", "tail_ratio",
          "rise_frac_10_90", "shape_hint"]].to_string(index=False))
    print("\nShape-hint distribution (datasets 1-33):")
    print(out[out.dataset_id <= 33].shape_hint.value_counts().to_string())


if __name__ == "__main__":
    main()
