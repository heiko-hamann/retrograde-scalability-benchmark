"""
analysis_extrapolation_peak.py — Ladder P: the peak-relative truncation ladder
(PLAN_REGRET_ANALYSIS Phase 1.2).

Why a second ladder.  `analysis_extrapolation.py` cuts the training window at
60/70/80% of the x-RANGE.  On corpus v2 the empirical peak lies inside the
shortest of those windows for 29 of the 32 datasets (peak position runs from
3% to 57% of the range, median ~30%), so the standard ladder has an empty
"the decision requires extrapolation" stratum: the practitioner has already
seen the optimum before selecting.  Regret there answers a different, still
useful question ("given the peak has been observed, does the selected model
still send you to the right scale?") but it cannot answer the extrapolation
question.

Ladder P cuts the window at a fraction f of the empirical peak location
instead:

    x_cut = f * x_peak,   f in {0.5, 0.67, 0.83, 1.0, 1.25}

f < 1 is the BEFORE-peak stratum (the practitioner has seen only growth and
must decide whether to keep scaling); f = 1 ends exactly AT the optimum (the
optimum is the last point observed, the descending side is not); f = 1.25
sits one step PAST the peak.  The stratum of every window is recorded from
its actual training support in `peak_stratum` (review 2026-09-05b item 2),
never inferred from f: "pre-peak" downstream means `before`.  Cell rules match analysis_extrapolation.py plus the plan's
n_train floor (config.MIN_WINDOW_TRAIN = 7, was 6 until the 22 Sep 2026 audit):
n_train >= 7, n_train > k + 1, n_test >= 2; a factor whose training set equals
a smaller factor's is not scored again.

Datasets enter Ladder P when their peak lies inside the shortest standard
training window (peak_frac <= 0.6).  That excludes exactly the three
monotone / saturating controls (ds05, ds32, ds40), whose maximum sits at or
near the last measured point and for which "cut before the peak" is the whole
measured range.

Everything else — the fitter (three stages: restarts, scaled polish,
nested-model reseeding once the whole window is fitted), the cold start, the
restart budget, the AICc convention, the realised-class assignment — is
imported from analysis_extrapolation.py so the two ladders are the same
benchmark with a different cut rule.

Outputs (results/analysis/):
    extrapolation_full_peak.csv — one row per (dataset, func, f) that scored:
        f, x_cut, x_peak, peak_frac, x_train_max, peak_stratum, n_train,
        n_test, k, train_sse, train_aicc, fit_class, tail_rmse, tail_nrmse,
        seed_source, params, extrap_ratio
    extrapolation_peak_coverage.csv — one row per (dataset, f): how many
        functions were scored and why the rest were not (the coverage number
        the plan asks for, not silently absorbed)
    peak_positions.csv — per dataset: n, x_peak, peak_frac, whether the peak
        is inside each standard cut.  This is the table quoted in
        docs/PLAN_REGRET_ANALYSIS.md §2.

Usage:  python3.11 analysis_extrapolation_peak.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, DATASET_LABELS, RANDOM_SEED, CORPUS_V2_IDS,
                    MIN_WINDOW_TRAIN)
from functions import FUNCTION_REGISTRY
from fit_all import load_dataset, prepare_xy
from asymptotics import CLASS_OF, class_of_fit, horizon_behaviour
from analysis_extrapolation import (ANALYSIS_DIR, empirical_optimum, CUTS, MIN_TEST,
                                    MIN_TRAIN_MARGIN, N_RESTARTS_EX,
                                    _fit_train, train_aicc,
                                    nested_reseed_window, peak_stratum)

# Fractions of the empirical peak location at which the window is cut.
PEAK_FACTORS = (0.5, 0.67, 0.83, 1.0, 1.25)
# A dataset joins Ladder P when its peak is inside the shortest standard
# window; on corpus v2 this is 29 of 32 datasets.
PEAK_FRAC_MAX = min(CUTS)
MIN_TRAIN_P = MIN_WINDOW_TRAIN   # was 6 (plan §2); one gate for every ladder (audit 2026-09-22)


def peak_table() -> pd.DataFrame:
    """Per-dataset peak position (the table in PLAN_REGRET_ANALYSIS §2)."""
    rows = []
    for ds_id in CORPUS_V2_IDS:
        try:
            x_raw, y_raw = load_dataset(ds_id)
        except Exception as e:
            print(f"  SKIP ds{ds_id:02d}: {e}")
            continue
        order = np.argsort(x_raw)
        x, y = x_raw[order], y_raw[order]
        xmin, xmax = float(x.min()), float(x.max())
        x_peak = empirical_optimum(x, y)[0]
        frac = (x_peak - xmin) / (xmax - xmin) if xmax > xmin else np.nan
        row = {
            "dataset_id": ds_id,
            "dataset_label": DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}"),
            "n": len(x), "x_min": xmin, "x_max": xmax,
            "x_peak": x_peak, "peak_frac": frac,
            "y_min": float(y.min()), "y_max": float(y.max()),
            "peak_is_last_point": bool(x_peak == xmax),
        }
        for cut in CUTS:
            row[f"peak_in_window_{cut}"] = bool(frac <= cut)
        row["in_ladder_p"] = bool(frac <= PEAK_FRAC_MAX)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    # Same generator offset as the standard ladder: this is the same benchmark
    # with a different cut rule, and it is re-run independently of it.
    def cell_rng(ds_id, func_idx, cut_idx):
        # ladder P uses its own stream family (offset 3200) so its cells never
        # share draws with ladder S; one stream per (dataset, function, cut)
        return np.random.default_rng([RANDOM_SEED + 3200, ds_id, func_idx, cut_idx])

    peaks = peak_table()
    peaks.to_csv(os.path.join(ANALYSIS_DIR, "peak_positions.csv"),
                 index=False, float_format="%.6g")
    n_in = int(peaks.in_ladder_p.sum())
    print("=" * 72)
    print("Peak position on corpus v2 (the Ladder-S problem)")
    print("=" * 72)
    for _, r in peaks.iterrows():
        print(f"  {r.dataset_label:6s} n={int(r.n):4d}  x_peak={r.x_peak:>10.4g}"
              f"  frac={r.peak_frac:.3f}"
              f"  in 0.6-window: {str(bool(r['peak_in_window_0.6'])):5s}"
              f"  ladder P: {str(bool(r.in_ladder_p))}")
    print(f"\n  peak inside the 0.6 window: "
          f"{int(peaks['peak_in_window_0.6'].sum())}/{len(peaks)} datasets")
    print(f"  peak_frac: min {peaks.peak_frac.min():.3f}  median "
          f"{peaks.peak_frac.median():.3f}  max {peaks.peak_frac.max():.3f}")
    print(f"  Ladder P datasets (peak_frac <= {PEAK_FRAC_MAX}): {n_in}")
    print("  excluded (monotone / saturating controls): "
          + ", ".join(peaks.loc[~peaks.in_ladder_p, "dataset_label"]))

    rows, cover = [], []
    for _, pr in peaks[peaks.in_ladder_p].iterrows():
        ds_id = int(pr.dataset_id)
        ds_label = pr.dataset_label
        x_raw, y_raw = load_dataset(ds_id)
        y_range = float(np.max(y_raw) - np.min(y_raw)) or 1.0
        print(f"\n{ds_label} (n={len(x_raw)}, x_peak={pr.x_peak:.4g})")

        y_nonneg = bool(np.min(y_raw) >= 0.0)
        y_absmax = float(np.max(np.abs(y_raw)))
        seen_n = set()
        for cut_idx, fac in enumerate(PEAK_FACTORS):
            x_cut = float(fac) * float(pr.x_peak)
            tally = {"scored": 0, "too_few_train": 0, "too_few_test": 0,
                     "fit_failed": 0, "nonfinite_tail": 0, "nested_reseeded": 0,
                     "duplicate_window": 0}
            # A factor whose training set equals a smaller factor's is the
            # same window (no measured x between the two cuts) and is not
            # scored again (audit 2026-09-22 A3).  PEAK_FACTORS ascend, so the
            # smallest factor is kept.
            n_tr_win = int(np.sum(np.asarray(x_raw, float) <= x_cut))
            if n_tr_win in seen_n:
                tally["duplicate_window"] = len(FUNCTION_REGISTRY)
                print(f"  f={fac}: same {n_tr_win} training points as a smaller f, not scored")
                cover.append({"dataset_id": ds_id, "dataset_label": ds_label,
                              "f": float(fac), "x_cut": x_cut,
                              "n_funcs": len(FUNCTION_REGISTRY), **tally})
                continue
            seen_n.add(n_tr_win)
            # window-major: fit every form, then the nested-model pass
            # (review 2026-09-05b item 1), then score
            ctx, fits, xy = {}, {}, {}
            for func_idx, func in enumerate(FUNCTION_REGISTRY):
                rng = cell_rng(ds_id, func_idx, cut_idx)
                xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
                order = np.argsort(xf)
                xf, yf = xf[order], yf[order]
                if len(xf) < 6:
                    continue
                tr = xf <= x_cut
                n_train, n_test = int(tr.sum()), int((~tr).sum())
                if n_train < MIN_TRAIN_P or \
                        n_train <= func.n_params + MIN_TRAIN_MARGIN:
                    tally["too_few_train"] += 1
                    continue
                if n_test < MIN_TEST:
                    tally["too_few_test"] += 1
                    continue
                params, tr_sse = _fit_train(func, xf[tr], yf[tr], ds_id, rng)
                ctx[func.name] = (func, xf, yf, tr, n_train, n_test)
                if params is None:
                    tally["fit_failed"] += 1
                    continue
                fits[func.name] = (np.asarray(params, float), float(tr_sse))
                xy[func.name] = (xf[tr], yf[tr])
            fits, sources, viol = nested_reseed_window(fits, xy)
            tally["nested_reseeded"] = len(sources)
            for v in viol:
                print(f"  !! nested violation left {ds_label}@f={fac}: "
                      f"{v[0]} ⊇ {v[1]}  SSE {v[2]:.6g} > embedded {v[3]:.6g}")
            for name, (func, xf, yf, tr, n_train, n_test) in ctx.items():
                if name not in fits:
                    continue
                params, tr_sse = fits[name]
                try:
                    fit_class = class_of_fit(func.name, params,
                                             float(np.max(xf[tr])),
                                             float(np.min(xf[tr])))
                except Exception:
                    fit_class = CLASS_OF[func.name]
                hz = horizon_behaviour(func.name, params, float(np.max(xf[tr])),
                                       float(np.max(xf)), y_range,
                                       y_absmax=y_absmax, y_nonneg=y_nonneg)
                # the empirical optimum of THIS form's cleaned support (the
                # ladder's x_peak comes from the raw curve; the two coincide
                # unless the form drops x <= 0)
                x_peak_f = empirical_optimum(xf, yf)[0]
                row = {
                    "dataset_id": ds_id, "dataset_label": ds_label,
                    "func_name": func.name, "f": float(fac),
                    "x_cut": x_cut, "x_peak": float(pr.x_peak),
                    "peak_frac": float(pr.peak_frac),
                    "x_train_max": float(np.max(xf[tr])),
                    # stratum from the ACTUAL training support (review
                    # 2026-09-05b item 2): f = 1 ends AT the optimum
                    "peak_stratum": peak_stratum(xf[tr], x_peak_f),
                    "n_train": n_train, "n_test": n_test, "k": func.n_params,
                    "train_sse": tr_sse,
                    "train_aicc": train_aicc(tr_sse, n_train, func.n_params),
                    "func_class": CLASS_OF[func.name], "fit_class": fit_class,
                    "horizon": hz["behaviour"], "status": "ok",
                    "tail_rmse": np.nan, "tail_nrmse": np.nan,
                    "extrap_ratio": (float(np.max(xf) / np.max(xf[tr]))
                                     if np.max(xf[tr]) > 0 else np.nan),
                    "seed_source": sources.get(name, "restart"),
                    "params": json.dumps([float(v) for v in params]),
                }
                with np.errstate(all="ignore"):
                    y_hat = func.func(xf[~tr], *params)
                if not np.all(np.isfinite(y_hat)):
                    # kept with an undefined tail so the raw selector can be
                    # scored as failing on this window (review item 4)
                    tally["nonfinite_tail"] += 1
                    row["status"] = "nonfinite_tail"
                    rows.append(row)
                    continue
                rmse = float(np.sqrt(np.mean((yf[~tr] - y_hat) ** 2)))
                row["tail_rmse"], row["tail_nrmse"] = rmse, rmse / y_range
                rows.append(row)
                tally["scored"] += 1
            cover.append({"dataset_id": ds_id, "dataset_label": ds_label,
                          "f": float(fac), "x_cut": x_cut,
                          "n_funcs": len(FUNCTION_REGISTRY), **tally})
            print(f"  f={fac:<5} x_cut={x_cut:>10.4g}  scored "
                  f"{tally['scored']:>2d}/{len(FUNCTION_REGISTRY)}"
                  f"   (train-short {tally['too_few_train']}, "
                  f"test-short {tally['too_few_test']}, "
                  f"failed {tally['fit_failed']}, "
                  f"nonfinite {tally['nonfinite_tail']}, "
                  f"nested {tally['nested_reseeded']})", flush=True)

    full = pd.DataFrame(rows)
    cov = pd.DataFrame(cover)
    full.sort_values(["dataset_id", "f", "tail_nrmse"]).to_csv(
        os.path.join(ANALYSIS_DIR, "extrapolation_full_peak.csv"),
        index=False, float_format="%.6g")
    cov.to_csv(os.path.join(ANALYSIS_DIR, "extrapolation_peak_coverage.csv"),
               index=False, float_format="%.6g")

    print("\n" + "=" * 72)
    print("Ladder P coverage (cells that can be scored at all)")
    print("=" * 72)
    print(f"  restarts: {N_RESTARTS_EX} (cold)   factors: {PEAK_FACTORS}")
    for fac in PEAK_FACTORS:
        g = cov[cov.f == fac]
        s = full[(full.f == fac) & (full.status == "ok")]
        print(f"  f={fac:<5}  datasets with >=3 functions scored: "
              f"{int((g.scored >= 3).sum()):>2d}/{len(g)}"
              f"   fits scored: {len(s):>4d}"
              f"   median tail nRMSE: "
              + (f"{s.tail_nrmse.median():.3f}" if len(s) else "—"))
    print(f"\n  wrote {ANALYSIS_DIR}/extrapolation_full_peak.csv "
          f"({len(full)} rows, {full.dataset_id.nunique()} datasets)")


if __name__ == "__main__":
    main()
