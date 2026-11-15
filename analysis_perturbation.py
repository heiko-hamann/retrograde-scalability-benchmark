"""
analysis_perturbation.py — Digitization-noise sensitivity analysis.

For each dataset, runs N_PERTURB_RUNS perturbation trials:
  - Jitter y: uniform ±LEVEL × y-range per point; x is not jittered
  - Refit all candidate models (reduced restart count for speed) on the SAME
    point set, so every AICc of a trial is on one support
  - Record the AICc winner

A zero-jitter control (N_ZERO_CONTROL fits of the clean curve with the same
light fitter) comes first.  Where the light fitter does not reproduce the
reported winner even without noise, retention under jitter would measure the
optimiser, not the noise; such curves are labelled UNRESOLVED and are not
counted as robust or sensitive (audit 2026-09-22; v2 ds19 was counted as
jitter-sensitive although the fitter failed at zero jitter).

The reported quantity is RETENTION OF THE REPORTED WINNER (review D1): the
share of trials whose AICc winner is the same FAMILY as the archive winner in
best_fits.csv.  Until Sep 2026 the R/M/S label was computed from the share of
the MODAL perturbed winner instead, which is a different question and gave a
flattering answer wherever the jitter moved the winner: ds17's richards was
retained in 0 of 50 trials and the table still said "MODERATELY STABLE".  The
modal share is kept as a second column.

Noise level (audit 2026-09-22, decision 1).  config.JITTER_LEVEL: the
uniform half-width whose RMS equals the measured per-trace digitisation RMS,
0.88 % * sqrt(3) = 1.52 % of the y-range.  (Until then the level was ±2 % of
the x- AND y-range, calibrated against the 1.24 % RMS DIFFERENCE of two
traces.)  `--level 0.01` gives the ±1 % appendix column.

Usage:
    python3.11 analysis_perturbation.py                # calibrated level (master table)
    python3.11 analysis_perturbation.py --level 0.01   # ±1 % (appendix)

Outputs (in results/analysis/), suffixed `_pct1` etc. for non-default levels:
    perturbation_stability.csv  — winner frequency matrix (dataset × model)
    perturbation_report.txt     — robustness summary per dataset
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import (
    RESULTS_DIR, N_DATASETS, DATASET_LABELS, DATASET_DESCRIPTIONS,
    RANDOM_SEED, DE_BOUNDS, CORPUS_V2_SET, JITTER_LEVEL,
)
from functions import FUNCTION_REGISTRY, canonical_func_name
from fit_all import (load_dataset, get_p0, scale_p0,
                     random_restarts, curve_fit_kwargs)
from metrics import compute_metrics

ANALYSIS_DIR       = os.path.join(RESULTS_DIR, "analysis")
BEST_FITS_CSV      = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
N_PERTURB_RUNS     = 100    # perturbation trials per dataset (review D1)
N_RESTARTS_PERTURB = 5      # restarts per (trial, model); light validation budget
RESTART_SPREAD_P   = 3.0
DEFAULT_LEVEL      = JITTER_LEVEL   # ±1.52 % of the y-range (config)
N_ZERO_CONTROL     = 3      # clean-curve fits with the light fitter (control)

ROBUST_THRESH      = 0.80   # retention of the REPORTED winner → ROBUST
STABLE_THRESH      = 0.50   # → MODERATELY STABLE below this → SENSITIVE


def _fit_fast(func, x: np.ndarray, y: np.ndarray,
              ds_id: int, rng: np.random.Generator) -> tuple[float | None, float]:
    """
    Reduced-restart fit returning (best_aicc, best_sse).
    Returns (None, inf) on failure.
    """
    n = len(x)
    k = func.n_params
    if n <= k:
        return None, float("inf")

    if func.linear_bases is not None:
        cols = []
        for basis in func.linear_bases:
            with np.errstate(all="ignore"):
                col = basis(x).astype(float)
            cols.append(col)
        A = np.column_stack(cols)
        valid = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
        if valid.sum() <= k:
            return None, float("inf")
        params, _, _, _ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
        with np.errstate(all="ignore"):
            y_pred = func.func(x, *params)
        mets = compute_metrics(y, y_pred, k)
        if mets.get("n_used", 0) < n:          # common support (review B6)
            return None, float("inf")
        aicc = mets.get("aicc")
        sse  = mets.get("sse", float("inf"))
        return (float(aicc) if aicc is not None and np.isfinite(aicc) else None,
                float(sse)  if sse  is not None and np.isfinite(sse)  else float("inf"))

    # generic seeds only, as Methods states for every noise sweep
    p0_default = get_p0(ds_id, func.name, allow_overrides=False)
    p0_scaled  = scale_p0(p0_default, func.name, x, y)
    candidates = [p0_scaled] + random_restarts(
        p0_scaled, func.name, N_RESTARTS_PERTURB, RESTART_SPREAD_P, rng)

    cf_kwargs = curve_fit_kwargs(func, x, y, 2000)   # audit 2026-09-22 A1

    best_aicc = None
    best_sse  = float("inf")

    for p0 in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(p0=p0, **cf_kwargs)
            with np.errstate(all="ignore"):
                y_pred = func.func(x, *popt)
            mets = compute_metrics(y, y_pred, k)
            # Reject NaN-masking parameter vectors, exactly as the main cascade
            # does (review B6).  compute_metrics scores only the finite points,
            # so a fit that is non-finite at most x would otherwise report a
            # tiny AICc on a handful of points and "win" the perturbation
            # trial.  Common support or nothing.
            if mets.get("n_used", 0) < n:
                continue
            sse  = mets.get("sse", float("inf"))
            aicc = mets.get("aicc")
            if (sse is not None and np.isfinite(sse) and sse < best_sse):
                best_sse  = sse
                best_aicc = (float(aicc)
                             if aicc is not None and np.isfinite(aicc) else None)
        except Exception:
            continue

    return best_aicc, best_sse


def main(level: float = DEFAULT_LEVEL, n_runs: int = N_PERTURB_RUNS):
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED + 2000)
    sfx = "" if abs(level - DEFAULT_LEVEL) < 1e-12 else f"_pct{level*100:g}"

    # The REPORTED winner, by family: what the paper's master table claims.
    reported = {}
    if os.path.exists(BEST_FITS_CSV):
        bf = pd.read_csv(BEST_FITS_CSV)
        reported = {int(r.dataset_id): canonical_func_name(str(r.best_aicc_func))
                    for _, r in bf.iterrows() if pd.notna(r.best_aicc_func)}

    func_names = [f.name for f in FUNCTION_REGISTRY]
    stability_rows = []
    report_lines   = [
        "=" * 72,
        "Digitization-Noise Sensitivity Report",
        f"  Y noise: ±{level*100:.2f}% of y-range per point "
        f"(uniform; RMS {level*100/np.sqrt(3):.2f}%); x is not jittered",
        f"  Perturbation runs: {n_runs} per dataset",
        "  Label from RETENTION of the reported winner (family-merged),",
        "  not from the modal perturbed winner (review D1).",
        "=" * 72,
        "",
    ]

    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        ds_desc  = DATASET_DESCRIPTIONS.get(ds_id, "")

        try:
            x_raw, y_raw = load_dataset(ds_id)
        except Exception as e:
            print(f"  SKIP {ds_label}: {e}")
            continue

        y_range = float(np.max(y_raw) - np.min(y_raw))
        y_noise = level * y_range

        print(f"{ds_label} (n={len(x_raw)})  y_noise=±{y_noise:.3g}", flush=True)

        def trial_winner(y_data):
            """AICc winner of one trial.  x is never jittered, so every form
            sees the identical (x_raw, y_data) point set."""
            best_aicc_val, best_func = float("inf"), None
            for func in FUNCTION_REGISTRY:
                if len(x_raw) <= func.n_params:
                    continue
                aicc_val, _ = _fit_fast(func, x_raw, y_data, ds_id, rng)
                if aicc_val is not None and aicc_val < best_aicc_val:
                    best_aicc_val, best_func = aicc_val, func.name
            return best_func

        rep = reported.get(ds_id)

        # zero-jitter control: can the light fitter find the reported winner
        # on the clean curve at all?
        zero_hits = 0
        for _ in range(N_ZERO_CONTROL):
            w0 = trial_winner(y_raw)
            if w0 is not None and rep is not None and canonical_func_name(w0) == rep:
                zero_hits += 1
        zero_retention = zero_hits / N_ZERO_CONTROL

        winner_counts = {fn: 0 for fn in func_names}
        winner_counts["no_winner"] = 0

        for run_idx in range(n_runs):
            y_jit = y_raw + rng.uniform(-y_noise, y_noise, size=len(y_raw))
            best_func = trial_winner(y_jit)
            if best_func is not None:
                winner_counts[best_func] += 1
            else:
                winner_counts["no_winner"] += 1

        # Retention of the REPORTED winner (family-merged) — the label (D1)
        retained = sum(c for fn, c in winner_counts.items()
                       if fn != "no_winner" and rep is not None
                       and canonical_func_name(fn) == rep)
        retention = retained / n_runs if rep is not None else float("nan")
        if not np.isfinite(retention):
            stability = "UNKNOWN"
        elif zero_retention < 1.0:
            # the light fitter misses the reported winner without any noise:
            # retention would measure the optimiser (audit 2026-09-22)
            stability = "UNRESOLVED"
        elif retention >= ROBUST_THRESH:
            stability = "ROBUST"
        elif retention >= STABLE_THRESH:
            stability = "MODERATELY STABLE"
        else:
            stability = "SENSITIVE"

        # Modal perturbed winner — kept as a SECOND column (the v1 quantity)
        top_func  = max((fn for fn in func_names), key=lambda fn: winner_counts[fn])
        top_frac  = winner_counts[top_func] / n_runs

        # Collect top-3 contenders
        sorted_winners = sorted(
            [(fn, c) for fn, c in winner_counts.items() if fn != "no_winner" and c > 0],
            key=lambda x: -x[1],
        )

        # Row for stability CSV
        row = {"dataset_id": ds_id, "dataset_label": ds_label,
               "stability": stability,
               "reported_winner": rep,
               "retention_of_reported_winner": round(retention, 4)
                                               if np.isfinite(retention) else None,
               "zero_jitter_retention": round(zero_retention, 4),
               "modal_winner": top_func,
               "modal_winner_share": round(top_frac, 4),
               "noise_level": level, "n_runs": n_runs,
               "excluded": ds_id not in CORPUS_V2_SET}
        for fn in func_names:
            row[fn] = winner_counts[fn]
        row["no_winner"] = winner_counts["no_winner"]
        stability_rows.append(row)

        # Text report entry
        contenders_str = "  ".join(f"{fn}:{c}" for fn, c in sorted_winners[:3])
        ret_s = f"{retention*100:3.0f}%" if np.isfinite(retention) else " --"
        report_lines.append(
            f"  {ds_label:8s}  n={len(x_raw):3d}  {stability:<20s}  "
            f"retain({rep})={ret_s}  modal={top_func} ({top_frac*100:.0f}%)"
            f"   [{contenders_str}]"
        )
        print(f"  → {stability}: retention({rep})={ret_s}  "
              f"modal={top_func} ({top_frac*100:.0f}%)")

    # Save results
    stability_path = os.path.join(ANALYSIS_DIR, f"perturbation_stability{sfx}.csv")
    report_path    = os.path.join(ANALYSIS_DIR, f"perturbation_report{sfx}.txt")

    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(stability_path, index=False)

    # Aggregate robustness tally over corpus v2 (config.CORPUS_V2_SET)
    inc_rows = [r for r in stability_rows if not r["excluded"]]
    excluded_present = sorted(r["dataset_label"] for r in stability_rows if r["excluded"])
    tally = {}
    for r in inc_rows:
        tally[r["stability"]] = tally.get(r["stability"], 0) + 1
    report_lines += ["",
                     "=" * 72,
                     f"Robustness tally over {len(inc_rows)} datasets "
                     f"(excludes {', '.join(excluded_present) if excluded_present else 'none'})",
                     "=" * 72]
    for label in ("ROBUST", "MODERATELY STABLE", "SENSITIVE", "UNRESOLVED",
                  "UNKNOWN"):
        if label in ("UNKNOWN", "UNRESOLVED") and not tally.get(label):
            continue
        report_lines.append(f"  {label:<20s}: {tally.get(label, 0)}")
    _ret = [r["retention_of_reported_winner"] for r in inc_rows
            if r["retention_of_reported_winner"] is not None]
    if _ret:
        report_lines.append(
            f"  median retention of the reported winner: {np.median(_ret):.2f}")

    report_lines += ["",
                     "=" * 72,
                     "Legend",
                     "=" * 72,
                     f"  ROBUST           : reported winner retained in ≥{ROBUST_THRESH*100:.0f}% of trials",
                     f"  MODERATELY STABLE: reported winner retained in ≥{STABLE_THRESH*100:.0f}% of trials",
                     f"  SENSITIVE        : reported winner retained in < {STABLE_THRESH*100:.0f}% of trials",
                     f"  UNRESOLVED       : the light fitter misses the reported winner on the",
                     f"                     clean curve in the zero-jitter control ({N_ZERO_CONTROL} fits)",
                     "  (families merged: hamann=gamma_peak, amdahl=mm)",
                     "",
                     f"Full table: {stability_path}",
                     ""]
    report_text = "\n".join(report_lines)
    with open(report_path, "w") as fh:
        fh.write(report_text)

    print("\n" + report_text)
    print(f"Outputs written to {ANALYSIS_DIR}/")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--level", type=float, default=DEFAULT_LEVEL,
                    help="y-jitter half-width as a fraction of the y-range "
                         f"(default {DEFAULT_LEVEL:.4f}, config.JITTER_LEVEL)")
    ap.add_argument("--runs", type=int, default=N_PERTURB_RUNS,
                    help=f"trials per dataset (default {N_PERTURB_RUNS})")
    a = ap.parse_args()
    main(level=a.level, n_runs=a.runs)
