"""
analysis_aicc.py — AICc-based model selection analysis.

Loads results/metrics/all_metrics.csv, computes AICc where missing
(backward-compatible with older CSV files lacking the aicc column),
ranks models per dataset by ΔAICc, compares AIC vs AICc winners, and
writes summary tables and a text report.

Usage:
    python3 analysis_aicc.py

Outputs (in results/analysis/):
    aicc_full_table.csv   — all (dataset, model) rows with AIC, AICc, ΔAICc, Akaike weight
    aicc_winners.csv      — per-dataset: best by AIC, best by AICc, whether they agree
    aicc_report.txt       — human-readable summary
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, N_DATASETS, DATASET_LABELS,
                    DATASET_DESCRIPTIONS, CORPUS_V2_SET)
from functions import canonical_func_name

ANALYSIS_DIR = os.path.join(RESULTS_DIR, "analysis")


def _compute_aicc(aic: float, k: int, n: int) -> float:
    """AICc from the stored AIC: the small-sample correction uses the same
    effective parameter count K = k + 1 as metrics.information_criteria."""
    from metrics import effective_k
    K = effective_k(k)
    if not np.isfinite(aic) or n <= K + 1:
        return float("nan")
    return aic + 2.0 * K * (K + 1) / (n - K - 1)


def _akaike_weights(delta_aicc: np.ndarray) -> np.ndarray:
    """Convert ΔAICc values to Akaike weights (sum to 1, NaN → 0)."""
    d = np.where(np.isfinite(delta_aicc), delta_aicc, np.inf)
    exp_d = np.exp(-0.5 * d)
    total = np.sum(exp_d)
    if total == 0:
        return np.zeros_like(delta_aicc, dtype=float)
    return exp_d / total


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)

    metrics_path = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
    df = pd.read_csv(metrics_path)

    # Ensure aicc column exists; compute from AIC if absent or partially missing
    if "aicc" not in df.columns:
        df["aicc"] = np.nan
    missing_aicc = df["aicc"].isna() & df["aic"].notna()
    if missing_aicc.any():
        df.loc[missing_aicc, "aicc"] = df[missing_aicc].apply(
            lambda row: _compute_aicc(row["aic"], int(row["n_params"]),
                                      int(row["n_points"])),
            axis=1,
        )

    # Keep only converged fits with finite AICc
    df_conv = df[df["converged"] == True].copy()

    # -------------------------------------------------------------------------
    # Per-dataset: compute ΔAICc and Akaike weights
    # -------------------------------------------------------------------------
    all_rows = []
    winner_rows = []

    for ds_id in range(1, N_DATASETS + 1):
        sub = df_conv[df_conv["dataset_id"] == ds_id].copy()
        if sub.empty:
            continue

        # AICc ranking
        sub_aicc = sub[sub["aicc"].notna() & sub["aicc"].apply(np.isfinite)]
        if not sub_aicc.empty:
            min_aicc = sub_aicc["aicc"].min()
            sub = sub.copy()
            sub["delta_aicc"] = sub["aicc"] - min_aicc
            weights = _akaike_weights(sub["delta_aicc"].values)
            sub["w_aicc"] = weights
            best_aicc_row = sub_aicc.loc[sub_aicc["aicc"].idxmin()]
            best_aicc_func  = best_aicc_row["func_name"]
            best_aicc_value = best_aicc_row["aicc"]
        else:
            sub["delta_aicc"] = np.nan
            sub["w_aicc"]     = np.nan
            best_aicc_func    = None
            best_aicc_value   = np.nan

        # AIC ranking (for comparison)
        sub_aic = sub[sub["aic"].notna() & sub["aic"].apply(np.isfinite)]
        if not sub_aic.empty:
            min_aic  = sub_aic["aic"].min()
            sub["delta_aic"] = sub["aic"] - min_aic
            best_aic_func  = sub_aic.loc[sub_aic["aic"].idxmin(), "func_name"]
            best_aic_value = sub_aic["aic"].min()
        else:
            sub["delta_aic"] = np.nan
            best_aic_func    = None
            best_aic_value   = np.nan

        # Competitive model set.  Deduplicated BY FAMILY (review B4): hamann and
        # gamma_peak are the same model under c -> -c, amdahl and mm are the same
        # model under reparametrisation, so counting both inflates the set.
        # n_competitive_raw keeps the old per-registered-form count for the v1
        # record; every v2 statistic reads n_competitive.
        if "delta_aicc" in sub:
            sub = sub.assign(fam=sub.func_name.map(canonical_func_name))
            comp2 = sub[sub["delta_aicc"] < 2.0]
            comp4 = sub[sub["delta_aicc"] < 4.0]
            n_competitive       = int(comp2["fam"].nunique())
            n_competitive_raw   = int(len(comp2))
            n_competitive4      = int(comp4["fam"].nunique())
            n_competitive4_raw  = int(len(comp4))
        else:
            n_competitive = n_competitive_raw = 0
            n_competitive4 = n_competitive4_raw = 0

        for _, row in sub.iterrows():
            all_rows.append({
                "dataset_id":   ds_id,
                "dataset_label": DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}"),
                "func_name":    row["func_name"],
                "n_points":     row["n_points"],
                "n_params":     row["n_params"],
                "r2":           row["r2"],
                "sse":          row["sse"],
                "aic":          row["aic"],
                "aicc":         row.get("aicc", np.nan),
                "delta_aic":    row.get("delta_aic", np.nan),
                "delta_aicc":   row.get("delta_aicc", np.nan),
                "w_aicc":       row.get("w_aicc", np.nan),
            })

        winner_rows.append({
            "dataset_id":       ds_id,
            "dataset_label":    DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}"),
            "description":      DATASET_DESCRIPTIONS.get(ds_id, ""),
            "n_data":           sub["n_points"].max(),
            "best_aic_func":    best_aic_func,
            "best_aic_value":   best_aic_value,
            "best_aicc_func":   best_aicc_func,
            "best_aicc_value":  best_aicc_value,
            "agree":            best_aic_func == best_aicc_func,
            "n_competitive":    n_competitive,
            "n_competitive_raw": n_competitive_raw,
            "n_competitive4":   n_competitive4,
            "n_competitive4_raw": n_competitive4_raw,
            "excluded":         ds_id not in CORPUS_V2_SET,
        })

    full_table  = pd.DataFrame(all_rows)
    winner_table = pd.DataFrame(winner_rows)

    # -------------------------------------------------------------------------
    # Save tables
    # -------------------------------------------------------------------------
    full_table_path   = os.path.join(ANALYSIS_DIR, "aicc_full_table.csv")
    winner_table_path = os.path.join(ANALYSIS_DIR, "aicc_winners.csv")
    report_path       = os.path.join(ANALYSIS_DIR, "aicc_report.txt")

    full_table.sort_values(["dataset_id", "delta_aicc"], inplace=True)
    full_table.to_csv(full_table_path,   index=False, float_format="%.4f")
    winner_table.to_csv(winner_table_path, index=False, float_format="%.4f")

    # -------------------------------------------------------------------------
    # Text report
    # -------------------------------------------------------------------------
    # Aggregate statistics cover corpus v2 (config.CORPUS_V2_SET, frozen 2026-09);
    # per-dataset rows for all datasets are still written to the CSV.
    inc = winner_table[~winner_table["excluded"]]
    excluded_present = sorted(winner_table.loc[winner_table["excluded"], "dataset_label"])

    n_agree    = int(inc["agree"].sum())
    n_total    = len(inc)
    n_disagree = n_total - n_agree
    disagree_ds = inc[~inc["agree"]]

    lines = [
        "=" * 72,
        "AICc Model Selection Report",
        "=" * 72,
        "",
        f"Datasets analysed : {n_total}  (excluded from aggregates: "
        f"{', '.join(excluded_present) if excluded_present else 'none'})",
        f"AIC == AICc winner: {n_agree}/{n_total}  ({100*n_agree/max(n_total,1):.0f}%)",
        f"AIC != AICc winner: {n_disagree}/{n_total}",
        "",
    ]

    if n_disagree > 0:
        lines.append("Datasets where AIC and AICc select different winners:")
        lines.append("-" * 72)
        for _, row in disagree_ds.iterrows():
            lines.append(
                f"  {row['dataset_label']:8s} n={int(row['n_data']):3d}  "
                f"AIC→{row['best_aic_func']:<16s}  "
                f"AICc→{row['best_aicc_func']}"
            )
    else:
        lines.append("AIC and AICc select the same winner on every dataset.")

    lines += [
        "",
        "=" * 72,
        "Competitive model sets (ΔAICc < 2)",
        "=" * 72,
    ]
    lines.append("  (families, hamann=gamma_peak and amdahl=mm merged; the raw"
                 " per-form count follows in brackets)")
    for _, row in winner_table.iterrows():
        n_comp = int(row["n_competitive"])
        lines.append(
            f"  {row['dataset_label']:8s}  n={int(row['n_data']):3d}  "
            f"winner={row['best_aicc_func']:<16s}  "
            f"ΔAICc<2: {n_comp} famil{'ies' if n_comp != 1 else 'y'} "
            f"[{int(row['n_competitive_raw'])} forms]"
        )
    lines += [
        "",
        f"  Corpus v2 ({n_total} datasets), competitive-set size by family:",
        f"    winner stands alone at ΔAICc<2 : "
        f"{int((inc.n_competitive == 1).sum())}/{n_total}",
        f"    winner stands alone at ΔAICc<4 : "
        f"{int((inc.n_competitive4 == 1).sum())}/{n_total}",
        f"    median set size (ΔAICc<2)      : "
        f"{float(inc.n_competitive.median()):.0f}   max {int(inc.n_competitive.max())}",
        f"    median set size (ΔAICc<4)      : "
        f"{float(inc.n_competitive4.median()):.0f}   max {int(inc.n_competitive4.max())}",
    ]

    lines += [
        "",
        "=" * 72,
        f"AICc winner counts across {n_total} datasets (excludes "
        f"{', '.join(excluded_present) if excluded_present else 'none'})",
        "=" * 72,
    ]
    counts = inc["best_aicc_func"].value_counts()
    for func, cnt in counts.items():
        lines.append(f"  {func:<20s}  {cnt:2d} dataset(s)")

    lines += ["", f"Full table  : {full_table_path}",
              f"Winners CSV : {winner_table_path}", ""]

    report_text = "\n".join(lines)
    with open(report_path, "w") as fh:
        fh.write(report_text)

    print(report_text)
    print(f"\nOutputs written to {ANALYSIS_DIR}/")


if __name__ == "__main__":
    main()
