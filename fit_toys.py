#!/usr/bin/env python3
"""
fit_toys.py — Fit all 26 functions to the 6 toy datasets and produce
per-dataset plots.

Reuses the fitting machinery from fit_all.py without modifying it.

Usage:
    python3 fit_toys.py

Output:
    results/plots/per_dataset/toy_*/ — individual fit PNGs (26 per dataset)
    results/plots/summary_per_dataset/toy_*_all_fits.png — summary grids
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from config import GENERATED_DIR, RESULTS_DIR, RANDOM_SEED
from functions import FUNCTION_REGISTRY, FUNC_COLORS
from metrics import summarize_dataset
from plot_utils import plot_individual, plot_summary_dataset
from fit_all import (
    prepare_xy, fit_one, FitResult, clean_dataset,
    write_all_metrics_csv,
)

# ---------------------------------------------------------------------------
# Toy dataset definitions
# ---------------------------------------------------------------------------
# Each toy gets a stable numeric id in the 101-106 range so its rows in
# toy_metrics.csv are attributable (P0.4).  ids never collide with the 1-33
# real datasets, so DATASET_P0_OVERRIDES / get_p0 fall through to defaults.

TOY_DATASETS = {
    "toy_sharp_onset": {
        "id": 101,
        "file": "toy_sharp_onset.csv",
        "y_label": "station utilization",
        "description": "Swarmy Mode A: sharp onset (station bottleneck)",
    },
    "toy_distributed_interference": {
        "id": 102,
        "file": "toy_distributed_interference.csv",
        "y_label": "free robot-steps",
        "description": "Swarmy Mode B: distributed interference",
    },
    "toy_nasch_traffic": {
        "id": 103,
        "file": "toy_nasch_traffic.csv",
        "y_label": "flow (cells/timestep)",
        "description": "Nagel-Schreckenberg traffic model",
    },
    "toy_nasch_vdr": {
        "id": 104,
        "file": "toy_nasch_vdr.csv",
        "y_label": "flow (cells/timestep)",
        "description": "VDR slow-to-start traffic CA (Barlovic et al. 1998)",
    },
    "toy_nasch_krauss": {
        "id": 105,
        "file": "toy_nasch_krauss.csv",
        "y_label": "flow (cells/timestep)",
        "description": "Krauss continuous-velocity traffic CA (Krauss 1998)",
    },
    "toy_nasch_p001": {
        "id": 106,
        "file": "toy_nasch_p001.csv",
        "y_label": "flow (cells/timestep)",
        "description": "NaSch traffic model, p=0.01 (pre-fix 'VDR' run — "
                       "slow-to-start rule was dead code, see "
                       "docs/PLAN_NASCH_REVISIT.md F1)",
    },
    "toy_stick_pulling_total": {
        "id": 107,
        "file": "toy_stick_pulling_total.csv",
        "y_label": "collaborations/min",
        "description": "ARGoS stick-pulling reproduction (Ijspeert 2001), "
                       "total rate at fixed Gamma=400s, 120 seeds "
                       "(sims/stickPulling/)",
    },
    "toy_stick_pulling_per_robot": {
        "id": 108,
        "file": "toy_stick_pulling_per_robot.csv",
        "y_label": "collaborations/robot/min",
        "description": "ARGoS stick-pulling reproduction, per-robot rate at "
                       "fixed Gamma=400s, 120 seeds",
    },
    "toy_stick_pulling_envelope": {
        "id": 109,
        "file": "toy_stick_pulling_envelope.csv",
        "y_label": "collaborations/min",
        "description": "ARGoS stick-pulling reproduction, Gamma-envelope "
                       "(max over Gamma; Fig. 9's 'optimal' definition) — "
                       "for the ladder study, docs/PLAN_STICK_PULLING.md 5",
    },
    "toy_lmapf_empty": {
        "id": 110, "file": "toy_lmapf_empty.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, empty-32-32, extended to ~98% "
                       "agent density (sims/lmapf/; ds35 is its published window)",
    },
    "toy_lmapf_random10": {
        "id": 111, "file": "toy_lmapf_random10.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, random-32-32-10, extended sweep "
                       "(published window = ds36)",
    },
    "toy_lmapf_random20": {
        "id": 112, "file": "toy_lmapf_random20.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, random-32-32-20, extended sweep "
                       "(published window = ds37)",
    },
    "toy_lmapf_warehouse": {
        "id": 113, "file": "toy_lmapf_warehouse.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, warehouse_small, extended sweep "
                       "(published window = ds38)",
    },
    "toy_lmapf_sortation": {
        "id": 114, "file": "toy_lmapf_sortation.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, sortation_small, extended sweep "
                       "(published window = ds39)",
    },
    "toy_lmapf_paris": {
        "id": 115, "file": "toy_lmapf_paris.csv",
        "y_label": "throughput (goals/timestep)",
        "description": "LMAPF-R2 Causal PIBT, Paris_1_256_small, extended sweep. "
                       "Peak at N=384 lies outside the published window ds40 — "
                       "the catastrophic-extrapolation case, docs/RESULTS_LMAPF.md",
    },
}

# id -> toy name, for tagging toy_metrics.csv
TOY_ID_TO_NAME = {info["id"]: name for name, info in TOY_DATASETS.items()}


def load_toy(name: str) -> tuple[np.ndarray, np.ndarray]:
    path = os.path.join(GENERATED_DIR, TOY_DATASETS[name]["file"])
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    return clean_dataset(x, y, ds_id=TOY_DATASETS[name]["id"])


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    # Create output directories
    for sub in ["plots/per_dataset", "plots/summary_per_dataset", "metrics"]:
        os.makedirs(os.path.join(RESULTS_DIR, sub), exist_ok=True)

    all_results: list[FitResult] = []

    for ds_name, ds_info in TOY_DATASETS.items():
        toy_id  = ds_info["id"]
        y_label = ds_info["y_label"]
        ds_desc = ds_info["description"]

        print(f"\n{'='*64}")
        print(f"  {ds_name}  —  {ds_desc}")
        print(f"{'='*64}")

        try:
            x_raw, y_raw = load_toy(ds_name)
        except Exception as e:
            print(f"  ERROR loading {ds_name}: {e}")
            continue

        print(f"  n={len(x_raw)}  x=[{x_raw.min():.4g}, {x_raw.max():.4g}]"
              f"  y=[{y_raw.min():.4g}, {y_raw.max():.4g}]")

        ds_results: list[FitResult] = []

        for func in FUNCTION_REGISTRY:
            print(f"    {func.display_name:22s} ... ", end="", flush=True)

            # toy_id (101-105) is not in DATASET_P0_OVERRIDES, so get_p0
            # falls through to defaults — no dataset-specific seeds for toys.
            x_fit, y_fit = prepare_xy(x_raw, y_raw, func, ds_id=toy_id)

            if len(x_fit) <= func.n_params:
                msg = f"SKIP  (only {len(x_fit)} pts, need >{func.n_params})"
                print(msg)
                result = FitResult(
                    dataset_id=toy_id, func_name=func.name,
                    x_data=x_fit, y_data=y_fit, y_pred=None,
                    params=None, stderr=None, pcov=None,
                    converged=False, fallback_used=False,
                    n_restarts_tried=0, best_restart_index=-1,
                    n_points=len(x_fit), n_params=func.n_params,
                    sse=None, rmse=None, r2=None, aic=None, bic=None,
                    reduced_chi2=None,
                    error_msg="insufficient data",
                )
                ds_results.append(result)
                all_results.append(result)
                continue

            result = fit_one(toy_id, func, x_fit, y_fit, rng)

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
            plot_dir = os.path.join(RESULTS_DIR, "plots", "per_dataset", ds_name)
            os.makedirs(plot_dir, exist_ok=True)
            plot_path = os.path.join(plot_dir, f"{ds_name}_{func.name}.png")
            color = FUNC_COLORS[FUNCTION_REGISTRY.index(func)]
            plot_individual(
                result=result,
                func=func,
                color=color,
                output_path=plot_path,
                y_label=y_label,
                dataset_description=ds_desc,
            )

        # Summary plot
        summary_path = os.path.join(
            RESULTS_DIR, "plots", "summary_per_dataset",
            f"{ds_name}_all_fits.png"
        )
        plot_summary_dataset(
            results=ds_results,
            funcs=FUNCTION_REGISTRY,
            colors=FUNC_COLORS,
            dataset_label=ds_name,
            dataset_description=ds_desc,
            output_path=summary_path,
            y_label=y_label,
        )

        # Print best fits for this dataset
        summary = summarize_dataset(ds_results)
        print(f"\n  Best by R²:   {summary['best_r2_func']}"
              f"  (R²={summary['best_r2_value']:.4f})")
        print(f"  Best by AICc: {summary['best_aicc_func']}"
              f"  (AICc={summary['best_aicc_value']:.1f})")

    # Metrics CSV for toy datasets, tagged with a dataset_name column so each
    # toy's rows are attributable (P0.4 — previously all rows had dataset_id=0).
    metrics_path = os.path.join(RESULTS_DIR, "metrics", "toy_metrics.csv")
    write_all_metrics_csv(all_results, metrics_path)
    df_toy = pd.read_csv(metrics_path)
    df_toy.insert(1, "dataset_name",
                  df_toy["dataset_id"].map(TOY_ID_TO_NAME).fillna("unknown"))
    df_toy.to_csv(metrics_path, index=False, float_format="%.17g")
    print(f"\n  Wrote {metrics_path}")

    n_converged = sum(1 for r in all_results if r.converged)
    n_total = len(all_results)
    print(f"\n  Fits: {n_converged}/{n_total} converged")
    print(f"  Results in: {RESULTS_DIR}/plots/per_dataset/toy_*/")


if __name__ == "__main__":
    main()
