#!/usr/bin/env python3
"""
generate_report.py — Generate publication-quality figures for the tech report.

Creates composite figures that are more informative than the individual
per-dataset plots, specifically designed for the tech report paper.

Output: report_figures/ directory with all generated PNGs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "report_figures")
os.makedirs(FIG_DIR, exist_ok=True)

from config import (DATASET_DESCRIPTIONS, DATASET_Y_LABELS, N_DATASETS,
                    DATASET_X_LABELS, DEFAULT_X_LABEL, CORPUS_V2_SET,
                    DATASET_DIR, GENERATED_DIR)
from functions import FUNCTION_REGISTRY, FUNCTION_MAP


def x_label_for(ds_id):
    """Per-dataset x-axis label (most are group size N; a few differ)."""
    return DATASET_X_LABELS.get(ds_id, DEFAULT_X_LABEL)

# Load metrics
ALL_METRICS = pd.read_csv(os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv"))
BEST_FITS = pd.read_csv(os.path.join(RESULTS_DIR, "metrics", "best_fits.csv"))

# ---------------------------------------------------------------------------
# Figure 1: Dataset gallery — show raw data for a representative subset
# ---------------------------------------------------------------------------
def fig_dataset_gallery():
    """6x3 grid showing 18 representative datasets."""
    # Pick a representative subset spanning different curve shapes
    selected = [1, 4, 5, 8, 9, 10, 11, 14, 15, 16, 18, 22, 23, 25, 28, 29, 30, 33]
    nrows, ncols = 3, 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 8))
    axes = axes.flatten()

    for i, ds_id in enumerate(selected):
        ax = axes[i]
        path = os.path.join(DATASET_DIR, f"{ds_id}.csv")
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        ax.scatter(df["x"], df["y"], s=12, alpha=0.7, color="#333333", edgecolors="none")
        ax.set_title(f"ds{ds_id:02d} (n={len(df)})", fontsize=8, fontweight="bold")
        ax.tick_params(labelsize=6)
        # Per-dataset axis labels (most are group size N; a few differ)
        ax.set_xlabel(x_label_for(ds_id), fontsize=6)
        if i % ncols == 0:
            ax.set_ylabel("y", fontsize=7)

    plt.suptitle("Representative Scalability Datasets", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig1_dataset_gallery.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig1_dataset_gallery.png")


# ---------------------------------------------------------------------------
# Figure 2: Function family overview — schematic curves
# ---------------------------------------------------------------------------
def fig_function_families():
    """Show representative shapes for each function family."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))

    x = np.linspace(0.5, 100, 500)

    # Monotone growth
    ax = axes[0]
    ax.plot(x, 0.5 * x, label="Linear", color="#bcbd22", linewidth=1.5)
    ax.plot(x, 8 * x**0.7, label="Power law", color="#aec7e8", linewidth=1.5)
    ax.plot(x, 500 * x / (20 + x), label="Michaelis-Menten", color="#98df8a", linewidth=1.5)
    ax.plot(x, 400 / (1 + np.exp(-0.08 * (x - 40))), label="Logistic", color="#f7b6d2", linewidth=1.5)
    ax.plot(x, 400 / (1 + np.exp(-0.08 * (x - 40)))**0.5, label="Richards", color="#e7969c", linewidth=1.5)
    ax.set_title("Monotone / Saturating", fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, loc="lower right")

    # Peaked curves
    ax = axes[1]
    ax.plot(x, 5 * x * np.exp(-0.03 * x), label="Peaked decay (f)", color="#e377c2", linewidth=1.5)
    ax.plot(x, 3 * x**1.2 * np.exp(-0.04 * x), label="Hamann", color="#d62728", linewidth=1.5)
    ax.plot(x, 3 * x**1.2 * np.exp(-0.04 * x**0.7), label="Gen. Hamann", color="#843c39", linewidth=1.5)
    ax.plot(x, 200 * np.exp(-(np.log(x) - 3.5)**2 / (2 * 0.8**2)), label="Lognormal peak", color="#7b4173", linewidth=1.5)
    ax.set_title("Peaked / Unimodal", fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, loc="upper right")

    # Rational / Physics-inspired
    ax = axes[2]
    ax.plot(x, 2 * x**1.3 / (1 + (x / 30)**2.5), label="Double power", color="#637939", linewidth=1.5)
    ax.plot(x, 0.5 * x**2.0 / (np.exp(0.04 * x) - 1), label="Planck-form", color="#5254a3", linewidth=1.5)
    ax.plot(x, 50 * x / (1 + 0.01 * (x - 1) + 0.001 * x * (x - 1)), label="Gunther (USL)", color="#1f77b4", linewidth=1.5)
    ax.plot(x, x / (0.5 + 0.001 * x**2), label="Hayes", color="#8c564b", linewidth=1.5)
    ax.set_title("Rational / Physics-Inspired", fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, loc="upper right")

    # Polynomial interference
    ax = axes[3]
    ax.plot(x, 8 * x - 0.6 * x * np.sqrt(x), label="Electrolyte", color="#ff7f0e", linewidth=1.5)
    ax.plot(x, 8 * x - 0.4 * x * np.sqrt(x) - 0.005 * x**2, label="Electrolyte2", color="#9467bd", linewidth=1.5)
    ax.plot(x, 50 + 5 * x - 0.06 * x**2, label="Quad. peak", color="#ad494a", linewidth=1.5)
    ax.set_title("Polynomial Interference", fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, loc="upper right")

    for ax in axes:
        ax.set_xlabel("x (team size)", fontsize=7)
        ax.set_ylabel("y (performance)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)

    plt.suptitle("Function Families: Representative Curve Shapes", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_function_families.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig2_function_families.png")


# ---------------------------------------------------------------------------
# Figure 3: AICc win distribution — bar chart
# ---------------------------------------------------------------------------
def fig_aicc_wins():
    """Bar chart of AICc wins per function (corpus v2, 32 datasets)."""
    bf_inc = BEST_FITS[BEST_FITS["dataset_id"].isin(CORPUS_V2_SET)]
    # Count wins
    wins = bf_inc["best_aicc_func"].value_counts()
    # Also count R2 wins for comparison
    r2_wins = bf_inc["best_r2_func"].value_counts()

    # All function names
    func_names = [f.name for f in FUNCTION_REGISTRY]
    aicc_counts = [wins.get(f, 0) for f in func_names]
    r2_counts = [r2_wins.get(f, 0) for f in func_names]

    # Sort by AICc wins
    order = np.argsort(aicc_counts)[::-1]
    func_names_sorted = [func_names[i] for i in order]
    aicc_sorted = [aicc_counts[i] for i in order]
    r2_sorted = [r2_counts[i] for i in order]

    # Only show functions with at least 1 win in either
    mask = [a > 0 or r > 0 for a, r in zip(aicc_sorted, r2_sorted)]
    func_names_sorted = [f for f, m in zip(func_names_sorted, mask) if m]
    aicc_sorted = [a for a, m in zip(aicc_sorted, mask) if m]
    r2_sorted = [r for r, m in zip(r2_sorted, mask) if m]

    fig, ax = plt.subplots(figsize=(10, 4))
    x_pos = np.arange(len(func_names_sorted))
    bar_width = 0.35
    ax.bar(x_pos - bar_width/2, aicc_sorted, bar_width, label="AICc wins", color="#2ca02c", alpha=0.85)
    ax.bar(x_pos + bar_width/2, r2_sorted, bar_width, label="R² wins", color="#1f77b4", alpha=0.65)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(func_names_sorted, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Number of datasets", fontsize=10)
    ax.set_title("Model Selection Wins Across 32 Unique Datasets", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(max(aicc_sorted), max(r2_sorted)) + 1)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_aicc_wins.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig3_aicc_wins.png")


# ---------------------------------------------------------------------------
# Figure 4: Best R² per dataset — horizontal bar chart (cleaner than existing)
# ---------------------------------------------------------------------------
def fig_best_r2_per_dataset():
    """Horizontal bar chart showing best R² and winning function per dataset."""
    fig, ax = plt.subplots(figsize=(8, 10))

    ds_ids = list(range(1, N_DATASETS + 1))
    r2_vals = []
    func_labels = []
    colors = []

    # Color map for function families
    func_family_colors = {
        "double_power": "#637939",
        "electrolyte2": "#9467bd",
        "gen_hamann": "#843c39",
        "richards": "#e7969c",
        "quad_peak": "#ad494a",
        "gunther": "#1f77b4",
        "logistic": "#f7b6d2",
        "planck": "#5254a3",
        "gumbel": "#17becf",
        "lognormal_peak": "#7b4173",
        "hamann": "#d62728",
        "f": "#e377c2",
        "hamel": "#2ca02c",
        "linear": "#bcbd22",
        "gamma_peak": "#a55194",
    }

    for ds_id in ds_ids:
        row = BEST_FITS[BEST_FITS["dataset_id"] == ds_id].iloc[0]
        r2 = row["best_r2_value"]
        func = row["best_r2_func"]
        r2_vals.append(r2)
        func_labels.append(func)
        colors.append(func_family_colors.get(func, "#7f7f7f"))

    y_pos = np.arange(len(ds_ids))
    bars = ax.barh(y_pos, r2_vals, color=colors, height=0.7, edgecolor="white", linewidth=0.3)

    ax.set_yticks(y_pos)
    ylabels = [f"ds{d:02d}" for d in ds_ids]
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Best R²", fontsize=10)
    ax.set_title("Best-Fitting Function per Dataset (by R²)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.axvline(x=0.9, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)

    # Annotate with function name and R²
    for i, (r2, func) in enumerate(zip(r2_vals, func_labels)):
        ax.text(r2 + 0.01, i, f"{func} (R²={r2:.3f})", va="center", fontsize=6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_best_r2_per_dataset.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig4_best_r2_per_dataset.png")


# ---------------------------------------------------------------------------
# Figure 5: Nesting hierarchy diagram
# ---------------------------------------------------------------------------
def fig_nesting_hierarchy():
    """Show the nesting relationships between functions."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def draw_box(x, y, label, formula, color, width=2.2, height=0.7):
        box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                             boxstyle="round,pad=0.1", facecolor=color, edgecolor="black",
                             linewidth=1.0, alpha=0.85)
        ax.add_patch(box)
        ax.text(x, y + 0.08, label, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x, y - 0.15, formula, ha="center", va="center", fontsize=6, fontstyle="italic")

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + 0.1, my, label, fontsize=6, color="gray", fontstyle="italic")

    # Row 1: 4-parameter functions
    draw_box(2, 4, "Gen. Hamann (4p)", "ax^b exp(cx^d)", "#ffcccc")
    draw_box(6, 4, "Double Power (4p)", "ax^b/(1+(x/K)^c)", "#ccffcc")
    draw_box(10, 4, "Richards (4p)", "L/(1+e^(-k(x-x0)))^v", "#cce5ff")

    # Row 2: 3-parameter functions
    draw_box(1, 2.5, "Hamann (3p)", "ax^b exp(cx)", "#ffdddd")
    draw_box(3.5, 2.5, "Gamma Peak (3p)", "ax^b exp(-cx)", "#ffe0e0")
    draw_box(6, 2.5, "Gunther/USL (3p)", "cx/(1+a(x-1)+bx(x-1))", "#ddffdd")
    draw_box(10, 2.5, "Logistic (3p)", "L/(1+e^(-k(x-x0)))", "#ddeeff")

    # Row 3: 2-parameter functions
    draw_box(1, 1, "Peaked Decay (2p)", "ax exp(-bx)", "#ffeeee")
    draw_box(4.5, 1, "Hayes (2p)", "x/(a+bx^2)", "#eeffee")
    draw_box(7, 1, "MM (2p)", "ax/(b+x)", "#eeffee")
    draw_box(9.5, 1, "Amdahl (2p)", "sx/(1+a(x-1))", "#eeffee")

    # Arrows: gen_hamann -> hamann (d=1)
    draw_arrow(2, 4 - 0.35, 1, 2.5 + 0.35, "d=1")
    # gen_hamann -> gamma_peak (c>0)
    draw_arrow(2, 4 - 0.35, 3.5, 2.5 + 0.35, "c>0")
    # hamann -> f (b=1)
    draw_arrow(1, 2.5 - 0.35, 1, 1 + 0.35, "b=1")
    # double_power -> hayes (b=1,c=2)
    draw_arrow(6, 4 - 0.35, 4.5, 1 + 0.35, "b=1,c=2")
    # double_power -> MM (b=1,c=1)
    draw_arrow(6, 4 - 0.35, 7, 1 + 0.35, "b=1,c=1")
    # double_power -> gunther
    draw_arrow(6, 4 - 0.35, 6, 2.5 + 0.35, "")
    # richards -> logistic (v=1)
    draw_arrow(10, 4 - 0.35, 10, 2.5 + 0.35, "v=1")
    # gunther -> amdahl (b=0)
    draw_arrow(6, 2.5 - 0.35, 9.5, 1 + 0.35, "b=0")

    ax.set_title("Function Nesting Hierarchy", fontsize=12, fontweight="bold", y=1.02)
    plt.savefig(os.path.join(FIG_DIR, "fig5_nesting_hierarchy.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig5_nesting_hierarchy.png")


# ---------------------------------------------------------------------------
# Figure 6: Toy datasets — best fits overlaid
# ---------------------------------------------------------------------------
def fig_toy_datasets():
    """Show all 6 toy datasets with their AICc-best fit overlaid.

    Winners and R² are read from results/metrics/toy_metrics.csv (no hard-coding,
    P0.4); the curve is drawn by refitting that winner on the toy data.
    """
    from fit_all import prepare_xy, fit_one
    from fit_toys import TOY_DATASETS, TOY_ID_TO_NAME

    toy_metrics = pd.read_csv(os.path.join(RESULTS_DIR, "metrics", "toy_metrics.csv"))
    conv = toy_metrics[toy_metrics["converged"] == True]

    titles = {
        "toy_sharp_onset": "Mode A: Sharp Onset\n(station bottleneck)",
        "toy_distributed_interference": "Mode B: Distributed\nInterference",
        "toy_nasch_traffic": "NaSch Traffic CA",
        "toy_nasch_vdr": "VDR Slow-to-start CA",
        "toy_nasch_krauss": "Krauss Continuous-v CA",
        "toy_nasch_p001": "NaSch Traffic CA (p=0.01)",
        "toy_stick_pulling_total": "Mode C: Stick Pulling\n(ARGoS, Γ=400s)",
        "toy_stick_pulling_per_robot": "Stick Pulling\n(per robot, Γ=400s)",
        "toy_stick_pulling_envelope": "Stick Pulling\n(Γ-envelope)",
    }
    names = list(TOY_DATASETS.keys())
    ncols = 3
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes = axes.flatten()
    for ax in axes[len(names):]:
        ax.set_visible(False)

    for ax, name in zip(axes, names):
        info = TOY_DATASETS[name]
        toy_id = info["id"]
        path = os.path.join(GENERATED_DIR, info["file"])
        df = pd.read_csv(path); df.columns = df.columns.str.strip()
        x, y = df["x"].values, df["y"].values
        ax.scatter(x, y, s=16, color="#333333", alpha=0.6, zorder=5, label="Data")

        # AICc winner for this toy from the metrics file
        g = conv[(conv["dataset_id"] == toy_id) & conv["aicc"].notna()]
        g = g[np.isfinite(g["aicc"])]
        if not g.empty:
            wname = g.loc[g["aicc"].idxmin(), "func_name"]
            func_obj = FUNCTION_MAP[wname]
            try:
                rng = np.random.default_rng(42)
                x_fit, y_fit = prepare_xy(x, y, func_obj, ds_id=toy_id)
                result = fit_one(toy_id, func_obj, x_fit, y_fit, rng)
                if result.converged and result.params is not None:
                    idx = [f.name for f in FUNCTION_REGISTRY].index(wname)
                    from functions import FUNC_COLORS
                    xs = np.linspace(x_fit.min(), x_fit.max(), 300)
                    ax.plot(xs, func_obj.func(xs, *result.params),
                            color=FUNC_COLORS[idx], linewidth=2, zorder=10,
                            label=f"{func_obj.display_name} (R²={result.r2:.3f})")
            except Exception as e:
                print(f"    Warning: fit {wname} to {name}: {e}")

        ax.set_title(titles.get(name, name), fontsize=10, fontweight="bold")
        ax.set_xlabel("N (agents)", fontsize=8)
        ax.set_ylabel(info["y_label"], fontsize=8)
        ax.legend(fontsize=7, loc="best")
        ax.tick_params(labelsize=7)

    for ax in axes[len(names):]:
        ax.axis("off")

    plt.suptitle("Toy Scalability Datasets with AICc-Best Fits",
                 fontsize=12, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_toy_datasets.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig6_toy_datasets.png")


# ---------------------------------------------------------------------------
# Figure 7: R² heatmap (improved version)
# ---------------------------------------------------------------------------
def fig_r2_heatmap():
    """R² heatmap: datasets x functions."""
    conv = ALL_METRICS[ALL_METRICS["converged"] == True].copy()

    func_names = [f.name for f in FUNCTION_REGISTRY]
    ds_ids = list(range(1, N_DATASETS + 1))

    # Build matrix
    matrix = np.full((len(ds_ids), len(func_names)), np.nan)
    for _, row in conv.iterrows():
        ds = row["dataset_id"]
        fn = row["func_name"]
        if ds in ds_ids and fn in func_names:
            i = ds_ids.index(ds)
            j = func_names.index(fn)
            r2 = row["r2"]
            if r2 is not None and np.isfinite(r2):
                matrix[i, j] = max(r2, 0)  # Clip negative R² to 0 for display

    fig, ax = plt.subplots(figsize=(16, 10))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                   interpolation="nearest")

    ax.set_xticks(np.arange(len(func_names)))
    ax.set_xticklabels(func_names, rotation=90, fontsize=6)
    ax.set_yticks(np.arange(len(ds_ids)))
    ax.set_yticklabels([f"ds{d:02d}" for d in ds_ids], fontsize=7)

    # Add text annotations for R² > 0.9
    for i in range(len(ds_ids)):
        for j in range(len(func_names)):
            val = matrix[i, j]
            if np.isfinite(val) and val > 0.85:
                color = "white" if val > 0.95 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=4, color=color)

    plt.colorbar(im, ax=ax, shrink=0.7, label="R²")
    ax.set_title(f"R² Heatmap: {len(FUNCTION_REGISTRY)} Functions × 33 Datasets",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_r2_heatmap.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig7_r2_heatmap.png")


# ---------------------------------------------------------------------------
# Figure 8: Parameter count vs R² — do more parameters help?
# ---------------------------------------------------------------------------
def fig_params_vs_r2():
    """Scatter: n_params vs best R² per (dataset, function), colored by function."""
    conv = ALL_METRICS[(ALL_METRICS["converged"] == True) & (ALL_METRICS["r2"] > 0)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: boxplot of R² by n_params
    ax = axes[0]
    groups = conv.groupby("n_params")["r2"]
    box_data = [groups.get_group(k).values for k in sorted(conv["n_params"].unique())]
    box_labels = sorted(conv["n_params"].unique())
    bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
    colors_bp = ["#bcbd22", "#1f77b4", "#2ca02c", "#d62728"]
    for patch, color in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_xlabel("Number of parameters k", fontsize=10)
    ax.set_ylabel("R²", fontsize=10)
    ax.set_title("R² Distribution by Parameter Count", fontsize=10, fontweight="bold")

    # Right: for each dataset, show best R² achievable by 2-param vs 4-param functions
    ax = axes[1]
    ds_ids = range(1, N_DATASETS + 1)
    r2_2p = []
    r2_4p = []
    for ds_id in ds_ids:
        subset = conv[conv["dataset_id"] == ds_id]
        best_2 = subset[subset["n_params"] <= 2]["r2"].max() if len(subset[subset["n_params"] <= 2]) > 0 else 0
        best_4 = subset[subset["n_params"] == 4]["r2"].max() if len(subset[subset["n_params"] == 4]) > 0 else 0
        r2_2p.append(best_2)
        r2_4p.append(best_4)

    ax.scatter(r2_2p, r2_4p, s=40, color="#333", alpha=0.7)
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    ax.set_xlabel("Best R² with k ≤ 2", fontsize=10)
    ax.set_ylabel("Best R² with k = 4", fontsize=10)
    ax.set_title("Improvement from 4-Parameter Functions", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    # Label outlier points
    for i, ds_id in enumerate(ds_ids):
        diff = r2_4p[i] - r2_2p[i]
        if diff > 0.15 or r2_2p[i] < 0.5:
            ax.annotate(f"ds{ds_id:02d}", (r2_2p[i], r2_4p[i]),
                        textcoords="offset points", xytext=(5, 5), fontsize=6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_params_vs_r2.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig8_params_vs_r2.png")


# ---------------------------------------------------------------------------
# Figure 9: Selected best fits (showcase)
# ---------------------------------------------------------------------------
def fig_showcase_fits():
    """Show 6 example datasets with their AICc-best fit overlaid."""
    from fit_all import prepare_xy, fit_one

    # (dataset, title) — the fitted function is the dataset's actual AICc winner
    # read from BEST_FITS, so labels never drift from the data.
    showcase_ds = [
        (8,  "Lerman-Galstyan Foraging"),
        (5,  "Task Allocation"),
        (10, "Network Performance"),
        (22, "MySQL Scalability"),
        (30, "Sailfish Group Hunting"),
        (32, "PDE Solver Scaling"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    rng = np.random.default_rng(42)

    for ax, (ds_id, title) in zip(axes, showcase_ds):
        wrow = BEST_FITS[BEST_FITS["dataset_id"] == ds_id]
        func_name = wrow.iloc[0]["best_aicc_func"] if not wrow.empty else "linear"
        # Load data
        path = os.path.join(DATASET_DIR, f"{ds_id}.csv")
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        x, y = df["x"].values, df["y"].values

        ax.scatter(x, y, s=15, color="#333333", alpha=0.6, zorder=5, label="Data")

        # Fit
        func_obj = FUNCTION_MAP[func_name]
        x_fit, y_fit = prepare_xy(x, y, func_obj, ds_id=ds_id)
        result = fit_one(ds_id, func_obj, x_fit, y_fit, rng)

        if result.converged and result.params is not None:
            x_smooth = np.linspace(x_fit.min(), x_fit.max(), 300)
            y_smooth = func_obj.func(x_smooth, *result.params)
            r2_str = f"R²={result.r2:.4f}" if result.r2 is not None else ""
            from functions import FUNC_COLORS
            idx = [f.name for f in FUNCTION_REGISTRY].index(func_name)
            ax.plot(x_smooth, y_smooth, color=FUNC_COLORS[idx], linewidth=2,
                    label=f"{func_obj.display_name} ({r2_str})", zorder=10)

        ax.set_title(f"ds{ds_id:02d}: {title}", fontsize=9, fontweight="bold")
        ax.legend(fontsize=7, loc="best")
        ax.tick_params(labelsize=7)
        y_label = DATASET_Y_LABELS.get(ds_id, "performance")
        ax.set_ylabel(y_label, fontsize=8)
        ax.set_xlabel(x_label_for(ds_id), fontsize=8)

    plt.suptitle("Showcase: AICc-Best Fits on Selected Datasets", fontsize=12, fontweight="bold", y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig9_showcase_fits.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig9_showcase_fits.png")


# ---------------------------------------------------------------------------
# Figure 10: Dataset size vs best R²
# ---------------------------------------------------------------------------
def fig_dataset_size_vs_quality():
    """Scatter plot of dataset size n vs best R², showing how sample size affects fit quality."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for _, row in BEST_FITS.iterrows():
        ds_id = row["dataset_id"]
        r2 = row["best_r2_value"]
        func = row["best_r2_func"]

        # Get n from all_metrics
        n_row = ALL_METRICS[(ALL_METRICS["dataset_id"] == ds_id) & (ALL_METRICS["func_name"] == func)]
        if len(n_row) > 0:
            n = n_row.iloc[0]["n_points"]
        else:
            continue

        ax.scatter(n, r2, s=50, color="#333", alpha=0.7, zorder=5)
        ax.annotate(f"ds{ds_id:02d}", (n, r2), textcoords="offset points",
                    xytext=(4, 4), fontsize=6, alpha=0.7)

    ax.axhline(y=0.9, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
    ax.set_xlabel("Dataset size n", fontsize=10)
    ax.set_ylabel("Best R²", fontsize=10)
    ax.set_title("Dataset Size vs. Best Achievable R²", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig10_size_vs_r2.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("  fig10_size_vs_r2.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Generating report figures...")
    fig_dataset_gallery()
    fig_function_families()
    fig_aicc_wins()
    fig_best_r2_per_dataset()
    fig_nesting_hierarchy()
    fig_toy_datasets()
    fig_r2_heatmap()
    fig_params_vs_r2()
    fig_showcase_fits()
    fig_dataset_size_vs_quality()
    print(f"\nAll figures saved to {FIG_DIR}/")

    # Emit report_numbers.json (single source of truth for every report claim)
    print("\nEmitting report_numbers.json …")
    try:
        import report_numbers
        report_numbers.main()
    except Exception as e:
        print(f"  WARNING: report_numbers failed: {e}")


if __name__ == "__main__":
    main()
