"""
plot_utils.py — Publication-quality plotting utilities.

Produces:
  1. Individual PNGs (one per dataset × function)
  2. Per-dataset 3×3 summary PNGs (all 9 functions)
  3. R² heatmap (15 datasets × 9 functions)
  4. Best-fits horizontal bar chart
"""

from __future__ import annotations
import os
from typing import Callable, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for batch processing
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm

from metrics import FitResult

# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   7,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "lines.linewidth":   1.8,
    "lines.markersize":  4,
    "axes.spines.right": False,
    "axes.spines.top":   False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.5,
})

DATA_COLOR  = "#333333"
DATA_MARKER = "o"
CURVE_ALPHA = 0.9
N_CURVE_PTS = 500   # points for the smooth fitted curve


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_makedirs(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _param_str(param_names: list, params: np.ndarray,
               stderr: Optional[np.ndarray]) -> str:
    """
    Format parameters for legend annotation.
    Example: "a1 = −0.038 ± 0.003\nb1 = 0.00039 ± 2.8e−05\nc1 = 20.0 ± 0.19"
    3 significant figures for values, 1 for stderr; one param per line.
    """
    lines = []
    for i, name in enumerate(param_names):
        val = params[i]
        val_str = f"{val:.3g}"
        if stderr is not None and np.isfinite(stderr[i]):
            se_str = f"{stderr[i]:.1g}"
            lines.append(f"{name} = {val_str} ± {se_str}")
        else:
            lines.append(f"{name} = {val_str}")
    return "\n".join(lines)


def _metrics_str(result: FitResult) -> str:
    parts = []
    if result.r2 is not None and np.isfinite(result.r2):
        parts.append(f"R² = {result.r2:.4f}")
    if result.rmse is not None and np.isfinite(result.rmse):
        parts.append(f"RMSE = {result.rmse:.4g}")
    # AICc preferred; fall back to AIC if AICc is not available (e.g. n ≤ k+1)
    aicc = getattr(result, "aicc", None)
    if aicc is not None and np.isfinite(aicc):
        parts.append(f"AICc = {aicc:.2f}")
    elif result.aic is not None and np.isfinite(result.aic):
        parts.append(f"AIC = {result.aic:.2f}")
    return "   ".join(parts)


def _eval_smooth_curve(func: Callable, params: np.ndarray,
                       x_min: float, x_max: float,
                       x_positive_only: bool = False) -> tuple:
    """Evaluate function on a fine grid; suppress any runtime warnings."""
    if x_positive_only:
        x_min = max(x_min, 1e-9)
    x_c = np.linspace(x_min, x_max, N_CURVE_PTS)
    with np.errstate(all="ignore"):
        y_c = func(x_c, *params)
    # Replace inf with nan so matplotlib clips gracefully
    y_c = np.where(np.isfinite(y_c), y_c, np.nan)
    return x_c, y_c


# ---------------------------------------------------------------------------
# 1. Individual plot
# ---------------------------------------------------------------------------

def plot_individual(
    result: FitResult,
    func: FitFunction_like,
    color: str,
    output_path: str,
    y_label: str = "y",
    dataset_description: str = "",
):
    """
    Single PNG for one (dataset, function) pair.

    Layout
    ------
    - Scatter: black dots (data)
    - Line:    colored smooth fitted curve (if converged)
    - Title:   "ds{N} — {Function Name}"
    - Top-left annotation box: R², RMSE, AIC
    - Legend (bottom-right or best): parameter values ± stderr
    - If failed: "FIT FAILED" watermark in red
    """
    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    x = result.x_data
    y = result.y_data

    ax.scatter(x, y, color=DATA_COLOR, marker=DATA_MARKER,
               s=20, alpha=0.75, zorder=5, label="data")

    if result.converged and result.params is not None:
        x_positive_only = func.name in ("hamann", "hamel")
        x_c, y_c = _eval_smooth_curve(
            func.func, result.params,
            x_min=np.min(x), x_max=np.max(x),
            x_positive_only=x_positive_only,
        )
        param_label = _param_str(func.param_names, result.params, result.stderr)
        ax.plot(x_c, y_c, color=color, lw=1.8, alpha=CURVE_ALPHA,
                zorder=4, label=f"fit\n{param_label}")

        # Metrics annotation box
        mstr = _metrics_str(result)
        ax.annotate(
            mstr,
            xy=(0.03, 0.97), xycoords="axes fraction",
            ha="left", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray",
                      alpha=0.85, lw=0.6),
        )
    else:
        ax.text(0.5, 0.5, "FIT FAILED",
                transform=ax.transAxes,
                ha="center", va="center",
                fontsize=16, color="red", alpha=0.35,
                fontweight="bold", rotation=15)
        reason = result.error_msg or "unknown"
        ax.annotate(f"reason: {reason}",
                    xy=(0.5, 0.42), xycoords="axes fraction",
                    ha="center", va="top", fontsize=7, color="red", alpha=0.5)

    ds_label = f"ds{result.dataset_id:02d}"
    title = f"{ds_label} — {func.display_name}"
    if dataset_description:
        title += f"\n({dataset_description})"
    ax.set_title(title, pad=6)
    ax.set_xlabel("x")
    ax.set_ylabel(y_label)
    ax.legend(loc="best", framealpha=0.75, handlelength=1.5,
              borderpad=0.5, labelspacing=0.3)

    fig.tight_layout()
    _safe_makedirs(output_path)
    fig.savefig(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Per-dataset summary (3×3 grid)
# ---------------------------------------------------------------------------

def plot_summary_dataset(
    results: list[FitResult],
    funcs: list,                # list of FitFunction objects, same order
    colors: list[str],
    dataset_label: str,
    dataset_description: str,
    output_path: str,
    y_label: str = "y",
):
    """
    3×3 subplot figure showing all 9 function fits for one dataset.

    Row-major layout matching FUNCTION_REGISTRY order:
      [gunther]     [hamann]    [hamel]
      [electrolyte] [electr2]   [hayes]
      [f]           [g]         [gumbel]
    """
    import math
    n_funcs = len(funcs)
    n_cols  = math.ceil(math.sqrt(n_funcs))
    n_rows  = math.ceil(n_funcs / n_cols)
    fig = plt.figure(figsize=(n_cols * 3.5, n_rows * 3.2))
    gs  = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.60, wspace=0.40)

    for i, (result, func, color) in enumerate(zip(results, funcs, colors)):
        row, col = divmod(i, n_cols)
        ax = fig.add_subplot(gs[row, col])

        x, y = result.x_data, result.y_data
        ax.scatter(x, y, color=DATA_COLOR, s=10, alpha=0.65, zorder=5)

        if result.converged and result.params is not None:
            x_positive_only = func.name in ("hamann", "hamel")
            x_c, y_c = _eval_smooth_curve(
                func.func, result.params,
                x_min=np.min(x), x_max=np.max(x),
                x_positive_only=x_positive_only,
            )
            ax.plot(x_c, y_c, color=color, lw=1.5, alpha=CURVE_ALPHA, zorder=4)
            if result.r2 is not None and np.isfinite(result.r2):
                r2_str = f"R²={result.r2:.3f}"
            else:
                r2_str = "R²=N/A"
        else:
            r2_str = "FAILED"
            ax.text(0.5, 0.5, "✗",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    fontsize=20, color="red", alpha=0.3)

        ax.set_title(f"{func.display_name}\n{r2_str}", fontsize=8.5, pad=3)
        ax.tick_params(labelsize=7)

        # Only label outer axes to reduce clutter
        if col == 0:
            ax.set_ylabel(y_label, fontsize=8)
        if row == 2:
            ax.set_xlabel("x", fontsize=8)

    fig.suptitle(
        f"Dataset {dataset_label}  —  All Function Fits\n{dataset_description}",
        fontsize=12, y=1.01
    )
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()
    _safe_makedirs(output_path)
    fig.savefig(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. R² heatmap (15 datasets × 9 functions)
# ---------------------------------------------------------------------------

def plot_r2_heatmap(
    r2_matrix: np.ndarray,
    dataset_labels: list[str],
    func_labels: list[str],
    output_path: str,
):
    """
    Color-coded R² heatmap.

    Colormap: RdYlGn, centered at 0 (TwoSlopeNorm).
    Gray cells: failed fits (NaN).
    Each cell annotated with numeric R² (2 decimal places).
    """
    n_ds, n_fn = r2_matrix.shape
    fig_w = n_fn * 1.5 + 2.0
    fig_h = n_ds * 0.65 + 2.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    masked = np.ma.masked_invalid(r2_matrix)
    # Clamp to [-1, 1] for display
    display = np.clip(r2_matrix, -1.0, 1.0)
    display_masked = np.ma.masked_invalid(display)

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#d0d0d0")

    im = ax.imshow(display_masked, cmap=cmap, norm=norm, aspect="auto")
    cbar = plt.colorbar(im, ax=ax, label="R²", shrink=0.75, pad=0.02)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xticks(range(n_fn))
    ax.set_xticklabels(func_labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(n_ds))
    ax.set_yticklabels(dataset_labels, fontsize=9)

    for i in range(n_ds):
        for j in range(n_fn):
            val = r2_matrix[i, j]
            if np.isnan(val):
                text, tc = "—", "#888888"
            else:
                text = f"{val:.2f}"
                # White text on dark cells, black on light
                tc = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=7.5, color=tc, fontweight="bold")

    ax.set_title("R² Heatmap: All Datasets × All Functions",
                 fontsize=12, pad=10)
    ax.set_xlabel("Function", fontsize=10)
    ax.set_ylabel("Dataset", fontsize=10)
    fig.tight_layout()
    _safe_makedirs(output_path)
    fig.savefig(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Best-fits summary bar chart
# ---------------------------------------------------------------------------

def plot_best_fits_summary(
    dataset_ids: list[int],
    best_r2_funcs: list[Optional[str]],
    best_r2_values: list[Optional[float]],
    func_color_map: dict[str, str],
    output_path: str,
):
    """
    Horizontal bar chart: one bar per dataset.
    Bar length = best R² value.
    Bar color  = winning function (from FUNC_COLORS palette).
    Each bar labelled with function name + R² value.
    """
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(dataset_ids) + 2))

    y_pos = np.arange(len(dataset_ids))
    for idx, (ds_id, func_name, r2_val) in enumerate(
            zip(dataset_ids, best_r2_funcs, best_r2_values)):
        if func_name is None or r2_val is None or not np.isfinite(r2_val):
            color = "#cccccc"
            bar_len = 0.0
            label = "no valid fit"
        else:
            color = func_color_map.get(func_name, "#888888")
            bar_len = max(r2_val, 0.0)   # clip negative R² to 0 for display
            label = f"{func_name}  (R²={r2_val:.3f})"

        ax.barh(idx, bar_len, color=color, alpha=0.85, height=0.65)
        ax.text(bar_len + 0.005, idx, label,
                va="center", fontsize=8, color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"ds{i:02d}" for i in dataset_ids], fontsize=9)
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Best R²", fontsize=10)
    ax.set_title("Best-Fitting Function per Dataset (by R²)", fontsize=11, pad=8)
    ax.axvline(x=1.0, color="gray", lw=0.8, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _safe_makedirs(output_path)
    fig.savefig(output_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Type alias (just for annotation clarity — not runtime enforced)
# ---------------------------------------------------------------------------

FitFunction_like = object   # avoids circular import with functions.py
