#!/usr/bin/env python3
"""
c6_weighted_fits.py — Study C6: weighted (χ²-form) vs unweighted (SSE-form)
model selection on the traffic toys with real replicate scatter
(docs/PLAN_NASCH_REVISIT.md).

The toy curves are means over 30 replicates, so the per-point uncertainty of
the FITTED quantity is the standard error sem = y_sd/√30; that is the sigma
used for weighting (χ² of a correct model ≈ n). The VDR toy is the stress
case: sem spans ~3 orders of magnitude between the free-flow branch and the
metastable window, so weighting effectively demands an exact fit of the
ruler-straight free-flow line.

Datasets: toy 103 (NaSch p=0.3), 104 (VDR), 105 (Krauss) with fresh y_sd;
toy 106 (NaSch p=0.01, pre-fix archive) with y_sd reconstructed from
sims/nasch_vdr/archive_nasch_p001/nasch_vdr_summary.csv (population std, n=30).

Usage:
    python3.11 sims/studies/c6_weighted_fits.py
Outputs (this folder):
    c6_fits.csv           weighted + unweighted rankings per dataset
    c6_report.txt         winner comparison
    c6_weighted_fits.png  data ± sem with both winners overlaid
"""
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from study_common import ROOT, fit_library, fit_library_weighted, format_ranking  # noqa: E402

N_REPS = 30

def load_datasets():
    ds = {}
    for name, ds_id in (("toy_nasch_traffic", 103), ("toy_nasch_vdr", 104),
                        ("toy_nasch_krauss", 105)):
        d = pd.read_csv(os.path.join(ROOT, "datasets", "generated", f"{name}.csv"))
        ds[name] = (ds_id, d["x"].to_numpy(float), d["y"].to_numpy(float),
                    d["y_sd"].to_numpy(float))
    # p001: x,y from datasets/generated/, the sample std (ddof = 1) from the
    # archived per-seed flows.  The archived summary's "std" predates the
    # ddof fix in nasch_vdr.py and is the population std, sqrt(29/30) of the
    # sample std (audit 2026-09-22 A6).
    d = pd.read_csv(os.path.join(ROOT, "datasets", "generated", "toy_nasch_p001.csv"))
    raw = pd.read_csv(os.path.join(
        ROOT, "sims", "nasch_vdr", "archive_nasch_p001", "nasch_vdr_raw.csv"))
    sd = raw.groupby("N")["flow"].std(ddof=1).reindex(d["x"]).to_numpy(float)
    ds["toy_nasch_p001"] = (106, d["x"].to_numpy(float), d["y"].to_numpy(float), sd)
    return ds


def main():
    datasets = load_datasets()
    rng = np.random.default_rng(42)

    rows, report = [], []
    report.append("C6 — weighted (chi2-form, sigma = sem = y_sd/sqrt(30)) vs "
                  "unweighted (SSE-form) model selection")
    report.append("")
    results = {}
    for name, (ds_id, x, y, y_sd) in datasets.items():
        sem = y_sd / np.sqrt(N_REPS)
        un = fit_library(x, y, ds_id=ds_id, rng=rng)
        wt = fit_library_weighted(x, y, sem, ds_id=ds_id, rng=rng)
        results[name] = (x, y, sem, un, wt)
        for kind, ranked in (("unweighted", un), ("weighted", wt)):
            for d in ranked:
                if d.get("aicc") is None or not np.isfinite(d["aicc"]):
                    continue
                rows.append([name, kind, d["func"], f"{d['aicc']:.2f}",
                             f"{d.get('r2', float('nan')):.5f}",
                             f"{d.get('red_chi2', float('nan')):.4g}"])
        w_u, w_w = un[0], wt[0]
        du = (un[1]["aicc"] - w_u["aicc"]) if len(un) > 1 else np.nan
        dw = (wt[1]["aicc"] - w_w["aicc"]) if len(wt) > 1 else np.nan
        report.append(f"{name} (id {ds_id}):")
        report.append(f"  unweighted winner: {w_u['func']:<16} "
                      f"(dAICc to 2nd {du:8.1f}, R2={w_u['r2']:.4f})")
        report.append(f"  weighted   winner: {w_w['func']:<16} "
                      f"(dAICc to 2nd {dw:8.1f}, red_chi2={w_w['red_chi2']:.3g})")
        report.append(f"  weighted top 5:")
        report.append(format_ranking(wt, weighted=True))
        agree = "AGREE" if w_u["func"] == w_w["func"] else "*** FLIP ***"
        report.append(f"  -> {agree}")
        report.append("")

    report.append("")
    report.append("NOTE on the magnitude of reduced chi2 (review D3).  sigma is the")
    report.append("standard error of the mean, sigma = std / sqrt(n_rep), so reduced")
    report.append("chi2 scales roughly LINEARLY with n_rep: the same systematic")
    report.append("mis-fit is 'rejected' ten times as hard with ten times the")
    report.append("replicates.  Rejecting a 3-4 parameter closed form as the EXACT")
    report.append("expectation of a stochastic simulator at this replicate count is")
    report.append("therefore expected, and is not evidence that the form is useless.")
    report.append("The reading these numbers support is 'shape summary, not")
    report.append("mechanism' — the same conclusion, stated at the right strength.")
    report.append("")
    with open(os.path.join(HERE, "c6_fits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "kind", "func", "aicc", "r2", "red_chi2"])
        w.writerows(rows)
    text = "\n".join(report)
    print(text)
    with open(os.path.join(HERE, "c6_report.txt"), "w") as f:
        f.write(text + "\n")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from functions import FUNCTION_MAP
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, (x, y, sem, un, wt)) in zip(axes.flat, results.items()):
        ax.errorbar(x, y, yerr=sem, fmt=".", ms=3, color="#444444",
                    ecolor="#bbbbbb", elinewidth=0.7, label="data ± sem")
        xs = np.linspace(x.min(), x.max(), 400)
        for d, color, tag in ((un[0], "#1f77b4", "unweighted"),
                              (wt[0], "#d62728", "weighted")):
            if not d.get("params"):
                continue
            func = FUNCTION_MAP[d["func"]]
            with np.errstate(all="ignore"):
                ax.plot(xs, func.func(xs, *d["params"]), color=color, lw=1.4,
                        label=f"{tag}: {d['func']}")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("N"); ax.set_ylabel("flow")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle("Weighted vs unweighted winners on the traffic toys", y=1.0)
    fig.tight_layout()
    out = os.path.join(HERE, "c6_weighted_fits.png")
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
