#!/usr/bin/env python3
"""
c5_full_density.py — Study C5: sweep the full density range to N = L (flow → 0)
instead of stopping at N = L/2 (docs/PLAN_NASCH_REVISIT.md).

Two questions:
  1. Does the half-range winner survive when the congested tail all the way to
     jam density is included?  (full-range library fit)
  2. Extrapolation: fit on N ≤ 500 only, predict the unseen 500 < N ≤ 1000
     tail — which function extrapolates the congested branch best?  (This is
     the toy analogue of the report's extrapolation benchmark.)

Models: NaSch p=0.3 and corrected VDR (Krauss excluded: its de-overlap init is
not valid for N ≳ 0.9·L — revisit finding F7).

Usage:
    python3.11 sims/studies/c5_full_density.py [--replicates 30] [--jobs 12]
Outputs (this folder):
    c5_curves.csv          per-(model, N): mean, std, sem  (N = 5..1000)
    c5_fits.csv            full-range library ranking per model
    c5_extrapolation.csv   tail RMSE (fit N<=500, predict N>500), top-8 funcs
    c5_report.txt          summary
    c5_full_density.png    full curves + winner + extrapolations
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from study_common import load_sim, summary_stats, fit_library, format_ranking  # noqa: E402

MODELS = {
    "nasch": dict(warmup=2000, measure=2000),
    "vdr":   dict(warmup=5000, measure=3000),
}
HALF = 500


def _worker(model, n, rep):
    m = load_sim(model)
    if model == "nasch":
        return m.run_one(n, 1000, 5, 0.3, 2000, 2000, rep)
    return m.run_one(n, 1000, 5, 0.5, 0.01, 5000, 3000, rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", "-r", type=int, default=30)
    ap.add_argument("--jobs", "-j", type=int, default=1)
    ap.add_argument("--from-curves", action="store_true",
                    help="skip the simulation and refit the library on the "
                         "stored c5_curves.csv (the fits, not the data, are "
                         "what a change of selection convention regenerates)")
    args = ap.parse_args()

    n_values = list(range(5, 1001, 5))
    curves = {}
    if args.from_curves:
        import pandas as pd
        cv = pd.read_csv(os.path.join(HERE, "c5_curves.csv"))
        for model in MODELS:
            g = cv[cv.model == model].sort_values("N")
            curves[model] = (g.N.to_numpy(float), g["mean"].to_numpy(float),
                             g["std"].to_numpy(float))
        n_values = sorted(cv.N.unique())
        print("C5 full density: refitting from stored c5_curves.csv (no simulation)")
    else:
        tasks = [(model, n, rep) for model in MODELS for n in n_values
                 for rep in range(args.replicates)]
        print(f"C5 full density: {len(tasks)} runs (2 models x {len(n_values)} N)")

        if args.jobs > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(args.jobs) as pool:
                flows = pool.starmap(_worker, tasks)
        else:
            flows = [_worker(*t) for t in tasks]

        acc = {}
        for (model, n, _rep), flow in zip(tasks, flows):
            acc.setdefault((model, n), []).append(flow)

        with open(os.path.join(HERE, "c5_curves.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "N", "mean", "std", "sem"])
            for model in MODELS:
                ms, ss, es = [], [], []
                for n in n_values:
                    m, s, e = summary_stats(acc[(model, n)])
                    ms.append(m); ss.append(s); es.append(e)
                    w.writerow([model, n, f"{m:.6f}", f"{s:.6f}", f"{e:.6f}"])
                curves[model] = (np.array(n_values, float), np.array(ms), np.array(ss))

    rng = np.random.default_rng(42)
    x_all = np.array(n_values, float)
    half_mask = x_all <= HALF
    tail_mask = ~half_mask

    rankings, extrap = {}, {}
    for model in MODELS:
        x, y, _ = curves[model]
        rankings[model] = fit_library(x, y, ds_id=206, rng=rng)

        # extrapolation: refit top-8 full-range functions on the half range,
        # score RMSE on the unseen tail
        from functions import FUNCTION_MAP
        from fit_all import prepare_xy, fit_one
        rows = []
        top8 = [d["func"] for d in rankings[model][:8]]
        for fname in top8:
            func = FUNCTION_MAP[fname]
            xh, yh = prepare_xy(x[half_mask], y[half_mask], func, ds_id=206)
            if len(xh) <= func.n_params:
                continue
            r = fit_one(206, func, xh, yh, rng)
            if not r.converged or r.params is None:
                continue
            with np.errstate(all="ignore"):
                yp = func.func(x[tail_mask], *r.params)
            ok = np.isfinite(yp)
            rmse = (float(np.sqrt(np.mean((y[tail_mask][ok] - yp[ok]) ** 2)))
                    if ok.sum() else np.inf)
            rows.append(dict(func=fname, half_r2=r.r2, tail_rmse=rmse,
                             params=list(r.params)))
        rows.sort(key=lambda d: d["tail_rmse"])
        extrap[model] = rows

    with open(os.path.join(HERE, "c5_fits.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "func", "aicc", "r2"])
        for model in MODELS:
            for d in rankings[model]:
                if d["aicc"] is not None and np.isfinite(d["aicc"]):
                    w.writerow([model, d["func"], f"{d['aicc']:.2f}", f"{d['r2']:.5f}"])
    with open(os.path.join(HERE, "c5_extrapolation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "func", "half_r2", "tail_rmse"])
        for model in MODELS:
            for d in extrap[model]:
                w.writerow([model, d["func"], f"{d['half_r2']:.5f}",
                            f"{d['tail_rmse']:.3f}"])

    lines = ["C5 — full density range (N = 5..1000, flow -> 0 at jam density)", ""]
    for model in MODELS:
        w0 = rankings[model][0]
        lines.append(f"{model}: full-range winner {w0['func']} "
                     f"(R2={w0['r2']:.4f}); top:")
        lines.append(format_ranking(rankings[model]))
        e0 = extrap[model][0]
        lines.append(f"  extrapolation (fit N<=500, RMSE on tail): "
                     f"best {e0['func']} (tail RMSE {e0['tail_rmse']:.1f})")
        for d in extrap[model][:5]:
            lines.append(f"    {d['func']:<16} half-R2={d['half_r2']:.4f}  "
                         f"tail RMSE={d['tail_rmse']:8.1f}")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(HERE, "c5_report.txt"), "w") as f:
        f.write(report + "\n")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from functions import FUNCTION_MAP
    from fit_all import prepare_xy, fit_one
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, model, color in zip(axes, MODELS, ("#1f77b4", "#d62728")):
        x, y, s = curves[model]
        ax.plot(x, y, color=color, lw=1.5, label="data (mean)")
        ax.fill_between(x, y - s, y + s, color=color, alpha=0.15, lw=0)
        w0 = rankings[model][0]
        func = FUNCTION_MAP[w0["func"]]
        if w0["params"]:
            xs = np.linspace(x.min(), x.max(), 400)
            with np.errstate(all="ignore"):
                ax.plot(xs, func.func(xs, *w0["params"]), "k-", lw=1.2,
                        label=f"full-range winner: {w0['func']}")
        e0 = extrap[model][0]
        efunc = FUNCTION_MAP[e0["func"]]
        xs = np.linspace(HALF, x.max(), 200)
        with np.errstate(all="ignore"):
            ax.plot(xs, efunc.func(xs, *e0["params"]), "--", color="#2ca02c",
                    lw=1.4, label=f"best extrapolator: {e0['func']}")
        ax.axvline(HALF, color="gray", lw=0.8, ls=":")
        ax.set_title(f"{model}: full density range")
        ax.set_xlabel("N (L = 1000)")
        ax.set_ylabel("total flow")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(HERE, "c5_full_density.png")
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
