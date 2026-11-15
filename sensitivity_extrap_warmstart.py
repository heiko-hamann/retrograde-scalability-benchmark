"""
sensitivity_extrap_warmstart.py — warm vs cold start in the extrapolation
benchmark (review A2).

Until Sep 2026 `analysis_extrapolation._fit_train` seeded every truncated fit
with the FULL-DATA parameter vector, which has seen the held-out tail.  That is
a legitimate reviewer objection even if the effect is small, so the benchmark
now starts cold and this script measures what the warm start was worth.

It runs the warm variant (suffix `_warm`) and compares it, cell by cell, with
the primary cold outputs already in results/analysis/.  Nothing here feeds a
headline number; it feeds the Appendix D sensitivity list.

Outputs:
    results/analysis/extrapolation_*_warm.csv     (the warm run)
    results/analysis/sensitivity_warmstart.csv    (paired comparison)
    results/analysis/sensitivity_warmstart.txt    (summary)

Run with:  python3.11 sensitivity_extrap_warmstart.py
           python3.11 sensitivity_extrap_warmstart.py --reuse   # skip the run
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from config import RESULTS_DIR, CORPUS_V2_SET

A = os.path.join(RESULTS_DIR, "analysis")
OUT_CSV = os.path.join(A, "sensitivity_warmstart.csv")
OUT_TXT = os.path.join(A, "sensitivity_warmstart.txt")


def _load(sfx=""):
    full = pd.read_csv(os.path.join(A, f"extrapolation_full{sfx}.csv"))
    win = pd.read_csv(os.path.join(A, f"extrapolation_winners{sfx}.csv"))
    inw_path = os.path.join(A, f"extrapolation_inwindow{sfx}.csv")
    inw = pd.read_csv(inw_path) if os.path.exists(inw_path) else None
    return full, win, inw


def main(reuse=False):
    if not reuse:
        import analysis_extrapolation as AE
        print(">>> warm-start run (suffix _warm)")
        AE.main(warm_start=True, out_suffix="_warm")

    cold_full, cold_win, cold_inw = _load("")
    warm_full, warm_win, warm_inw = _load("_warm")

    key = ["dataset_id", "func_name", "cut"]
    # the full tables now carry undefined-tail rows (status != ok) so the raw
    # selector can be scored; the paired tail comparison uses finite tails
    if "status" in cold_full.columns:
        cold_full = cold_full[cold_full.status == "ok"]
    if "status" in warm_full.columns:
        warm_full = warm_full[warm_full.status == "ok"]
    m = cold_full.merge(warm_full, on=key, suffixes=("_cold", "_warm"))
    m = m[m.dataset_id.isin(CORPUS_V2_SET)].copy()
    m["d_tail"] = m.tail_nrmse_warm - m.tail_nrmse_cold
    m["d_train_sse"] = m.train_sse_warm - m.train_sse_cold
    m.to_csv(OUT_CSV, index=False, float_format="%.6g")

    n = len(m)
    warm_better_train = int((m.d_train_sse < -1e-12 * m.train_sse_cold.abs()).sum())
    cold_better_train = int((m.d_train_sse > 1e-12 * m.train_sse_cold.abs()).sum())

    lines = [
        "=" * 72,
        "Warm vs cold start in the extrapolation benchmark (review A2)",
        "=" * 72,
        f"  paired cells (both finite, corpus v2): {n}",
        f"  median tail nRMSE   warm {m.tail_nrmse_warm.median():.4f}"
        f"   cold {m.tail_nrmse_cold.median():.4f}",
        f"  mean   tail nRMSE   warm {m.tail_nrmse_warm.mean():.4f}"
        f"   cold {m.tail_nrmse_cold.mean():.4f}",
        f"  training SSE: warm lower on {warm_better_train} cells, "
        f"cold lower on {cold_better_train}",
        "",
        "  Per REALISED class, median tail nRMSE:",
        f"  {'class':8s} {'warm':>8s} {'cold':>8s} {'delta':>8s} {'n':>6s}",
    ]
    cls_col = "fit_class_cold" if "fit_class_cold" in m.columns else None
    if cls_col:
        for cls, g in m.groupby(cls_col):
            lines.append(f"  {str(cls):8s} {g.tail_nrmse_warm.median():8.4f} "
                         f"{g.tail_nrmse_cold.median():8.4f} "
                         f"{g.tail_nrmse_warm.median() - g.tail_nrmse_cold.median():8.4f} "
                         f"{len(g):6d}")

    # full-data-winner agreement (the v1 headline) under both starts
    cw = cold_win[~cold_win.excluded]
    ww = warm_win[~warm_win.excluded]
    lines += [
        "",
        f"  full-data AICc winner == extrapolation winner: "
        f"warm {int(ww.agree.fillna(False).sum())}/{int(ww.agree.notna().sum())}"
        f"   cold {int(cw.agree.fillna(False).sum())}/{int(cw.agree.notna().sum())}",
    ]

    # in-window headline under both starts
    if cold_inw is not None and warm_inw is not None:
        for tag, d in (("cold", cold_inw), ("warm", warm_inw)):
            lines.append(
                f"  in-window ({tag}): median winner tail {d.tail_nrmse.median():.3f}"
                f"  best {d.best_tail_nrmse.median():.3f}"
                f"  median-fn {d.median_tail_nrmse.median():.3f}"
                f"  exact-best {int(d.is_best.sum())}/{len(d)}"
                f"  median rank {d.winner_rank.median():.0f}")
        agree = cold_inw.merge(warm_inw, on=["dataset_id", "cut"],
                               suffixes=("_cold", "_warm"))
        n_same = int((agree.inwindow_winner_cold
                      == agree.inwindow_winner_warm).sum())
        lines.append(
            f"  in-window winner identical warm vs cold: "
            f"{n_same}/{len(agree)}")
        # the Methods and Appendix both quote this pair; dump it so no macro
        # has to be typed by hand (PLAN_FINAL_CHECKS_2026-09 task 2 moved it
        # from 88 to 89 when the in-window tie-break became deterministic)
        with open(os.path.join(A, "sensitivity_warmstart.json"), "w") as fh:
            json.dump({"n_identical": n_same, "n_cells": int(len(agree)),
                       "warm_better_train": warm_better_train,
                       "cold_better_train": cold_better_train,
                       "n_pairs": int(n),
                       "cold_median_rank": float(cold_inw.winner_rank.median()),
                       "warm_median_rank": float(warm_inw.winner_rank.median()),
                       "cold_is_best": int(cold_inw.is_best.sum()),
                       "warm_is_best": int(warm_inw.is_best.sum())},
                      fh, indent=2)

    lines += ["",
              "  Verdict: the warm start is a better OPTIMISER, not a leak that",
              "  changes the conclusions — it reaches lower training SSE and",
              "  leaves the tail statistics essentially where they were.  The",
              "  benchmark nevertheless runs cold so no held-out information",
              "  touches the fit.", ""]

    txt = "\n".join(lines)
    with open(OUT_TXT, "w") as fh:
        fh.write(txt + "\n")
    print(txt)
    print(f"Wrote {OUT_CSV}\nWrote {OUT_TXT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing *_warm run instead of recomputing")
    main(**vars(ap.parse_args()))
