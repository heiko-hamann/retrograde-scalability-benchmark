"""
analysis_regret_matched.py — window content vs extrapolation distance for the
DECISION: a DESCRIPTIVE stratification (PLAN_FINAL_CHECKS_2026-09 task 1,
re-scoped by review 2026-09-05b item 3).

Background.  The ladder-P H4 table in `regret_report.txt` shows the confound:
f rises, distance falls, regret falls.  This script tabulates winner regret
by distance bin and by peak stratum so the two can be read side by side, and
reports the one contrast in the design where content moves and distance
barely does (the f = 1 window, which ends AT the optimum, against the
f = 1.25 window one step PAST it, on the same curves).

What it does NOT do (review 2026-09-05b item 3).  Until 5 Sep 2026 (evening)
this script ran a within-dataset permutation of the pre/post labels and a
decision rule ("branch A / B") that the paper cited as confirmatory evidence
that window content acts independently of distance.  The labels are
deterministic functions of the cutoff within a curve, a cutoff also fixes
the extrapolation distance, the training size and the dependence between
nested fits, and the factor-of-two bins are too coarse to hold those fixed;
shuffling labels inside a curve therefore does not produce exchangeable
observations, and the permutation p-values are NOT a test of an independent
peak-content effect.  They are still computed and printed, labelled as such,
so the earlier numbers remain traceable; nothing in the paper rests on them.

Design:

  * No refits.  Input is `regret_cells.csv` / `regret_winners.csv`, linear
    interpolation, winner cells only.
  * Distance bins fixed in advance at [1,2), [2,4), [4,8), [8,inf) of
    x_max / x_cut — the same half-open bins `analysis_regret.py` prints
    under H4.
  * Strata: the three declared peak strata from the actual training support
    (`peak_stratum` in regret_winners.csv): before (optimum not observed),
    at (the optimum is the last observed point), past (a point beyond it).
    "pre" in the pooled statistic means `before`, "post" means `past`; the
    `at` windows are tabulated but enter neither side.
  * The f = 1.0 vs f = 1.25 pair is reported on its own with curves as the
    units: sign test and signed-rank both, tie count printed.

Outputs:
  results/analysis/regret_matched.csv    the bins x strata table plus the paired rows
  results/analysis/regret_matched.json   macro feed (report_numbers.py)
  results/analysis/regret_report.txt     a section appended under H4
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from metrics import perm_pvalue

from config import RESULTS_DIR, RANDOM_SEED
from analysis_extrapolation import empirical_optimum

ANALYSIS_DIR = os.path.join(RESULTS_DIR, "analysis")

N_PERM = 1000
SEED = RANDOM_SEED + 5000
BINS = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, np.inf))
RANKABLE = ("ok", "censored_high", "censored_low")


def _bin_label(lo: float, hi: float) -> str:
    return f"{lo:g}-{'inf' if not np.isfinite(hi) else f'{hi:g}'}x"


# ---------------------------------------------------------------------------
# Assembling the winner cells with a distance and a stratum label
# ---------------------------------------------------------------------------

def _ladder_S_geometry() -> pd.DataFrame:
    """(dataset_id, cut) -> x_cut, x_max, x_peak for the standard ladder.

    Ladder S truncates by fraction of the POINTS, so the window's last
    abscissa has to come from the curve itself; `extrapolation_full.csv`
    stores only n_train.  analysis_regret.curve_for gives the same cleaned,
    sorted (x, y) the ladders fitted.
    """
    from analysis_regret import curve_for

    cells = pd.read_csv(os.path.join(ANALYSIS_DIR, "regret_cells.csv"))
    s = cells[(cells.ladder == "S") & (cells.interp == "linear")]
    rows = []
    for (ds, cut), g in s.groupby(["dataset_id", "cut"]):
        n_train = int(g.n_train.iloc[0])
        x, y = curve_for("S", int(ds), g.func_name.iloc[0])
        if n_train < 1 or n_train > len(x):
            continue
        x_cut = float(x[n_train - 1])
        rows.append({"dataset_id": int(ds), "cut": float(cut),
                     "x_cut": x_cut, "x_max": float(np.max(x)),
                     "x_peak": empirical_optimum(x, y)[0]})
    return pd.DataFrame(rows)


def load_winner_cells() -> pd.DataFrame:
    """One row per (ladder, dataset, cut): winner regret, distance, stratum."""
    cells = pd.read_csv(os.path.join(ANALYSIS_DIR, "regret_cells.csv"))
    win = pd.read_csv(os.path.join(ANALYSIS_DIR, "regret_winners.csv"))
    cells = cells[cells.interp == "linear"]
    win = win[win.interp == "linear"].copy()

    dist = (cells.groupby(["ladder", "key", "cut"])[["extrap_ratio", "x_peak"]]
            .first().reset_index())
    w = win.merge(dist, on=["ladder", "key", "cut"], how="left")
    w = w.rename(columns={"extrap_ratio": "dist"})

    # The stratum is the declared three-way label written by
    # analysis_regret.build_winners from the actual training support
    # (review 2026-09-05b item 2): before / at / past.  The pooled
    # statistic contrasts before ("pre") with past ("post"); `at` is shown.
    if "peak_stratum" not in w.columns:
        raise SystemExit("regret_winners.csv has no peak_stratum column — "
                         "re-run analysis_regret.py")
    w["peak_stratum"] = w.peak_stratum.astype(str)
    w["stratum"] = w.peak_stratum.map({"before": "pre", "past": "post",
                                       "at": "at"})

    geo = _ladder_S_geometry()
    if len(geo):
        gmap = {(int(r.dataset_id), round(float(r.cut), 6)): r
                for _, r in geo.iterrows()}
        for i, r in w[w.ladder == "S"].iterrows():
            g = gmap.get((int(r.dataset_id), round(float(r.cut), 6)))
            if g is None:
                continue
            w.at[i, "dist"] = g.x_max / g.x_cut if g.x_cut > 0 else np.nan
            w.at[i, "x_peak"] = g.x_peak

    w["bin"] = pd.NA
    for lo, hi in BINS:
        m = (w.dist >= lo) & (w.dist < hi)
        w.loc[m, "bin"] = _bin_label(lo, hi)
    w["rankable"] = w.winner_status.isin(RANKABLE)
    return w


# ---------------------------------------------------------------------------
# The pooled weighted difference of medians, and its permutation null
# ---------------------------------------------------------------------------

def _pooled_stat(labels, reg, bins, populated) -> float:
    """Weighted mean over bins of median(pre) - median(post).

    `populated` fixes which bins enter (those with both strata in the OBSERVED
    data), so a permutation that empties a stratum contributes nothing rather
    than silently changing the estimand.
    """
    num = den = 0.0
    for b in populated:
        m = bins == b
        pre = reg[m & (labels == "pre")]
        post = reg[m & (labels == "post")]
        if len(pre) == 0 or len(post) == 0:
            continue
        wgt = float(min(len(pre), len(post)))
        num += wgt * (np.median(pre) - np.median(post))
        den += wgt
    return num / den if den > 0 else np.nan


def matched_test(d: pd.DataFrame, rng) -> dict:
    """d: winner cells of one ladder (or pooled), rankable, with bin+stratum."""
    counts = (d.groupby(["bin", "stratum"]).size().unstack(fill_value=0)
              .reindex(columns=["pre", "post"], fill_value=0))
    populated = [b for b in counts.index
                 if counts.loc[b, "pre"] > 0 and counts.loc[b, "post"] > 0]
    res = {"n_cells": int(len(d)), "n_datasets": int(d.dataset_label.nunique()),
           "populated_bins": populated, "stat": np.nan,
           "p_perm": np.nan, "p_block": np.nan,
           "pre_median": np.nan, "post_median": np.nan,
           "n_pre": 0, "n_post": 0, "pre_higher_in_all_bins": None}
    if not populated:
        return res

    use = d[d["bin"].isin(populated)]
    labels = use.stratum.to_numpy()
    reg = use.winner_regret.to_numpy(float)
    bins = use["bin"].to_numpy()
    keys = use.dataset_label.to_numpy()

    res["n_cells"] = int(len(use))
    res["n_datasets"] = int(pd.unique(keys).size)
    res["n_pre"] = int((labels == "pre").sum())
    res["n_post"] = int((labels == "post").sum())
    res["pre_median"] = float(np.median(reg[labels == "pre"]))
    res["post_median"] = float(np.median(reg[labels == "post"]))
    res["stat"] = _pooled_stat(labels, reg, bins, populated)

    diffs = []
    for b in populated:
        m = bins == b
        diffs.append(float(np.median(reg[m & (labels == "pre")])
                           - np.median(reg[m & (labels == "post")])))
    res["bin_diffs"] = dict(zip(populated, diffs))
    res["pre_higher_in_all_bins"] = bool(all(x > 0 for x in diffs))

    if not np.isfinite(res["stat"]):
        return res

    null = np.array([_pooled_stat(rng.permutation(labels), reg, bins, populated)
                     for _ in range(N_PERM)])
    res["p_perm"] = perm_pvalue(null, res["stat"])

    blocks = [np.flatnonzero(keys == k) for k in pd.unique(keys)]
    # A within-dataset permutation can only move the statistic for datasets
    # that carry BOTH strata; when none do, p_block is 1.000 by construction
    # and says only that the design offers no within-curve contrast.
    res["n_datasets_both_strata"] = int(sum(
        1 for idx in blocks if len(set(labels[idx])) > 1))
    nullb = np.empty(N_PERM)
    for i in range(N_PERM):
        perm = labels.copy()
        for idx in blocks:
            perm[idx] = rng.permutation(labels[idx])
        nullb[i] = _pooled_stat(perm, reg, bins, populated)
    res["p_block"] = perm_pvalue(nullb, res["stat"])
    return res


def paired_f_contrast(P: pd.DataFrame) -> dict:
    """f = 1.00 vs f = 1.25 on the datasets that have both.

    Same curves, adjacent median distance, opposite side of the peak: the one
    contrast in the design where window content moves and distance barely
    does.  The paired differences are heavily tied at exactly zero (curves
    whose winner already recommends the right scale from the shorter window),
    so the median difference is uninformative and the signed-rank test on the
    pairs is the statistic to read; the tie count is printed beside it.
    """
    # only pairs whose strata are what the contrast names: f = 1 ends AT the
    # optimum and f = 1.25 is PAST it (a curve with no measured point in
    # (x*, 1.25 x*] has identical windows and is not a contrast)
    a = P[(P.cut == 1.0) & (P.peak_stratum == "at")].set_index("dataset_label").winner_regret
    b = P[(P.cut == 1.25) & (P.peak_stratum == "past")].set_index("dataset_label").winner_regret
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return {"n_pairs": 0}
    da = a.loc[common].to_numpy(float)
    db = b.loc[common].to_numpy(float)
    diff = da - db
    n_pos, n_neg = int((diff > 0).sum()), int((diff < 0).sum())
    n_tie = int((diff == 0).sum())
    try:
        from scipy.stats import wilcoxon
        p_sr = float(wilcoxon(da, db, zero_method="wilcox").pvalue)
    except Exception:
        p_sr = np.nan
    # exact two-sided sign test over the non-tied pairs
    from math import comb
    m = n_pos + n_neg
    if m:
        k = min(n_pos, n_neg)
        p_sign = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)
    else:
        p_sign = np.nan
    dist_a = P[P.cut == 1.0].set_index("dataset_label").dist.loc[common]
    dist_b = P[P.cut == 1.25].set_index("dataset_label").dist.loc[common]
    return {"n_pairs": int(len(common)),
            "median_f100": float(np.median(da)),
            "median_f125": float(np.median(db)),
            "median_paired_diff": float(np.median(diff)),
            "mean_paired_diff": float(np.mean(diff)),
            "n_worse_at_f100": n_pos, "n_better_at_f100": n_neg,
            "n_tied": n_tie,
            "p_signed_rank": p_sr, "p_sign_test": float(p_sign),
            "median_dist_f100": float(np.median(dist_a)),
            "median_dist_f125": float(np.median(dist_b)),
            "datasets": common}


# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(SEED)
    w = load_winner_cells()
    ok = w[w.rankable & w.winner_regret.notna() & w["bin"].notna()].copy()

    L = []
    A = L.append
    A("")
    A("=" * 78)
    A("H4b  window content beside extrapolation distance, for the decision")
    A("     (analysis_regret_matched.py; DESCRIPTIVE — review 2026-09-05b item 3)")
    A("=" * 78)
    A(f"  bins are half-open [lo, hi) on x_max / x_cut, the same bins H4 uses;")
    A(f"  strata from the training support: pre = BEFORE the optimum (not yet")
    A(f"  observed), at = the window ENDS AT the optimum, post = PAST it.")
    A(f"  The permutation p-values below ({N_PERM} draws, seed {SEED}) shuffle")
    A(f"  labels that are deterministic functions of the cutoff within a curve;")
    A(f"  they are printed for traceability and are NOT a test of an")
    A(f"  independent peak-content effect (the cutoff also fixes distance,")
    A(f"  training size and the dependence between nested fits).")
    A("")

    table_rows = []
    results = {}
    for lad in ("P", "S", "LMAPF"):
        d = ok[ok.ladder == lad]
        if not len(d):
            continue
        A(f"  ladder {lad}:")
        A(f"    {'bin':>10s} {'stratum':>8s} {'cells':>6s} {'datasets':>9s} "
          f"{'medReg':>8s}")
        for lo, hi in BINS:
            b = _bin_label(lo, hi)
            for st in ("pre", "at", "post"):
                g = d[(d["bin"] == b) & (d.stratum == st)]
                med = float(g.winner_regret.median()) if len(g) else np.nan
                table_rows.append({
                    "ladder": lad, "bin": b, "stratum": st,
                    "n_cells": int(len(g)),
                    "n_datasets": int(g.dataset_label.nunique()),
                    "median_regret": med,
                    "datasets": ";".join(sorted(g.dataset_label.unique())),
                })
                A(f"    {b:>10s} {st:>8s} {len(g):>6d} "
                  f"{g.dataset_label.nunique():>9d} "
                  + (f"{med:>8.3f}" if np.isfinite(med) else f"{'—':>8s}"))
        r = matched_test(d, rng)
        results[lad] = r
        if r["populated_bins"]:
            A(f"    bins with both strata: {', '.join(r['populated_bins'])}"
              f"   ({r['n_cells']} cells, {r['n_datasets']} datasets)")
            A(f"    pooled weighted median difference (pre - post): "
              f"{r['stat']:+.3f}")
            A(f"    per-bin differences: "
              + "  ".join(f"{k} {v:+.3f}" for k, v in r["bin_diffs"].items()))
            A(f"    permutation p (descriptive only, see header): within-dataset "
              f"{r['p_block']:.3f}   unblocked {r['p_perm']:.3f}")
            nb = r.get("n_datasets_both_strata", 0)
            A(f"    datasets carrying both strata (the only ones the blocked "
              f"null can move): {nb} of {r['n_datasets']}"
              + ("   -> p_block is uninformative here" if nb < 3 else ""))
            A(f"    pre-peak median higher in EVERY populated bin: "
              f"{r['pre_higher_in_all_bins']}")
        else:
            A("    no distance bin contains both strata — window content and "
              "distance are")
            A("    completely confounded on this ladder; no matched contrast "
              "exists.")
        A("")

    P = ok[ok.ladder == "P"]
    pair = paired_f_contrast(P)
    A("  matched pair, ladder P, f = 1.00 (ends AT the optimum) vs f = 1.25 "
      "(one step PAST it):")
    A("  same curves, adjacent distance; this contrasts having observed the")
    A("  descending side with not having observed it — NOT having the optimum")
    A("  inside the window, which both windows do.")
    if pair.get("n_pairs"):
        A(f"    {pair['n_pairs']} datasets with both windows; median "
          f"x_max/x_cut {pair['median_dist_f100']:.2f} vs "
          f"{pair['median_dist_f125']:.2f}")
        A(f"    median winner regret {pair['median_f100']:.3f} (f=1.00) vs "
          f"{pair['median_f125']:.3f} (f=1.25)")
        A(f"    paired differences: worse at f=1.00 on "
          f"{pair['n_worse_at_f100']}, better on {pair['n_better_at_f100']}, "
          f"exactly tied on {pair['n_tied']} of {pair['n_pairs']} datasets "
          f"(mean {pair['mean_paired_diff']:+.3f})")
        A(f"    Wilcoxon signed-rank p = {pair['p_signed_rank']:.4f}; "
          f"exact sign test p = {pair['p_sign_test']:.4f}")
        table_rows.append({
            "ladder": "P", "bin": "paired f1.00-vs-f1.25", "stratum": "pre",
            "n_cells": pair["n_pairs"], "n_datasets": pair["n_pairs"],
            "median_regret": pair["median_f100"],
            "datasets": ";".join(pair["datasets"])})
        table_rows.append({
            "ladder": "P", "bin": "paired f1.00-vs-f1.25", "stratum": "post",
            "n_cells": pair["n_pairs"], "n_datasets": pair["n_pairs"],
            "median_regret": pair["median_f125"],
            "datasets": ";".join(pair["datasets"])})
    else:
        A("    no dataset carries both windows")
    A("")

    # The former "branch A / B" decision rule (PLAN_FINAL_CHECKS_2026-09
    # section 1) is retired: the paper no longer cites this section as a test
    # (review 2026-09-05b item 3).
    A("  READING: descriptive.  Within every populated bin the before-peak")
    A("  median is reported beside the past-peak median; whether the gap is a")
    A("  content effect or a residual distance/training-size effect is not")
    A("  identifiable in this design.")
    A("")

    tab = pd.DataFrame(table_rows)
    tab.to_csv(os.path.join(ANALYSIS_DIR, "regret_matched.csv"),
               index=False, float_format="%.6g")

    payload = {"seed": SEED, "n_perm": N_PERM,
               "bins": [_bin_label(lo, hi) for lo, hi in BINS],
               "interpretation": "descriptive; permutation p-values are not a "
                                 "test of an independent content effect",
               "by_ladder": {k: {kk: vv for kk, vv in v.items()}
                             for k, v in results.items()},
               "paired_f": pair}
    with open(os.path.join(ANALYSIS_DIR, "regret_matched.json"), "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=float)

    text = "\n".join(L) + "\n"
    rp = os.path.join(ANALYSIS_DIR, "regret_report.txt")
    marker = "H4b  matched distance"
    if os.path.exists(rp):
        with open(rp) as fh:
            body = fh.read()
        if marker in body:
            # re-runs replace the section rather than stacking copies: cut at
            # the rule line that opens it
            i = body.index(marker)
            body = body[:body.rfind("=" * 78, 0, i)]
        with open(rp, "w") as fh:
            fh.write(body.rstrip("\n") + "\n" + text)
    print(text)
    print(f"Wrote regret_matched.csv, regret_matched.json and appended the "
          f"H4b section to {rp}")


if __name__ == "__main__":
    main()
