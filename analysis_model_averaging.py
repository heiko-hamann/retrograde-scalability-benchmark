"""
analysis_model_averaging.py — Does Akaike-weighted model averaging extrapolate
better than the single AICc winner?  (PLAN_PAPER_DRAFT.md §5, the gating
experiment; PLAN_FOR_OPUS.md §4.5.)

The project's sharpest negative result is that the in-sample AICc winner is
often a poor extrapolator, and on a literature-chosen window it can be
*anti-correlated* with tail accuracy (docs/RESULTS_STICK_PULLING.md §5.1).
That is a warning.  This script asks whether there is a recommendation to put
next to it: keep the whole competitive set and average its predictions,
weighted by Akaike weights.

PROTOCOL (the honest version — everything is decided inside the window)

  For each dataset and each cut c in {0.6, 0.7, 0.8} of the x-range:
    1. split into train (x <= cut) and test (the held-out tail);
    2. fit EVERY library function on the training points only;
    3. compute each function's AICc **on the training points** and turn the
       ΔAICc into Akaike weights w_i = exp(-Δ_i/2) / Σ exp(-Δ_j/2);
    4. predict the tail with each function and combine:
         single   — the prediction of the lowest-training-AICc function
                    (what a practitioner does today),
         avg_all  — Σ w_i ŷ_i over every converged function,
         avg_cs2  — the same, restricted to the competitive set ΔAICc < 2,
         avg_cs10 — the same, restricted to ΔAICc < 10;
    5. score every variant by tail nRMSE = RMSE / (full-curve y-range), the
       convention of analysis_extrapolation.py.

  No tail information enters steps 1-4.  A member whose tail prediction is
  non-finite is dropped and the weights renormalised — that is truth-free (a
  practitioner sees inf/nan without knowing the answer).  Predictions that are
  finite but absurd are NOT dropped in the primary analysis; a secondary
  "guarded" variant additionally discards members predicting outside
  [y_min - G*range, y_max + G*range] as judged from the TRAINING data only,
  which is also truth-free and is reported separately.

Ground truth: the same protocol is run on the 9 toys (mechanism known by
construction), and the stick-pulling envelope is additionally cut at the two
windows the literature actually offers (N<=6 and N<=13).

Outputs (results/analysis/):
    model_averaging.csv         — one row per (dataset, cut, variant)
    model_averaging_report.txt  — paired comparison + verdict
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, N_DATASETS, DATASET_LABELS, RANDOM_SEED,
                    CORPUS_V2_SET)
from functions import FUNCTION_REGISTRY
from fit_all import load_dataset, prepare_xy
from metrics import compute_metrics
from analysis_extrapolation import _fit_train, nested_reseed_window, scored_windows

ANALYSIS_DIR = os.path.join(RESULTS_DIR, "analysis")
METRICS_CSV  = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
OUT_CSV      = os.path.join(ANALYSIS_DIR, "model_averaging.csv")
OUT_TXT      = os.path.join(ANALYSIS_DIR, "model_averaging_report.txt")

CUTS      = (0.6, 0.7, 0.8)
MIN_TEST  = 2
MIN_TRAIN_MARGIN = 1
GUARD     = 10.0          # for the "guarded" variant: allowed range multiples

VARIANTS = ("single", "avg_all", "avg_cs2", "avg_cs10", "avg_all_guarded")


def akaike_weights(aiccs: np.ndarray) -> np.ndarray:
    d = aiccs - np.min(aiccs)
    w = np.exp(-0.5 * d)
    s = w.sum()
    return w / s if s > 0 and np.isfinite(s) else np.full_like(w, 1.0 / len(w))


def evaluate_split(x_all, y_all, train_mask, ds_id, rng):
    """Fit every function on the training half; return per-variant tail nRMSE.

    Cold start (review A2): nothing that has seen the held-out tail — not even
    an optimiser seed — enters this function.

    Returns (scores, detail) where scores maps variant -> nRMSE (or None) and
    detail carries the ensemble size and the single-winner name.
    """
    x_tr_c, y_tr_c = x_all[train_mask], y_all[train_mask]
    x_te, y_te = x_all[~train_mask], y_all[~train_mask]
    if len(x_te) < MIN_TEST:
        return None, None
    y_range = float(np.max(y_all) - np.min(y_all)) or 1.0

    # window-major: fit every form, then the nested-model reseeding pass
    # (review 2026-09-05b item 1), then score the members
    fits, xy, keep = {}, {}, {}
    for func in FUNCTION_REGISTRY:
        # domain filtering is per function, but the TEST points stay common
        xf, yf = prepare_xy(x_tr_c, y_tr_c, func, ds_id)
        if len(xf) <= func.n_params + MIN_TRAIN_MARGIN:
            continue
        params, train_sse = _fit_train(func, xf, yf, ds_id, rng)
        if params is None:
            continue
        fits[func.name] = (np.asarray(params, float), float(train_sse))
        xy[func.name] = (xf, yf)
        keep[func.name] = func
    fits, _sources, _viol = nested_reseed_window(fits, xy)
    members = []          # (name, train_aicc, y_hat_tail)
    for name, func in keep.items():
        params = fits[name][0]
        xf, yf = xy[name]
        with np.errstate(all="ignore"):
            y_hat_tr = func.func(xf, *params)
            y_hat_te = func.func(x_te, *params)
        m = compute_metrics(yf, y_hat_tr, func.n_params)
        aicc = m.get("aicc")
        if aicc is None or not np.isfinite(aicc):
            continue
        if not np.all(np.isfinite(y_hat_te)):
            continue                      # truth-free: the prediction is broken
        members.append((func.name, float(aicc), np.asarray(y_hat_te, float)))

    if not members:
        return None, None

    # One entry per FAMILY: hamann/gamma_peak and amdahl/mm are one formula
    # each, and summing over both registrations gave the shared shape double
    # weight (review 2026-09-05 item 5).  Keep the member with the lower
    # training AICc.
    from functions import canonical_func_name
    best_of = {}
    for m in members:
        fam = canonical_func_name(m[0])
        if fam not in best_of or m[1] < best_of[fam][1]:
            best_of[fam] = m
    members = list(best_of.values())

    names = [m[0] for m in members]
    aiccs = np.array([m[1] for m in members])
    preds = np.vstack([m[2] for m in members])
    w = akaike_weights(aiccs)
    d = aiccs - aiccs.min()

    def nrmse(pred):
        return float(np.sqrt(np.mean((y_te - pred) ** 2)) / y_range)

    scores = {}
    best = int(np.argmin(aiccs))
    scores["single"] = nrmse(preds[best])
    scores["avg_all"] = nrmse(w @ preds)
    for tag, thr in (("avg_cs2", 2.0), ("avg_cs10", 10.0)):
        sel = d < thr
        ws = w[sel] / w[sel].sum()
        scores[tag] = nrmse(ws @ preds[sel])

    # guarded: drop members predicting far outside the observed training range
    lo = float(np.min(y_tr_c)) - GUARD * y_range
    hi = float(np.max(y_tr_c)) + GUARD * y_range
    ok = np.all((preds >= lo) & (preds <= hi), axis=1)
    if ok.any():
        wg = w[ok] / w[ok].sum()
        scores["avg_all_guarded"] = nrmse(wg @ preds[ok])
    else:
        scores["avg_all_guarded"] = None

    detail = {"n_members": len(members), "n_cs2": int((d < 2).sum()),
              "single_func": names[best],
              "n_guard_dropped": int((~ok).sum())}
    return scores, detail


def run_series(label, ds_id, x, y, rng, rows, cuts=CUTS,
               abs_cuts=None, kind="corpus"):
    """Score one curve at every cut (fractional, or absolute x if abs_cuts)."""
    order = np.argsort(x)
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
    xmin, xmax = x.min(), x.max()
    plan = ([(f"{c:g}", xmin + c * (xmax - xmin)) for c in cuts] if abs_cuts is None
            else [(f"N<={c:g}", float(c)) for c in abs_cuts])

    # the ladders' window gate: MIN_WINDOW_TRAIN points, no duplicate windows
    # (audit 2026-09-22), so these cells are the benchmark's cells
    for cut_label, thr, _n in scored_windows(x, plan):
        tr = x <= thr
        if (~tr).sum() < MIN_TEST:
            continue
        scores, detail = evaluate_split(x, y, tr, ds_id, rng)
        if scores is None:
            continue
        for variant in VARIANTS:
            rows.append({
                "kind": kind, "dataset": label, "dataset_id": ds_id,
                "cut": cut_label, "n_train": int(tr.sum()), "n_test": int((~tr).sum()),
                "variant": variant, "tail_nrmse": scores.get(variant),
                "n_members": detail["n_members"], "n_cs2": detail["n_cs2"],
                "single_func": detail["single_func"],
                "n_guard_dropped": detail["n_guard_dropped"],
            })
        print(f"  {label:28s} {cut_label:>6s}  "
              + "  ".join(f"{v}={scores[v]:.3f}" if scores.get(v) is not None else f"{v}=--"
                          for v in VARIANTS))


def paired_summary(df, variant, base="single"):
    """Paired per-(dataset,cut) comparison of `variant` against `base`."""
    p = df.pivot_table(index=["kind", "dataset", "cut"], columns="variant",
                       values="tail_nrmse")
    p = p.dropna(subset=[base, variant])
    if p.empty:
        return None
    a, b = p[base].to_numpy(float), p[variant].to_numpy(float)
    wins = int((b < a).sum())
    n = len(a)
    med_ratio = float(np.median(b / np.where(a == 0, np.nan, a)))
    try:
        from scipy.stats import wilcoxon
        stat, pv = wilcoxon(b, a)
        pv = float(pv)
    except Exception:
        pv = float("nan")
    # Dataset-level version (review D4): the 84 corpus rows are 3 CORRELATED
    # cuts of 28 curves, so the cell-level Wilcoxon has n = cells, not n =
    # independent systems.  Average over cuts within a dataset first.
    ds = p.groupby(level=["kind", "dataset"]).mean()
    ad, bd = ds[base].to_numpy(float), ds[variant].to_numpy(float)
    try:
        from scipy.stats import wilcoxon as _w
        pv_ds = float(_w(bd, ad)[1]) if len(ad) > 5 else float("nan")
    except Exception:
        pv_ds = float("nan")
    return {"n": n, "wins": wins, "losses": n - wins,
            "median_base": float(np.median(a)), "median_variant": float(np.median(b)),
            "mean_base": float(np.mean(a)), "mean_variant": float(np.mean(b)),
            "median_ratio": med_ratio, "p_wilcoxon": pv,
            "n_datasets": int(len(ad)), "wins_datasets": int((bd < ad).sum()),
            "p_wilcoxon_datasets": pv_ds}


def main():
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED + 7000)
    rows = []

    print("corpus datasets (fractional cuts)")
    for ds_id in range(1, N_DATASETS + 1):
        if ds_id not in CORPUS_V2_SET:
            continue
        try:
            x, y = load_dataset(ds_id)
        except Exception as e:
            print(f"  SKIP ds{ds_id}: {e}")
            continue
        if len(x) < 8:
            continue
        run_series(DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}"), ds_id, x, y, rng,
                   rows, kind="corpus")

    print("\nground-truth toys (fractional cuts)")
    from fit_toys import TOY_DATASETS, load_toy
    for name, info in TOY_DATASETS.items():
        try:
            x, y = load_toy(name)
        except Exception as e:
            print(f"  SKIP {name}: {e}")
            continue
        run_series(name, info["id"], x, y, rng, rows, kind="toy")

    print("\nstick pulling at the windows the literature offers")
    try:
        x, y = load_toy("toy_stick_pulling_envelope")
        run_series("stick_pulling_envelope", 109, x, y, rng, rows,
                   abs_cuts=(6, 13), kind="literature_cut")
    except Exception as e:
        print(f"  SKIP literature cuts: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # ----------------------------------------------------------------- report
    L = []
    L.append("Akaike-weighted model averaging vs the single AICc winner")
    L.append("=" * 66)
    L.append("")
    L.append("Tail nRMSE = RMSE / full-curve y-range.  Weights come from the")
    L.append("TRAINING window only; no tail information enters the choice.")
    L.append("")
    for kind, title in (("corpus", "A. Corpus datasets (fractional cuts 0.6/0.7/0.8)"),
                        ("toy", "B. Ground-truth toys (mechanism known)"),
                        ("literature_cut", "C. Stick pulling, literature-chosen windows")):
        sub = df[df.kind == kind]
        if sub.empty:
            continue
        L.append(title)
        L.append("-" * len(title))
        for variant in VARIANTS[1:]:
            s = paired_summary(sub, variant)
            if s is None:
                continue
            L.append(f"  {variant:16s} vs single: "
                     f"wins {s['wins']:3d}/{s['n']:3d} cells   "
                     f"median nRMSE {s['median_variant']:.4f} vs {s['median_base']:.4f}   "
                     f"mean {s['mean_variant']:.4f} vs {s['mean_base']:.4f}   "
                     f"p={s['p_wilcoxon']:.4g}")
            L.append(f"  {'':16s}  dataset level (mean over cuts): "
                     f"wins {s['wins_datasets']:3d}/{s['n_datasets']:3d} datasets"
                     f"   p={s['p_wilcoxon_datasets']:.4g}")
        L.append("  ('cells' = dataset x cut; the three cuts of one curve are")
        L.append("   correlated, so the dataset-level line is the honest n.)")
        L.append("")

    # ---------------------------------------------------- distribution detail
    piv = df.pivot_table(index=["kind", "dataset", "cut"], columns="variant",
                         values="tail_nrmse")
    meta = df[df.variant == "single"].set_index(["kind", "dataset", "cut"])[["n_cs2"]]
    piv = piv.join(meta).dropna(subset=["single", "avg_all"])
    real = piv[piv.index.get_level_values("kind").isin(["corpus", "toy"])]
    a = real["single"].to_numpy(float)
    b = real["avg_all"].to_numpy(float)
    rng_b = np.random.default_rng(0)

    L.append("D. Where does averaging act?  (corpus + toys pooled, n=%d cells, "
             "%d curves; intervals from a cluster bootstrap over curves)"
             % (len(a), real.index.get_level_values("dataset").nunique()))
    L.append("-" * 58)
    L.append("  quantile of tail nRMSE      single    avg_all")
    for q in (50, 75, 90, 95, 100):
        L.append(f"    P{q:<3d}                      {np.percentile(a, q):7.4f}   "
                 f"{np.percentile(b, q):7.4f}")
    d = b - a
    n_boot = 5000
    # CLUSTER bootstrap: resample DATASETS (curves), keeping all of a curve's
    # cuts together — the three cuts of one curve are not independent rows
    # (review 2026-09-05 item 9).  The Wilcoxon summaries above already use
    # the dataset level; the intervals now do too.
    ds_key = real.index.get_level_values("dataset").to_numpy()
    uniq = pd.unique(ds_key)
    members_of = {u: np.flatnonzero(ds_key == u) for u in uniq}
    idx = [np.concatenate([members_of[u] for u in
                           rng_b.choice(uniq, size=len(uniq))])
           for _ in range(n_boot)]
    boot_med = np.array([np.median(d[i]) for i in idx])
    # P90 (worst-decile) paired difference, WITH its bootstrap CI.  The v1
    # report asserted this CI straddled zero without ever computing it
    # (review D4); it is computed here or the sentence does not appear.
    p90_a = np.percentile(a, 90)
    p90_b = np.percentile(b, 90)
    p90_diff = float(p90_b - p90_a)
    boot_p90 = np.array([np.percentile(b[i], 90) - np.percentile(a[i], 90)
                         for i in idx])
    p90_lo, p90_hi = (float(np.percentile(boot_p90, 2.5)),
                      float(np.percentile(boot_p90, 97.5)))
    med_diff = float(np.median(d))
    med_lo, med_hi = (float(np.percentile(boot_med, 2.5)),
                      float(np.percentile(boot_med, 97.5)))
    med_ratio = float(np.median(b / a))
    L.append(f"  median paired difference (avg - single): {med_diff:+.4f} "
             f"[95% CI {med_lo:+.4f}, {med_hi:+.4f}]")
    L.append(f"  P90    paired difference (avg - single): {p90_diff:+.4f} "
             f"[95% CI {p90_lo:+.4f}, {p90_hi:+.4f}]")
    L.append(f"  median ratio avg/single: {med_ratio:.4f}  "
             f"(1.000 = averaging returns the winner unchanged)")
    thr = float(np.percentile(a, 75))
    L.append("  (the split below selects on the SAME winner errors it then"
             " scores: exploratory, subject to selection effects)")
    subgroup = {}
    for name, key, m in (("typical cases (single <= P75)", "typical", a <= thr),
                         ("bad cases    (single >  P75)", "bad", a > thr)):
        aa, bb = a[m], b[m]
        pct = 100 * (bb.mean() - aa.mean()) / aa.mean()
        subgroup[key] = {"n": int(m.sum()), "wins": int((bb < aa).sum()),
                         "mean_a": float(aa.mean()), "mean_b": float(bb.mean()),
                         "pct": float(pct)}
        L.append(f"  {name}: n={int(m.sum()):3d}  averaging wins {int((bb < aa).sum()):3d}  "
                 f"mean {aa.mean():.4f} -> {bb.mean():.4f} ({pct:+.1f}%)")
    L.append("")

    # ------------------------------------------------------ generated verdict
    corpus = df[df.kind == "corpus"]
    cs = paired_summary(corpus, "avg_all") or {}
    p90_sig = (p90_lo > 0) or (p90_hi < 0)
    med_sig = (med_lo > 0) or (med_hi < 0)
    L.append("Verdict  (generated from the numbers above — do not hand-edit)")
    L.append("-" * 60)
    if med_sig:
        L.append(f"  Akaike-weighted averaging DOES shift the median tail error "
                 f"({med_diff:+.4f}, CI excludes zero).")
    else:
        L.append("  NULL RESULT on the median: Akaike-weighted averaging does not")
        L.append("  reliably beat the single AICc winner at extrapolation.")
        L.append(f"  Median paired difference {med_diff:+.4f} "
                 f"[{med_lo:+.4f}, {med_hi:+.4f}] and median ratio "
                 f"{med_ratio:.4f}: in half the cells the")
        L.append("  weights are concentrated enough that averaging simply")
        L.append("  reproduces the winner.")
    if cs:
        L.append(f"  On the corpus the win rate is "
                 f"{cs['wins']}/{cs['n']} cells (p={cs['p_wilcoxon']:.3g}), "
                 f"{cs['wins_datasets']}/{cs['n_datasets']} datasets "
                 f"(p={cs['p_wilcoxon_datasets']:.3g}).")
    L.append("")
    bad = subgroup.get("bad", {})
    if bad:
        L.append(f"  Worst quartile: averaging wins {bad['wins']}/{bad['n']}, "
                 f"mean {bad['mean_a']:.4f} -> {bad['mean_b']:.4f} "
                 f"({bad['pct']:+.1f}%).")
    if p90_sig:
        L.append(f"  The P90 (worst-decile) paired difference is {p90_diff:+.4f} "
                 f"[{p90_lo:+.4f}, {p90_hi:+.4f}] — the CI EXCLUDES zero, so the")
        L.append("  tail effect is established at this corpus size.")
    else:
        L.append(f"  The P90 (worst-decile) paired difference is {p90_diff:+.4f} "
                 f"[{p90_lo:+.4f}, {p90_hi:+.4f}] — the CI straddles zero, so the")
        L.append("  tail effect is suggestive, NOT established.  It must not be")
        L.append("  reported as a finding.")
    L.append("")
    L.append("  Consequence for the paper: the prescription is 'report the")
    L.append("  competitive set as an uncertainty statement', and that is a")
    L.append("  TESTED position rather than a hedge — the obvious alternative was")
    L.append("  tried and does not deliver.  The thing to fix is the observation")
    L.append("  window, not the criterion; no post-hoc combination of models")
    L.append("  recovers what the window never contained.")
    L.append("")
    L.append(f"Rows: {len(df)}   file: {os.path.relpath(OUT_CSV, os.path.dirname(ANALYSIS_DIR))}")
    text = "\n".join(L)
    print("\n" + text)
    with open(OUT_TXT, "w") as fh:
        fh.write(text + "\n")
    print(f"\nWrote {OUT_CSV}\nWrote {OUT_TXT}")


if __name__ == "__main__":
    main()
