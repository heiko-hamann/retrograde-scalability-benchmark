"""
report_numbers.py — Emit report_figures/report_numbers.json (plan 3.1).

Single source of truth for every quantitative claim in the tech report.  All
numbers are recomputed from the result files (all_metrics.csv, best_fits.csv,
the results/analysis/* outputs, toy_metrics.csv) and stamped with the md5 of
all_metrics.csv so verify_consistency.py can detect drift.  The report prose
must cite these values — never hand-type a number again (PROJECT_REVIEW P0.1).

Aggregates cover corpus v2 (config.CORPUS_V2_SET, 32 datasets, frozen 2026-09).
hamann and gamma_peak are the same model (a·x^b·exp(±c·x)), as are amdahl and mm;
a "family" win view merges them via functions.canonical_func_name.

Usage:  python3.11 report_numbers.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, N_DATASETS, DATASET_DESCRIPTIONS,
                    CORPUS_V2_SET, CORPUS_V2_IDS, N_DATASETS_V2,
                    DATASET_P0_OVERRIDES)
from functions import (FUNCTION_MAP, canonical_func_name, N_REGISTERED,
                       N_FAMILIES)

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, "report_figures")
METRICS = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
BEST_FITS = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
TOY = os.path.join(RESULTS_DIR, "metrics", "toy_metrics.csv")
ANALYSIS = os.path.join(RESULTS_DIR, "analysis")
OUT = os.path.join(FIG_DIR, "report_numbers.json")

# hamann and gamma_peak are the same functional form (c -> -c); merge for family view
FAMILY_ALIAS = {"gamma_peak": "hamann/gamma_peak", "hamann": "hamann/gamma_peak",
                "amdahl": "amdahl/mm", "mm": "amdahl/mm"}   # both merged pairs

# nesting pairs: (complex, simpler-nested-inside)
NESTING_PAIRS = [
    ("gen_hamann", "hamann"),      # d=1
    ("richards", "logistic"),      # nu=1
    ("double_power", "mm"),        # b=1, c=1
    ("double_power", "hayes"),     # b=1, c=2
    ("gamma_peak", "f"),           # b=1
]


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(name):
    p = os.path.join(ANALYSIS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _incl(ds_id):
    return ds_id in CORPUS_V2_SET


def main():
    df = pd.read_csv(METRICS)
    conv = df[df.converged == True].copy()
    bf = pd.read_csv(BEST_FITS)
    bf_inc = bf[bf.dataset_id.isin(CORPUS_V2_SET)]

    R = {}
    R["source_md5"] = _md5(METRICS)   # top-level for verify_consistency
    # The toy blocks (R["toys"], R["curve_descriptors_toys"], corpus.n_toys) do
    # NOT derive from all_metrics.csv, so source_md5 cannot detect their drift —
    # stamp toy_metrics.csv separately (this is how the 2026-07 stale-toy block
    # went unnoticed).  verify_consistency.check_toy_numbers() gates it.
    R["toy_source_md5"] = _md5(TOY) if os.path.exists(TOY) else None
    R["_meta"] = {
        "source_md5": R["source_md5"],
        "toy_source_md5": R["toy_source_md5"],
        "note": "All numbers recomputed from result files; report prose must cite these.",
    }

    # ---- corpus ----
    n_toys = 0
    if os.path.exists(TOY):
        n_toys = pd.read_csv(TOY).dataset_id.nunique()
    R["corpus"] = {
        "n_datasets_total": N_DATASETS,
        "n_unique": N_DATASETS_V2,
        "n_benchmarked": N_DATASETS_V2,
        "corpus_v2_ids": list(CORPUS_V2_IDS),
        "excluded": sorted(set(range(1, N_DATASETS + 1)) - set(CORPUS_V2_IDS)),
        "n_toys": int(n_toys),
    }

    # ---- AICc winner counts (raw + family-merged) ----
    def _wins(series):
        vc = series.value_counts()
        return {f: {"count": int(c),
                    "datasets": sorted(int(d) for d in
                                       bf_inc.loc[bf_inc.best_aicc_func == f, "dataset_id"])}
                for f, c in vc.items()}
    R["aicc_wins"] = _wins(bf_inc.best_aicc_func)
    fam = bf_inc.best_aicc_func.map(lambda f: FAMILY_ALIAS.get(f, f))
    R["aicc_wins_family"] = {f: int(c) for f, c in fam.value_counts().items()}

    # ---- R^2 medians ----
    aicc_win_r2, best_r2 = [], []
    for ds in range(1, N_DATASETS + 1):
        if not _incl(ds):
            continue
        g = conv[conv.dataset_id == ds]
        if g.empty:
            continue
        w = bf.loc[bf.dataset_id == ds, "best_aicc_func"]
        if not w.empty:
            wr = g.loc[g.func_name == w.iloc[0], "r2"]
            if not wr.empty and np.isfinite(wr.iloc[0]):
                aicc_win_r2.append(float(wr.iloc[0]))
        if g.r2.notna().any():
            best_r2.append(float(g.r2.max()))
    R["r2"] = {
        "median_aicc_winner": float(np.median(aicc_win_r2)),
        "median_best": float(np.median(best_r2)),
        "n_best_r2_above_0.88": int(sum(v > 0.88 for v in best_r2)),
        "n_aicc_winner_r2_above_0.88": int(sum(v > 0.88 for v in aicc_win_r2)),
        "n_datasets": len(best_r2),
    }

    # ---- AIC vs AICc disagreement ----
    aw = _read("aicc_winners.csv")
    if aw is not None:
        awi = aw[aw.dataset_id.isin(CORPUS_V2_SET)]
        dis = awi[awi.best_aic_func != awi.best_aicc_func]
        R["aic_vs_aicc"] = {
            "agree": int((awi.best_aic_func == awi.best_aicc_func).sum()),
            "total": int(len(awi)),
            "disagreements": [
                {"dataset_id": int(r.dataset_id), "n": int(r.n_data),
                 "aic": r.best_aic_func, "aicc": r.best_aicc_func}
                for _, r in dis.iterrows()],
        }
        R["competitive_sets"] = {int(r.dataset_id): int(r.n_competitive)
                                 for _, r in awi.iterrows()}

    # ---- sample size: n, k_best, n/k, n<15 ----
    n_below_15, nk_below_10, nk = 0, 0, {}
    for ds in range(1, N_DATASETS + 1):
        if not _incl(ds):
            continue
        g = conv[conv.dataset_id == ds]
        if g.empty:
            continue
        n = int(g.n_points.iloc[0])
        if n < 15:
            n_below_15 += 1
        w = bf.loc[bf.dataset_id == ds, "best_aicc_func"]
        if not w.empty:
            k = FUNCTION_MAP[w.iloc[0]].n_params
            ratio = n / k
            nk[int(ds)] = round(ratio, 2)
            if ratio < 10:
                nk_below_10 += 1
    R["sample_size"] = {
        "n_below_15": n_below_15,
        "n_nk_best_below_10": nk_below_10,
        "n_datasets": len(nk),
        "nk_ratios": nk,
    }

    # ---- nesting: complex beats simpler by dAICc>2 ----
    nesting = {}
    for cx, simp in NESTING_PAIRS:
        pairs, better, examples = 0, 0, []
        for ds in range(1, N_DATASETS + 1):
            if not _incl(ds):
                continue
            g = conv[conv.dataset_id == ds]
            a = g.loc[g.func_name == cx, "aicc"]
            b = g.loc[g.func_name == simp, "aicc"]
            if a.empty or b.empty:
                continue
            av, bv = a.iloc[0], b.iloc[0]
            if not (np.isfinite(av) and np.isfinite(bv)):
                continue
            pairs += 1
            d = bv - av
            if d > 2:
                better += 1
                examples.append({"dataset_id": int(ds), "delta_aicc": round(float(d), 1)})
        examples.sort(key=lambda e: -e["delta_aicc"])
        nesting[f"{cx}_vs_{simp}"] = {
            "pairs_evaluable": pairs, "complex_better_by_dAICc2": better,
            "top_examples": examples[:5],
        }
    R["nesting"] = nesting

    # ---- robustness (perturbation) ----
    ps = _read("perturbation_stability.csv")
    if ps is not None and "excluded" in ps.columns:
        psi = ps[~ps.excluded]
        R["robustness"] = {
            **{k: int((psi.stability == k).sum())
               for k in ["ROBUST", "MODERATELY STABLE", "SENSITIVE",
                         "UNRESOLVED"]},
            "total": int(len(psi)),
        }

    # ---- jitter at the appendix level (review D1: the +-1% column) ----
    ps1 = _read("perturbation_stability_pct1.csv")
    if ps1 is not None and "excluded" in ps1.columns:
        p1 = ps1[~ps1.excluded]
        R["robustness_pct1"] = {
            **{k: int((p1.stability == k).sum())
               for k in ["ROBUST", "MODERATELY STABLE", "SENSITIVE",
                         "UNRESOLVED"]},
            "total": int(len(p1)),
            "level": (float(p1.noise_level.iloc[0])
                      if "noise_level" in p1.columns else 0.01),
            "median_retention": (
                round(float(p1.retention_of_reported_winner.median()), 3)
                if "retention_of_reported_winner" in p1.columns else None),
        }

    # ---- LOO agreement ----
    pw = _read("predictive_winners.csv")
    if pw is not None and "excluded" in pw.columns:
        pwi = pw[~pw.excluded]
        cmp = pwi[pwi.aicc_loocv_agree.notna()]
        R["loo"] = {
            "aicc_loo_agree": int(cmp.aicc_loocv_agree.sum()),
            "total": int(len(cmp)),
        }

    # ---- extrapolation ----
    ew = _read("extrapolation_winners.csv")
    if ew is not None and "excluded" in ew.columns:
        ewi = ew[~ew.excluded]
        cmp = ewi[ewi.agree.notna()]
        R["extrapolation"] = {
            "aicc_extrap_agree": int(cmp.agree.sum()),
            "total": int(len(cmp)),
        }
        ef = _read("extrapolation_full.csv")
        if ef is not None:
            R["extrapolation"]["median_tail_nrmse_by_cut"] = {
                str(c): round(float(ef[ef.cut == c].tail_nrmse.median()), 4)
                for c in sorted(ef.cut.unique())}
        # per-dataset AICc-winner vs extrapolation-winner (Appendix D)
        R["extrapolation"]["per_dataset"] = {
            int(r.dataset_id): {"aicc_winner": r.aicc_winner,
                                "extrap_winner": r.extrap_winner,
                                "agree": (None if pd.isna(r.agree) else bool(r.agree))}
            for _, r in ewi.iterrows()
            if pd.notna(r.extrap_winner)}

    # ---- sensitivity experiments ----
    sens = {}
    sac = _read("sensitivity_aicc_convention.csv")
    if sac is not None:
        saci = sac[~sac.excluded]
        flips = saci[saci.flipped]
        sens["aicc_convention"] = {
            "flips": int(len(flips)), "total": int(len(saci)),
            "convention": "primary K=k+1 (sigma^2 counted) vs alternative K=k",
            "datasets": [{"dataset_id": int(r.dataset_id),
                          "primary_kplus1": r.winner_kplus1,
                          "alt_k": r.winner_k} for _, r in flips.iterrows()],
        }
    ss = _read("sensitivity_seeds.csv")
    if ss is not None:
        ssi = ss[~ss.excluded]
        chg = ssi[ssi.changed]
        chg_fam_s = ssi[ssi.winner_with_seeds.map(canonical_func_name)
                        != ssi.winner_no_seeds.map(canonical_func_name)]
        sens["seeds"] = {
            "changed": int(len(chg)), "total": int(len(ssi)),
            "changed_by_family": int(len(chg_fam_s)),
            # a change on a dataset WITHOUT a manual seed is fresh-run optimiser
            # variance (the archive keeps the best-ever fit), not seed dependence
            "changed_with_seed": (int(chg.has_manual_seed.sum())
                                  if "has_manual_seed" in chg.columns else None),
            "datasets": [{"dataset_id": int(r.dataset_id),
                          "with_seeds": r.winner_with_seeds,
                          "no_seeds": r.winner_no_seeds} for _, r in chg.iterrows()],
        }
    sl = _read("sensitivity_logspace.csv")
    if sl is not None:
        sli = sl[(~sl.excluded) & (sl.all_y_positive) & sl.logspace_winner.notna()]
        chg = sli[sli.changed]
        chg_fam = sli[sli.linear_winner.map(canonical_func_name)
                      != sli.logspace_winner.map(canonical_func_name)]
        sens["logspace"] = {
            "changed": int(len(chg)), "total": int(len(sli)),
            "changed_by_family": int(len(chg_fam)),
            "datasets": [{"dataset_id": int(r.dataset_id), "linear": r.linear_winner,
                          "logspace": r.logspace_winner} for _, r in chg.iterrows()],
        }
    bw = _read("bootstrap_winners.csv")
    if bw is not None and "excluded" in bw.columns:
        bwi = bw[~bw.excluded]
        rate = ("winner_reselection_rate" if "winner_reselection_rate"
                in bwi.columns else "mode_freq")
        sens["bootstrap"] = {
            "scheme": (str(bwi.scheme.iloc[0]) if "scheme" in bwi.columns
                       else "iid residual"),
            "quantity": "P(reported winner re-selected | winner true)",
            "confident_ge_80pct": int((bwi[rate] >= 0.8).sum()),
            # 2.1 quotes a median and a "re-selected every time" count; both
            # come from here so neither is typed by hand and neither can be
            # left over from the i.i.d. scheme Phase 3 replaced
            # (PLAN_FINAL_CHECKS_2026-09 task 5).
            "median_reselection_rate": round(float(bwi[rate].median()), 3),
            "n_reselected_always": int((bwi[rate] >= 1.0).sum()),
            "aicc_eq_bootstrap_mode": int(bwi.winner_matches_aicc.sum()),
            "total": int(len(bwi)),
            "median_competitor_refit_failure_rate": (
                round(float(bwi.competitor_refit_failure_rate.median()), 4)
                if "competitor_refit_failure_rate" in bwi.columns else None),
            "per_dataset": {int(r.dataset_id): {"winner": r.mode_winner,
                            "reselection_rate": round(float(r[rate]), 3)}
                            for _, r in bwi.iterrows() if pd.notna(r[rate])},
        }
    R["sensitivity"] = sens

    # ---- toys (all 6) ----
    if os.path.exists(TOY):
        t = pd.read_csv(TOY)
        tc = t[t.converged == True]
        toys = {}
        for name, g in tc.groupby("dataset_name"):
            gg = g[g.aicc.notna() & np.isfinite(g.aicc)]
            if gg.empty:
                continue
            w = gg.loc[gg.aicc.idxmin()]
            toys[name] = {"winner": w.func_name, "r2": round(float(w.r2), 4),
                          "aicc": round(float(w.aicc), 1)}
        R["toys"] = toys

    # ---- curve descriptors (mode section §6) ----
    cd_path = os.path.join(ANALYSIS, "curve_descriptors.csv")
    if os.path.exists(cd_path):
        cd = pd.read_csv(cd_path)
        keep = ["peak_pos_frac", "tail_ratio", "rise_frac_10_90",
                "decline_frac", "spearman_xy", "shape_hint"]
        R["curve_descriptors"] = {
            r.label: {k: (None if pd.isna(r[k]) else
                          (round(float(r[k]), 4) if k != "shape_hint" else r[k]))
                      for k in keep}
            for _, r in cd.iterrows()}
        # toy anchors called out separately (known mechanisms)
        R["curve_descriptors_toys"] = {
            r.label: R["curve_descriptors"][r.label]
            for _, r in cd[cd.dataset_id >= 101].iterrows()}

    # ---- library arithmetic (review B1: 28 registered forms, 26 families) ----
    R["library"] = {
        "n_registered": int(N_REGISTERED),
        "n_families": int(N_FAMILIES),
        "merged_aliases": {"hamann": "gamma_peak", "amdahl": "mm"},
    }
    # bound-pinned parameters (review B8), from the derived n_pinned column
    if "n_pinned" in df.columns:
        cv2 = conv[conv.dataset_id.isin(CORPUS_V2_SET)]
        pin = cv2.groupby("func_name")["n_pinned"].agg(["sum", "count", "mean"])
        R["library"]["pinned_params"] = {
            f: {"total": int(r["sum"]), "fits": int(r["count"]),
                "mean_per_fit": round(float(r["mean"]), 3)}
            for f, r in pin[pin["sum"] > 0].iterrows()}
        R["library"]["n_fits_with_a_pinned_param"] = int((cv2.n_pinned > 0).sum())
        R["library"]["n_fits"] = int(len(cv2))

    # ---- realised vs nominal asymptotic class (review B2) ----
    fc_path = os.path.join(ANALYSIS, "fit_classes.csv")
    if os.path.exists(fc_path):
        fc = pd.read_csv(fc_path)
        fc = fc[fc.in_corpus_v2 & fc.converged]
        R["asymptotic_classes"] = {
            "n_fits": int(len(fc)),
            "n_nominal_equals_realised": int((fc.nominal == fc.realised).sum()),
            "n_moved": int((fc.nominal != fc.realised).sum()),
            "realised_counts": {k: int(v) for k, v in
                                fc.realised.value_counts().items()},
            "per_function": {f: {k: int(v) for k, v in
                                 g.realised.value_counts().items()}
                             for f, g in fc.groupby("func_name")},
        }
        try:
            from asymptotics import FORCED_CLASS
            R["asymptotic_classes"]["n_forced_by_bounds"] = int(len(FORCED_CLASS))
            R["asymptotic_classes"]["n_decided_by_fit"] = int(
                N_REGISTERED - len(FORCED_CLASS))
        except Exception:
            pass

    # ---- empirical curve shape (review C2/C3) ----
    cs_path = os.path.join(ANALYSIS, "corpus_shape.csv")
    if os.path.exists(cs_path):
        cs = pd.read_csv(cs_path)
        cs = cs[cs.in_corpus_v2]
        R["corpus"]["shape"] = {
            "retrograde": int((cs.curve_shape == "R").sum()),
            "retrograde_derived_metric_only": int((cs.curve_shape == "R*").sum()),
            "mild": int((cs.curve_shape == "m").sum()),
            "saturating": int((cs.curve_shape == "S").sum()),
            "rule": "decline = (y_max - mean last 3 y)/(y_max - y_min); "
                    "R > 0.25, m in [0.05, 0.25], S < 0.05; R* = R only after "
                    "the curation transform (ds15), not counted as observed",
        }
        R["corpus"]["transformed"] = {
            r.label: r["transform"] for _, r in cs.iterrows()
            if str(r["transform"]) not in ("—", "nan")}

    # ---- in-window extrapolation selection (review A1, the R2 headline) ----
    iw = _read("extrapolation_inwindow.csv")
    if iw is not None and len(iw):
        R.setdefault("extrapolation", {})["inwindow"] = {
            "n_cells": int(len(iw)),
            "n_datasets": int(iw.dataset_id.nunique()),
            "median_winner_tail_nrmse": round(float(iw.tail_nrmse.median()), 4),
            "median_best_tail_nrmse": round(float(iw.best_tail_nrmse.median()), 4),
            "median_median_function_nrmse": round(
                float(iw.median_tail_nrmse.median()), 4),
            "n_beats_median_function": int(iw.beats_median.sum()),
            "n_is_best": int(iw.is_best.sum()),
            "chance_level_is_best": round(float((1.0 / iw.n_ranked).mean()), 4),
            "n_over_2x_best": int((iw.ratio_to_best > 2).sum()),
            "median_ratio_to_best": round(float(iw.ratio_to_best.median()), 3),
            "median_winner_rank": int(iw.winner_rank.median()),
            "median_n_ranked": int(iw.n_ranked.median()),
            "median_norm_rank": round(
                float(((iw.winner_rank - 1) / (iw.n_ranked - 1)).median()), 4),
        }

    # ---- decision regret (PLAN_REGRET_ANALYSIS, analysis_regret.py) ----
    # The regret block is computed once, by analysis_regret.py, and dumped to
    # regret_summary.json; recomputing it here would create a second source of
    # truth for the same numbers.  Ingest it verbatim.
    rs_path = os.path.join(ANALYSIS, "regret_summary.json")
    if os.path.exists(rs_path):
        with open(rs_path) as fh:
            R["regret"] = json.load(fh)
    ws_path = os.path.join(ANALYSIS, "sensitivity_warmstart.json")
    if os.path.exists(ws_path):
        with open(ws_path) as fh:
            R["warmstart"] = json.load(fh)
    # Matched-distance contrast (analysis_regret_matched.py, task 1 of
    # PLAN_FINAL_CHECKS_2026-09): does window content act independently of
    # extrapolation distance for the DECISION?  Same rule — one producer.
    rm_path = os.path.join(ANALYSIS, "regret_matched.json")
    if os.path.exists(rm_path):
        with open(rm_path) as fh:
            R.setdefault("regret", {})["matched"] = json.load(fh)
    # Where the empirical optimum sits relative to the standard training
    # windows (analysis_extrapolation_peak.py writes peak_positions.csv); this
    # is what makes ladder S the "peak already observed" question.
    pp = _read("peak_positions.csv")
    if pp is not None and len(pp):
        R.setdefault("regret", {})["peak_positions"] = {
            "n_datasets": int(len(pp)),
            "n_peak_in_shortest_window": int(pp["peak_in_window_0.6"].sum()),
            "n_ladder_p_eligible": int(pp["in_ladder_p"].sum()),
            "peak_frac_min": round(float(pp.peak_frac.min()), 4),
            "peak_frac_median": round(float(pp.peak_frac.median()), 4),
            "peak_frac_max": round(float(pp.peak_frac.max()), 4),
        }

    # ---- competitive sets, deduplicated by family (review B4/B5) ----
    if aw is not None:
        awi2 = aw[aw.dataset_id.isin(CORPUS_V2_SET)]
        if "n_competitive4" in awi2.columns:
            R["competitive_sets_summary"] = {
                "n_alone_dAICc2": int((awi2.n_competitive == 1).sum()),
                "n_alone_dAICc4": int((awi2.n_competitive4 == 1).sum()),
                "median_size_dAICc2": int(awi2.n_competitive.median()),
                "max_size_dAICc2": int(awi2.n_competitive.max()),
                "median_size_dAICc4": int(awi2.n_competitive4.median()),
                "max_size_dAICc4": int(awi2.n_competitive4.max()),
                "total": int(len(awi2)),
                "note": "families merged (hamann=gamma_peak, amdahl=mm)",
            }

    # ---- seeds actually overridden (review D6: Methods said "six") ----
    # Counted as overrides that REACH the optimiser: scale_p0 overwrites most
    # registered seeds from the data (audit 2026-09-22 A7: 12 registered on
    # corpus v2, of which fewer are effective).
    from fit_all import effective_overrides, load_dataset as _load
    v2_registered = sorted(d for d in DATASET_P0_OVERRIDES if d in CORPUS_V2_SET)
    v2_effective = {}
    for d in v2_registered:
        xs, ys = _load(d)
        eff = effective_overrides(d, xs, ys)
        if eff:
            v2_effective[int(d)] = eff
    R["seed_overrides"] = {
        "n_registered": int(len(DATASET_P0_OVERRIDES)),
        "n_registered_in_corpus_v2": int(len(v2_registered)),
        "n_in_corpus_v2": int(len(v2_effective)),
        "datasets_v2": sorted(v2_effective),
        "functions_v2": {str(k): v for k, v in v2_effective.items()},
    }

    # ---- semantic clustering (review D6: rerun on v2) ----
    sc = _read("semantic_clustering.csv")
    if sc is not None:
        R["semantic_clustering"] = {
            r.test: {"n_datasets": int(r.n_datasets),
                     "n_same_group_pairs": int(r.n_same_group_pairs),
                     "share_winner": float(r.share_winner),
                     "all_pairs_baseline": float(r.all_pairs_baseline),
                     "p_perm": float(r.p_perm)}
            for _, r in sc.iterrows()}

    # ---- jitter stability at the reported level (review D1) ----
    if ps is not None and "retention_of_reported_winner" in ps.columns:
        psi2 = ps[~ps.excluded]
        R["robustness"]["level"] = (float(psi2.noise_level.iloc[0])
                                    if "noise_level" in psi2.columns else None)
        R["robustness"]["n_runs"] = (int(psi2.n_runs.iloc[0])
                                     if "n_runs" in psi2.columns else None)
        R["robustness"]["median_retention"] = round(
            float(psi2.retention_of_reported_winner.median()), 3)
        R["robustness"]["quantity"] = ("retention of the REPORTED winner "
                                       "(family-merged), not the modal winner")

    # ---- symbolic-regression promotion: before/after (review 2026-09-05 13) ----
    # Removing the two SR-discovered forms from the candidate set restores the
    # pre-promotion winner of every dataset (no other fit changed), so the
    # before/after table is a filter on the current archive.
    sr_forms = {"sqrt_affine", "double_gompertz"}
    changed = []
    for ds in sorted(CORPUS_V2_SET):
        g = conv[(conv.dataset_id == ds) & conv.aicc.notna()]
        g = g[np.isfinite(g.aicc)]
        if g.empty:
            continue
        after = g.sort_values(["aicc", "func_name"]).func_name.iloc[0]
        gb = g[~g.func_name.isin(sr_forms)]
        before = gb.sort_values(["aicc", "func_name"]).func_name.iloc[0] if len(gb) else None
        if before != after:
            changed.append({"dataset_id": int(ds), "before": before, "after": after})
    R["sr_promotion"] = {"n_datasets": int(len(CORPUS_V2_SET)),
                         "n_winner_changed": len(changed), "changed": changed}

    # ---- digitisation floor (config constants with provenance) ----
    from config import DIGITISATION_FLOOR
    R["digitisation_floor"] = dict(DIGITISATION_FLOOR)

    # ---- realised-class ranks the R2 prose quotes (extrapolation_by_class) ----
    # stored to 6 decimals: corpus_v2 formats the macros itself, and rounding
    # to 3 here first made 0.66467 print as 0.67 (audit 2026-09-22)
    bc = _read("extrapolation_by_class.csv")
    if bc is not None and "cell_class" in bc.columns:
        R.setdefault("extrapolation", {})["by_class"] = {
            str(r.cell_class): {"mean_norm_rank": round(float(r.mean_norm_rank), 6),
                                "median_perds_nrmse": (round(float(r.median_perds_nrmse), 6)
                                                       if pd.notna(r.median_perds_nrmse) else None),
                                "n_scored": int(r.n_scored),
                                "catastrophic_rate": (round(float(r.catastrophic_rate), 6)
                                                      if pd.notna(r.catastrophic_rate) else None),
                                "norm_rank_retrograde": (round(float(r.norm_rank_retrograde), 6)
                                                         if pd.notna(r.norm_rank_retrograde) else None),
                                "norm_rank_nonretrograde": (round(float(r.norm_rank_nonretrograde), 6)
                                                            if pd.notna(r.norm_rank_nonretrograde) else None)}
            for _, r in bc.iterrows()}
    bh = _read("extrapolation_by_horizon.csv")
    if bh is not None and "horizon" in bh.columns:
        R.setdefault("extrapolation", {})["by_horizon"] = {
            str(r.horizon): {"mean_norm_rank": round(float(r.mean_norm_rank), 6),
                             "median_tail_nrmse": round(float(r.median_tail_nrmse), 6),
                             "n_scored": int(r.n_scored)}
            for _, r in bh.iterrows()}
    if iw is not None and "fallback_used" in iw.columns and "inwindow" in R.get("extrapolation", {}):
        R["extrapolation"]["inwindow"]["n_raw_selector_failed"] = int(iw.fallback_used.sum())

    # ---- independent replicate evaluation of the decision policies ----
    rr_path = os.path.join(ANALYSIS, "regret_replicates.json")
    if os.path.exists(rr_path):
        with open(rr_path) as fh:
            R.setdefault("regret", {})["replicates"] = json.load(fh)

    # ---- fit diagnostics (review item 14) ----
    fd = _read("fit_diagnostics.csv")
    fdn = _read("fit_diagnostics_nested.csv")
    if fd is not None:
        R["fit_diagnostics"] = {
            "n_fits": int(len(fd)),
            "n_pinned": int((fd.n_pinned > 0).sum()),
            "n_grad_rel_over_1e3": int((fd.grad_rel > 1e-3).sum()),
            "n_grad_rel_over_1e3_unpinned": int(((fd.grad_rel > 1e-3) & (fd.n_pinned == 0)).sum()),
            "n_cond_over_1e8": int((fd.jac_cond > 1e8).sum()),
            "nested_pairs": int(len(fdn)) if fdn is not None else None,
            "nested_violations": int((~fdn.nested_ok).sum()) if fdn is not None else None,
        }

    R["notes"] = {
        "hamann_gamma_peak": "hamann a·x^b·exp(c·x) and gamma_peak a·x^b·exp(-c·x) "
                             "are the same model (c->-c); merge as one family, do not "
                             "count as two distinct winners.",
        "excluded_ds12": "ds12 is byte-identical to ds01; excluded from all aggregates.",
        "corpus_v2": "Aggregates cover the 32 frozen corpus-v2 ids (config.py, "
                     "2026-09); all 41 registered datasets remain fitted and archived.",
    }

    os.makedirs(FIG_DIR, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=2, default=str)
    print(f"Wrote {OUT}  (source_md5={R['_meta']['source_md5'][:12]})")

    # quick console summary
    print("\nHeadline numbers:")
    print(f"  corpus: {R['corpus']['n_unique']} unique + {R['corpus']['n_toys']} toys")
    print(f"  AICc wins: " + ", ".join(f"{k}:{v['count']}"
          for k, v in list(R['aicc_wins'].items())[:6]))
    print(f"  R2 median (AICc winner): {R['r2']['median_aicc_winner']:.3f}; "
          f"best R2>0.88: {R['r2']['n_best_r2_above_0.88']}/{R['r2']['n_datasets']}")
    if "aic_vs_aicc" in R:
        print(f"  AIC vs AICc disagree: {len(R['aic_vs_aicc']['disagreements'])}")
    if "robustness" in R:
        print(f"  robustness: {R['robustness']}")
    if "loo" in R:
        print(f"  LOO agreement: {R['loo']['aicc_loo_agree']}/{R['loo']['total']}")
    if "extrapolation" in R:
        print(f"  extrapolation agreement: {R['extrapolation']['aicc_extrap_agree']}/{R['extrapolation']['total']}")


if __name__ == "__main__":
    main()
