"""
corpus_v2.py — the v2 corpus view (cleanup of 29 Aug 2026) and its artifacts.

v2 is a VIEW over the untouched v1 registry: CORPUS_V2_DROPPED from config.py
removes {3, 12, 21, 34, 35-39}; the 32 survivors are renumbered contiguously
(V2_FROM_V1); the hamann->gamma_peak and amdahl->mm aliases are applied via
functions.canonical_func_name. Nothing on disk is renamed; reversal =
consuming the v1 tables again. Full map: docs/CORPUS_V2.md.

The corpus is FROZEN at 32 datasets (config.N_DATASETS_V2, review C1).

Outputs:
    results/analysis/aicc_winners_v2.csv     (v1_id, v2_id, winner, family, n)
    paper/tables/tab_master.tex              (v2-numbered master table)
    paper/tables/tab_wins_TEMP.tex           (v2 wins-by-family table)
    paper/tables/tab_axes.tex                (SI: x and y quantity and unit
                                              of every curve; Fig. 1 axes)
    paper/nums.tex                           (number macros for the prose)

Run with:  python3.11 corpus_v2.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, CORPUS_V2_IDS, V2_FROM_V1, CORPUS_V2_SET,
                    DATASET_DESCRIPTIONS, N_DATASETS_V2,
                    DATASET_Y_TRANSFORM_TEX, DATASET_X_LABELS, DEFAULT_X_LABEL,
                    DATASET_Y_LABELS)
from functions import (canonical_func_name, FUNCTION_REGISTRY,
                       N_REGISTERED, N_FAMILIES)

ROOT = os.path.dirname(os.path.abspath(__file__))
FUNCTION_MAP = {f.name: f for f in FUNCTION_REGISTRY}

# One source reference per v2 corpus member, keyed by v1 id -> bib key in
# paper/refs.bib PART 4 (srcNN stubs) or a full entry where one exists.
SOURCE_KEYS = {
    1: "src01", 2: "src02", 4: "src04", 5: "src05", 6: "src06", 7: "src07",
    8: "lerman2002mathematical", 9: "src09", 10: "src10",
    11: "hamann2013towards",        # was src11: the same article (same DOI)
    13: "src13",                    # Haase, Sauermann & Duecker 1965 (Z. Phys. Chem.); haase1965equilibrium is the Angew. Chem. review
    14: "src14", 15: "src15", 16: "src16", 17: "src17",
    18: "src18", 19: "src19", 20: "src20", 22: "src22", 23: "src23",
    24: "src24", 25: "src25", 26: "src26", 27: "src27", 28: "src28",
    29: "src29", 30: "src30", 31: "src31", 32: "src32", 33: "src33,src33b",  # Prada 2012 Fig. 4 replots Smith & Wang 2006 Table 2
    40: "jiang2026lmapf",
    41: "ijspeert2001collaboration",   # system origin; data are our ARGoS runs
}


# System names of the master table (v1 id -> TeX).  They describe the system
# and name no authors (the src column gives the source); the short names of
# Fig. 1 (paper/fig1_overview.DS_NAME) are the same systems.  Written out in
# full: the former 26-character cut produced names like "Sailfish group
# hunting att" (15 Nov 2026).
MASTER_SYSTEM = {
    1:  "Urban road network traffic",
    2:  "Highway traffic",
    4:  "Robot foraging (completion time)",
    5:  "Task allocation in a robot swarm",
    6:  "Robot swarm, Steiner trees",
    7:  "Bucket brigading in robot foraging",
    8:  "Robot foraging with interference",
    9:  "Robot team coordination",
    10: "Networked swarm, sensor range",
    11: "Swarm taxis success rate",
    13: r"HNO$_3$ electrolyte conductivity",
    14: "Consensus speed in a networked swarm",
    15: "Coverage by a robot swarm",
    16: "Swarm tracking of evasive targets",
    17: "Collective chase and escape",
    18: "Competitive multi-swarm puck collection",
    19: r"LiPF$_6$ electrolyte conductivity",
    20: "Distributed odor source localization",
    22: "MySQL database throughput",
    23: "Object manipulation by a robot swarm",
    24: "Juvenile coho salmon foraging success",
    25: "Multi-robot warehouse throughput",
    26: "N-bead swimmer locomotion",
    27: "Robot throughput at a common target area",
    28: "Collective decision accuracy under competition",
    29: "Ising dynamics on random graphs",
    30: "Sailfish group hunting (model)",
    31: "Robot foraging with pheromone trails",
    32: "PDE solver scalability",
    33: "Li-ion electrolyte conductivity",
    40: "Lifelong multi-agent path finding (Paris map)",
    41: "Stick pulling by robots (ARGoS)",
}


# Origin of the data behind each curve (v1 id), read from the source papers on
# 15 Nov 2026: the figure was matched to the stored points and the caption or
# text says how the data were obtained.
#   experiment  measurements on a physical system (laboratory, field, or runs
#               on real computer hardware)
#   simulation  output of a computer simulation of the system
#   model       a curve computed from equations
# NOT verified in a source: 11 (the author's own unpublished simulation output;
# no published figure matches it, label check 16 Dec 2026).  18 was checked on
# 16 Dec 2026 (Katz, MSc thesis 2023, Fig. 6.1a: simulation).  33 was checked
# on 16 Dec 2026: Prada et al. replot the conductivity formula of Smith & Wang
# 2006, Table 2; the 25 points match it within 0.015 mS/cm rms: "model".
DATA_ORIGIN = {
    1: "simulation", 2: "experiment", 4: "simulation", 5: "simulation",
    6: "simulation", 7: "simulation", 8: "model", 9: "simulation",
    10: "simulation", 11: "simulation", 13: "experiment", 14: "simulation",
    15: "simulation", 16: "simulation", 17: "simulation", 18: "simulation",
    19: "experiment", 20: "simulation", 22: "experiment", 23: "simulation",
    24: "experiment", 25: "simulation", 26: "simulation", 27: "model",
    28: "model", 29: "simulation", 30: "simulation", 31: "simulation",
    32: "experiment", 33: "model", 40: "simulation", 41: "simulation",
}

# Short forms for the origin column of the master table ("mod." is taken by
# the jitter column, so "model" stays whole).
ORIGIN_SHORT = {"simulation": "sim.", "experiment": "exp.", "model": "model"}

def tex(s):
    return str(s).replace("_", "\\_").replace("\u00d7", r"$\times$")


# Unicode in config axis labels -> LaTeX (tab_axes.tex)
_UNI_TEX = [("v\u0304/v\u2080", r"$\bar v/v_0$"), ("\u2212", "$-$"),
            ("y\u00b2 / x", r"$y^2/x$"), ("\u00b2", "$^2$"), ("\u2083", "$_3$"),
            ("\u2086", "$_6$"), ("\u03b2", r"$\beta$"), ("\u03c4", r"$\tau$"),
            ("%", r"\%")]


def axis_tex(label):
    t = " ".join(str(label).split())
    for a, b in _UNI_TEX:
        t = t.replace(a, b)
    return t


def main():
    A = os.path.join(RESULTS_DIR, "analysis")
    aicc = pd.read_csv(f"{A}/aicc_winners.csv")
    aicc = aicc[aicc.dataset_id.isin(CORPUS_V2_IDS)].copy()
    aicc["v2_id"] = aicc.dataset_id.map(V2_FROM_V1)
    aicc["family"] = aicc.best_aicc_func.map(canonical_func_name)
    aicc = aicc.sort_values("v2_id")

    am = pd.read_csv(f"{ROOT}/results/metrics/all_metrics.csv",
                     usecols=["dataset_id", "func_name", "r2"])
    pert = pd.read_csv(f"{A}/perturbation_stability.csv").set_index("dataset_id")
    boot = pd.read_csv(f"{A}/bootstrap_winners.csv").set_index("dataset_id")
    pred = pd.read_csv(f"{A}/predictive_winners.csv").set_index("dataset_id")
    # The `extr` column used to read extrapolation_winners.csv — the FULL-DATA
    # winner comparison that Phase 2 retired and the text no longer argues
    # from.  It is replaced by the two in-window quantities the paper does
    # argue from (PLAN_FINAL_CHECKS_2026-09 task 3), aggregated over the
    # dataset's cuts.  extrapolation_winners.csv stays on disk for the v1
    # record; nothing in the paper reads it.
    iw = pd.read_csv(f"{A}/extrapolation_inwindow.csv")
    iw_rank = iw.groupby("dataset_id").winner_rank.median()
    rgw = pd.read_csv(f"{A}/regret_winners.csv")
    rgw = rgw[(rgw.ladder == "S") & (rgw.interp == "linear")
              & rgw.winner_regret.notna()]
    iw_regret = rgw.groupby("dataset_id").winner_regret.median()
    dig = pd.read_csv(f"{A}/digitization_noise.csv").set_index("dataset_id")
    shape = pd.read_csv(f"{A}/corpus_shape.csv").set_index("dataset_id")

    # ------------------------------------------------------------- winners csv
    out_csv = f"{A}/aicc_winners_v2.csv"
    cols = ["v2_id", "dataset_id", "best_aicc_func", "family", "n_data",
            "n_competitive", "n_competitive_raw", "n_competitive4"]
    cols = [c for c in cols if c in aicc.columns]
    aicc[cols].rename(columns={"dataset_id": "v1_id"}).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}  ({len(aicc)} datasets)")

    # ------------------------------------------------------------ master table
    # jit classes as words: the former letters R/M/S/U reused R and S of the
    # shape column with other meanings (15 Nov 2026).  unres.: the light
    # fitter fails at zero jitter (audit 2026-09-22).
    cls = {"ROBUST": "stable", "MODERATELY STABLE": "mod.",
           "SENSITIVE": "sens.", "UNRESOLVED": "unres."}
    missing = [d for d in aicc.dataset_id if int(d) not in MASTER_SYSTEM]
    assert not missing, f"MASTER_SYSTEM lacks a name for v1 ids {missing}"
    rows = []
    for _, r in aicc.iterrows():
        ds = int(r.dataset_id)
        w = r.best_aicc_func
        m = am[(am.dataset_id == ds) & (am.func_name == w)]
        r2 = float(m.r2.iloc[0]) if len(m) else float("nan")
        system = MASTER_SYSTEM[ds]
        stab = cls.get(pert.loc[ds, "stability"], "?") if ds in pert.index else "?"
        # review D7: P(reported winner re-selected under the wild bootstrap)
        _rate = ("winner_reselection_rate" if "winner_reselection_rate"
                 in boot.columns else "mode_freq")
        bf = float(boot.loc[ds, _rate]) if ds in boot.index else None
        loo = bool(pred.loc[ds, "aicc_loocv_agree"]) if ds in pred.index else None
        loo_missing = ds not in pred.index
        rk = iw_rank.get(ds)
        ex_rank = "--" if rk is None or pd.isna(rk) else f"{float(rk):g}"
        rg = iw_regret.get(ds)
        ex_reg = "--" if rg is None or pd.isna(rg) else f"{float(rg):.2f}"
        frag = dig.loc[ds, "lose_robust_at"] if ds in dig.index else None
        frag = "--" if frag is None or pd.isna(frag) else f"{float(frag)*100:.1f}\\%"
        loo_s = "--" if loo_missing else ("\\cmark" if loo else "\\xmark")
        src = ("--" if ds not in SOURCE_KEYS else   # two sources: stacked
               "\\begin{tabular}[t]{@{}r@{}}" + "\\\\".join(
                   f"\\cite{{{k}}}" for k in SOURCE_KEYS[ds].split(","))
               + "\\end{tabular}"
               if "," in SOURCE_KEYS[ds] else f"\\cite{{{SOURCE_KEYS[ds]}}}")
        # review C2/C3: empirical shape letter and the y-transform flag
        shp = str(shape.loc[ds, "curve_shape"]) if ds in shape.index else "?"
        trn = DATASET_Y_TRANSFORM_TEX.get(ds, "--")
        rows.append(
            f"{int(r.v2_id)} & {system} & {ORIGIN_SHORT[DATA_ORIGIN[ds]]} & {int(r.n_data)} & {shp} & {trn} & "
            f"{tex(FUNCTION_MAP[w].display_name)} & "
            f"{r2:.3f} & {int(r.n_competitive)} & {stab} & {frag} & "
            f"{'--' if bf is None else f'{bf:.2f}'} & "
            f"{loo_s} & {ex_rank} & {ex_reg} & {src} \\\\")
    p = f"{ROOT}/paper/tables/tab_master.tex"
    open(p, "w").write(
        "% GENERATED by corpus_v2.py — v2 numbering (map: docs/CORPUS_V2.md)\n"
        + "\n".join(rows) + "\n")
    print(f"Wrote {p}  ({len(rows)} rows)")

    # ---------------------------------------------------- SI axis table (C7)
    # Fig. 1 panels carry no axis labels (32 panels); this table gives the
    # quantity and unit of both axes per curve, as stated in config.py
    # (audit 2026-09-22 C7, author decision 8 Nov 2026).
    ax_rows = []
    missing = [d for d in CORPUS_V2_IDS if d not in DATA_ORIGIN]
    assert not missing, f"DATA_ORIGIN lacks v1 ids {missing}"
    for v1 in sorted(CORPUS_V2_IDS, key=lambda d: V2_FROM_V1[d]):
        xl = DATASET_X_LABELS.get(v1, DEFAULT_X_LABEL)
        yl = DATASET_Y_LABELS.get(v1, '')
        ax_rows.append(
            f"{V2_FROM_V1[v1]} & {axis_tex(xl)} & {axis_tex(yl)} & "
            f"{DATASET_Y_TRANSFORM_TEX.get(v1, '--')} \\\\")
    p = f"{ROOT}/paper/tables/tab_axes.tex"
    open(p, "w").write(
        "% GENERATED by corpus_v2.py — v2 numbering; columns: v2 id & x & y "
        "& y transform\n" + "\n".join(ax_rows) + "\n")
    print(f"Wrote {p}  ({len(ax_rows)} rows)")

    # --------------------------------------------------------------- win table
    lines = []
    for fname, g in sorted(aicc.groupby("family"),
                           key=lambda kv: (-len(kv[1]), kv[0])):
        dss = ", ".join(f"ds{int(i):02d}" for i in sorted(g.v2_id))
        k = FUNCTION_MAP[fname].n_params
        disp = FUNCTION_MAP[fname].display_name
        lines.append(f"{tex(fname)} ({tex(disp)}) & {k} & {len(g)} & {dss} \\\\")
    p = f"{ROOT}/paper/tables/tab_wins_TEMP.tex"
    open(p, "w").write(
        "% GENERATED by corpus_v2.py — v2 numbering (map: docs/CORPUS_V2.md)\n"
        + "\n".join(lines) + "\n")
    print(f"Wrote {p}  ({len(lines)} families)")

    fam_counts = aicc.family.value_counts()
    print("\nv2 win counts:", dict(fam_counts))
    print(f"library: {N_REGISTERED} registered forms = {N_FAMILIES} families "
          f"(hamann=gamma_peak, amdahl=mm)")
    assert len(aicc) == N_DATASETS_V2, (len(aicc), N_DATASETS_V2)
    print(f"v2 corpus: {len(aicc)} datasets, {len(fam_counts)} winning families, "
          f"median winner R2 = "
          f"{aicc.apply(lambda r: am[(am.dataset_id==r.dataset_id)&(am.func_name==r.best_aicc_func)].r2.iloc[0], axis=1).median():.3f}")


# ---------------------------------------------------------------------------
# paper/nums.tex — every number the prose cites, as a LaTeX macro
# ---------------------------------------------------------------------------
# Rule (review C1/D6, plan 5.2): a number that exists as a macro must be
# written as the macro in main.tex.  Nothing here is typed by hand; each entry
# names the generated file it comes from.

def _num(v, fmt=None):
    if v is None:
        return "??"
    if fmt:
        return format(v, fmt)
    return str(v)


def paper_nums():
    import json
    A = os.path.join(RESULTS_DIR, "analysis")
    R = json.load(open(f"{ROOT}/report_figures/report_numbers.json"))
    M = {}

    def put(name, value, fmt=None):
        M[name] = _num(value, fmt)

    # ---- corpus (report_numbers.json: corpus) ----
    put("NMeasured", R["corpus"]["n_datasets_total"])
    put("NBench", R["corpus"]["n_benchmarked"])
    sh = R["corpus"].get("shape", {})
    put("NRetro", sh.get("retrograde"))
    put("NMild", sh.get("mild"))
    put("NSat", sh.get("saturating"))

    # ---- library (functions.py registry) ----
    put("LibForms", R["library"]["n_registered"])
    put("LibFamilies", R["library"]["n_families"])
    ac = R.get("asymptotic_classes", {})
    put("ClassForced", ac.get("n_forced_by_bounds"))
    put("ClassByFit", ac.get("n_decided_by_fit"))
    put("ClassFits", ac.get("n_fits"))
    put("ClassAgree", ac.get("n_nominal_equals_realised"))
    put("ClassMoved", ac.get("n_moved"))
    lib = R.get("library", {})
    put("PinnedFits", lib.get("n_fits_with_a_pinned_param"))
    put("PinnedOf", lib.get("n_fits"))

    # ---- R1: wins, R2 medians (report_numbers.json) ----
    put("MedianRsq", R["r2"]["median_aicc_winner"], ".3f")
    put("NWinFamilies", len(R["aicc_wins_family"]))
    top = max(R["aicc_wins_family"].items(), key=lambda kv: kv[1])
    put("TopFamilyWins", top[1])

    # ---- competitive sets (aicc_winners.csv, family-deduplicated) ----
    cs = R.get("competitive_sets_summary", {})
    put("CSAlone", cs.get("n_alone_dAICc2"))
    put("CSAloneFour", cs.get("n_alone_dAICc4"))
    put("CSMax", cs.get("max_size_dAICc2"))
    put("CSMedian", cs.get("median_size_dAICc2"))

    # ---- R2: in-window extrapolation (extrapolation_inwindow.csv) ----
    iw = R.get("extrapolation", {}).get("inwindow", {})
    put("IWCells", iw.get("n_cells"))
    put("IWDatasets", iw.get("n_datasets"))
    put("IWWinnerTail", iw.get("median_winner_tail_nrmse"), ".3f")
    put("IWBestTail", iw.get("median_best_tail_nrmse"), ".3f")
    put("IWMedianTail", iw.get("median_median_function_nrmse"), ".3f")
    put("IWBeatsMedian", iw.get("n_beats_median_function"))
    put("IWIsBest", iw.get("n_is_best"))
    if iw.get("chance_level_is_best") is not None:
        put("IWChancePct", round(100 * iw["chance_level_is_best"]))
        put("IWIsBestPct", round(100 * iw["n_is_best"] / iw["n_cells"]))
        put("IWOverTwoPct", round(100 * iw["n_over_2x_best"] / iw["n_cells"]))
    put("IWOverTwo", iw.get("n_over_2x_best"))
    put("IWRank", iw.get("median_winner_rank"))
    put("IWNRanked", iw.get("median_n_ranked"))
    put("IWRatio", iw.get("median_ratio_to_best"), ".2f")

    # ---- R2 decision version: regret (regret_summary.json) ----
    rg = R.get("regret", {})
    S = rg.get("ladder_S", {})
    put("RegCells", S.get("n_cells"))
    put("RegDatasets", S.get("n_datasets"))
    if S.get("censored_high_frac") is not None:
        put("RegCensoredPct", round(100 * S["censored_high_frac"]))
        put("RegCensored", S.get("n_censored_high"))
    put("RegWinnerMedian", S.get("winner_median_regret"), ".3f")
    put("RegBestMedian", S.get("best_median_regret"), ".3f")
    put("RegLibMedian", S.get("library_median_regret"), ".3f")
    put("RegExcessMedian", S.get("median_excess_regret"), ".3f")
    if S.get("within_five_frac") is not None:
        put("RegWithinFive", round(100 * S["within_five_frac"]))
        put("RegWithinFiveN", S.get("n_within_five"))
    if S.get("is_best_frac") is not None:
        put("RegIsBestPct", round(100 * S["is_best_frac"]))
    put("RegRhoNRMSE", rg.get("h1_rho_S"), ".2f")
    h3 = rg.get("h3_retro", {})
    put("RegSlopeOver", h3.get("slope_over"), ".3f")
    put("RegSlopeUnder", h3.get("slope_under"), ".3f")
    # the block permutation (labels shuffled within each dataset) is the one
    # the prose cites; the pooled one is anti-conservative here
    pv = h3.get("p_block", h3.get("p_perm"))
    # The macro carries its own relation symbol, so the prose writes
    # $p\RegSlopeP$ and reads correctly whether the permutation p is a value
    # or a bound: a p of exactly 0 means "below 1/N_PERM", never "0.000".
    def _pmacro(v):
        return ("<0.001" if v is not None and v < 0.001
                else (f"={v:.3f}" if v is not None else None))
    put("RegSlopeP", _pmacro(pv))
    # the same blocked test applied to the pooled (shape-mixed) cells, where
    # the apparent inversion does NOT survive
    h3a = rg.get("h3_all", {})
    put("RegSlopeInvP", _pmacro(h3a.get("p_block", h3a.get("p_perm"))))
    # ---- warm vs cold start (sensitivity_warmstart.json) ----
    ws = R.get("warmstart", {})
    put("WarmIdentical", ws.get("n_identical"))
    put("WarmCells", ws.get("n_cells"))

    # ---- matched-distance contrast (regret_matched.json, task 1) ----
    # Ladder P is the headline: within a fixed extrapolation-distance bin,
    # does a window that already contains the optimum buy a better decision?
    mt = rg.get("matched", {})
    mp = mt.get("by_ladder", {}).get("P", {})
    put("RegMatchedPreMedian", mp.get("pre_median"), ".3f")
    put("RegMatchedPostMedian", mp.get("post_median"), ".3f")
    put("RegMatchedN", mp.get("n_cells"))
    put("RegMatchedDatasets", mp.get("n_datasets"))
    put("RegMatchedDiff", mp.get("stat"), ".3f")
    put("RegMatchedP", _pmacro(mp.get("p_perm")))
    put("RegMatchedBlockP", _pmacro(mp.get("p_block")))
    pf = mt.get("paired_f", {})
    put("RegPairN", pf.get("n_pairs"))
    put("RegPairWorse", pf.get("n_worse_at_f100"))
    put("RegPairBetter", pf.get("n_better_at_f100"))
    put("RegPairTied", pf.get("n_tied"))
    put("RegPairP", _pmacro(pf.get("p_signed_rank")))
    put("RegPairSignP", _pmacro(pf.get("p_sign_test")))
    put("RegPairMedianDiff", pf.get("median_paired_diff"), ".4f")

    put("RegOverTen", S.get("n_over_ten_pct"))
    put("RegOverQuarter", S.get("n_over_quarter"))
    put("RegWinnerPNinety", S.get("winner_p90_regret"), ".3f")
    post = rg.get("ladder_P_postpeak", {})
    put("RegPostPeakMedian", post.get("median_regret"), ".3f")
    put("RegPostPeakCells", post.get("n_cells"))
    # "pre" = BEFORE the optimum (review 2026-09-05b item 2); the window that
    # ends AT the optimum is its own stratum
    pre = rg.get("ladder_P_prepeak", {})
    put("RegPreLadderMedian", pre.get("median_regret"), ".3f")
    put("RegPreLadderCells", pre.get("n_cells"))
    put("RegPreLadderDatasets", pre.get("n_datasets"))
    put("RegPreLadderDist", pre.get("median_distance"), ".2f")
    if pre.get("censored_high_frac") is not None:
        put("RegPreCensoredPct", round(100 * pre["censored_high_frac"]))
    at = rg.get("ladder_P_atpeak", {})
    put("RegAtPeakMedian", at.get("median_regret"), ".3f")
    put("RegAtPeakCells", at.get("n_cells"))
    put("RegAtPeakDatasets", at.get("n_datasets"))
    put("RegAtPeakDist", at.get("median_distance"), ".2f")
    put("RegPostPeakDist", post.get("median_distance"), ".2f")
    put("RegPostPeakDatasets", post.get("n_datasets"))
    P = rg.get("ladder_P", {})
    # eligible = peak inside the shortest standard window; scored = at least
    # one ladder-P window survived the n_train rule on that dataset
    pp = rg.get("peak_positions", {})
    put("RegPeakIn", pp.get("n_peak_in_shortest_window"))
    put("RegPeakFracMedian", pp.get("peak_frac_median"), ".2f")
    put("RegPEligible", pp.get("n_ladder_p_eligible"))
    put("RegPDatasets", P.get("n_datasets"))
    put("RegPCells", P.get("n_cells"))
    put("RegGrid", rg.get("definitions", {}).get("n_grid"))
    Lm = rg.get("ladder_LMAPF", {})
    put("RegLmapfMedian", Lm.get("winner_median_regret"), ".3f")
    put("RegLmapfCells", Lm.get("n_cells"))

    # ---- jitter, bootstrap, LOO (analysis outputs) ----
    rb = R.get("robustness", {})
    put("JitRobust", rb.get("ROBUST"))
    put("JitSensitive", rb.get("SENSITIVE"))
    put("JitUnresolved", rb.get("UNRESOLVED"))
    put("JitTotal", rb.get("total"))
    if rb.get("level") is not None:
        # the calibrated level is 1.52 %; round() used to print "2"
        put("JitLevelPct", 100 * rb["level"], ".1f")
    put("JitRuns", rb.get("n_runs"))
    rb1 = R.get("robustness_pct1", {})
    put("JitOneRobust", rb1.get("ROBUST"))
    put("JitOneSensitive", rb1.get("SENSITIVE"))
    put("JitOneTotal", rb1.get("total"))
    bs = R.get("sensitivity", {}).get("bootstrap", {})
    put("BootConfident", bs.get("confident_ge_80pct"))
    put("BootTotal", bs.get("total"))
    put("BootMedian", bs.get("median_reselection_rate"), ".2f")
    put("BootPerfect", bs.get("n_reselected_always"))
    lo = R.get("loo", {})
    put("LooAgree", lo.get("aicc_loo_agree"))
    put("LooTotal", lo.get("total"))

    # ---- sensitivity (Appendix D) ----
    sens = R.get("sensitivity", {})
    for tag, key in (("Logspace", "logspace"), ("Seeds", "seeds")):
        d = sens.get(key, {})
        put(f"{tag}Changed", d.get("changed"))
        put(f"{tag}Total", d.get("total"))
        put(f"{tag}ChangedFam", d.get("changed_by_family"))
    put("SeedsChangedSeeded", sens.get("seeds", {}).get("changed_with_seed"))
    ac2 = sens.get("aicc_convention", {})
    put("AiccConvFlips", ac2.get("flips"))
    put("AiccConvTotal", ac2.get("total"))
    so = R.get("seed_overrides", {})
    put("SeedOverrides", so.get("n_in_corpus_v2"))
    put("SeedOverridesAll", so.get("n_registered"))

    # ---- semantic clustering (semantic_clustering.csv) ----
    sc = R.get("semantic_clustering", {})
    for tag, key in (("Domain", "domain"), ("Shape", "shape")):
        d = sc.get(key, {})
        if d:
            put(f"Sem{tag}Pct", 100 * d["share_winner"], ".1f")
            put(f"Sem{tag}BasePct", 100 * d["all_pairs_baseline"], ".1f")
            put(f"Sem{tag}P", d["p_perm"], ".2f")

    # ---- LMAPF weighted windows (sims/lmapf/lmapf_weighted_fits.csv) ----
    wf = f"{ROOT}/sims/lmapf/lmapf_weighted_fits.csv"
    if os.path.exists(wf):
        w = pd.read_csv(wf)
        for tag, key in (("Pub", "published (N<=320)"), ("Ext", "extended (full)")):
            g = w[w["window"] == key]
            if len(g):
                put(f"Lmapf{tag}ChiLo", g.red_chi2.min(),
                    ".2f" if tag == "Pub" else ".0f")
                put(f"Lmapf{tag}ChiHi", g.red_chi2.max(),
                    ".1f" if tag == "Pub" else ".0f")
        pa = w[(w["window"] == "published (N<=320)")
               & (w["map"] == "Paris_1_256_small")]
        if len(pa):
            put("LmapfParisChi", float(pa.red_chi2.iloc[0]), ".2f")
    # the same window refitted on the disjoint evaluation seeds, and the
    # correlation between adjacent N that makes the diagonal chi^2 approximate
    # (sims/lmapf/fit_lmapf_weighted_eval.py; audit 2026-09-22, decision 4)
    we = f"{ROOT}/sims/lmapf/lmapf_weighted_eval_seeds.csv"
    if os.path.exists(we):
        e = pd.read_csv(we)
        pe = e[e["map"] == "Paris_1_256_small"]
        if len(pe):
            put("LmapfParisChiEval", float(pe.red_chi2.iloc[0]), ".2f")
            pv = float(pe.p_value.iloc[0])
            mant, ex = f"{pv:.1e}".split("e")
            put("LmapfParisPEval", f"{mant}\\times10^{{{int(ex)}}}")   # math mode
            put("LmapfParisEvalWinner", tex(str(pe.weighted_winner.iloc[0])))
        put("LmapfEvalChiLo", e.red_chi2.min(), ".1f")
        put("LmapfEvalChiHi", e.red_chi2.max(), ".0f")
        put("LmapfAdjCorrLo", e.adjacent_n_corr.min(), ".2f")
        put("LmapfAdjCorrHi", e.adjacent_n_corr.max(), ".2f")

    # ---- model averaging (model_averaging.csv) ----
    ma_path = f"{A}/model_averaging.csv"
    if os.path.exists(ma_path):
        ma = pd.read_csv(ma_path)
        piv = ma.pivot_table(index=["kind", "dataset_id", "cut"],
                             columns="variant", values="tail_nrmse").dropna(
                                 subset=["single", "avg_all"])
        corp = piv.loc[piv.index.get_level_values("kind") == "corpus"]
        pooled = piv.loc[piv.index.get_level_values("kind").isin(["corpus", "toy"])]
        put("MavgWins", int((corp["avg_all"] < corp["single"]).sum()))
        put("MavgCells", len(corp))
        put("MavgRatio", float((pooled["avg_all"] / pooled["single"]).median()), ".3f")

    # ---- review 2026-09-05 additions ----
    put("NRetroDerived", sh.get("retrograde_derived_metric_only"))
    ex = R.get("extrapolation", {})
    bc = ex.get("by_class", {})
    def _rank(cls):
        return bc.get(cls, {}).get("mean_norm_rank")
    decl = [v for v in (_rank("C"), _rank("D"), _rank("E")) if v is not None]
    put("ClassRankDeclLo", min(decl) if decl else None, ".2f")
    put("ClassRankDeclHi", max(decl) if decl else None, ".2f")
    put("ClassRankB", _rank("B"), ".2f")
    put("ClassRankA", _rank("A"), ".2f")
    put("ClassRankBRetro", bc.get("B", {}).get("norm_rank_retrograde"), ".2f")
    put("ClassRankBNonRetro", bc.get("B", {}).get("norm_rank_nonretrograde"), ".2f")
    bh = ex.get("by_horizon", {})
    put("HorizonRankFalling", bh.get("falling", {}).get("mean_norm_rank"), ".2f")
    put("HorizonRankRising", bh.get("rising", {}).get("mean_norm_rank"), ".2f")
    put("HorizonRankFlat", bh.get("flat", {}).get("mean_norm_rank"), ".2f")
    put("IWRawFail", iw.get("n_raw_selector_failed"))
    # nested-model reseeding (review 2026-09-05b item 1): how many window
    # fits the third stage replaced, and how many windows' winners it touched
    for sfx, tag in (("", "S"), ("_peak", "P")):
        fp = f"{A}/extrapolation_full{sfx}.csv"
        if os.path.exists(fp):
            fd = pd.read_csv(fp)
            if "seed_source" in fd.columns:
                fd = fd[fd.dataset_id.isin(CORPUS_V2_SET)]
                nested = fd.seed_source.astype(str).str.startswith("nested")
                put(f"Nested{tag}Fits", int(nested.sum()))
                put(f"Nested{tag}Of", int(len(fd)))
    inw = pd.read_csv(f"{A}/extrapolation_inwindow.csv")
    fd = pd.read_csv(f"{A}/extrapolation_full.csv")
    if "seed_source" in fd.columns:
        key = fd.set_index(["dataset_id", "cut", "func_name"]).seed_source
        src = [key.get((int(r.dataset_id), float(r.cut), r.inwindow_winner), "")
               for _, r in inw.iterrows()]
        put("NestedSWinners", int(sum(str(v).startswith("nested") for v in src)))
    rsf = rg.get("raw_selector_failures", {})
    put("RegRawFailS", rsf.get("S", {}).get("n_fallback"))
    put("RegRawFailP", rsf.get("P", {}).get("n_fallback"))
    # H3b shape contrast (systems as units)
    h3b = rg.get("h3b_shape", {}).get("retro", {})
    put("ShapeN", h3b.get("n"))
    put("ShapeMedian", h3b.get("median_contrast"), "+.3f")
    ci = h3b.get("median_ci95") or [None, None]
    put("ShapeCILo", ci[0], "+.3f")
    put("ShapeCIHi", ci[1], "+.3f")
    put("ShapeOverCostlier", h3b.get("n_over_costlier"))
    put("ShapeUnderCostlier", h3b.get("n_under_costlier"))
    put("ShapeP", _pmacro(h3b.get("p_signed_rank")))
    put("ShapeSignP", _pmacro(h3b.get("p_sign_test")))
    for dk, tag in (("0.5", "Half"), ("1", "One")):
        od = h3b.get("by_octave", {}).get(dk, {})
        put(f"Shape{tag}N", od.get("n_eligible"))
        put(f"Shape{tag}Median", od.get("median_contrast"), "+.3f")
        put(f"Shape{tag}Over", od.get("n_over_costlier"))
        put(f"Shape{tag}Under", od.get("n_under_costlier"))
        put(f"Shape{tag}SignP", _pmacro(od.get("p_sign_test")))
    # H6 baselines
    bl = rg.get("baselines", {})
    def _base(key, pol, field="median"):
        return bl.get(key, {}).get(pol, {}).get(field)
    put("BaseSWinner", bl.get("S:all", {}).get("winner_median"), ".3f")
    put("BaseSObs", _base("S:all", "observed_best"), ".3f")
    put("BaseSLargest", _base("S:all", "largest_tested"), ".3f")
    put("BaseSCapped", _base("S:all", "fitted_capped"), ".3f")
    # strata: before / at / past (review 2026-09-05b item 2)
    put("BasePPreWinner", bl.get("P:before", {}).get("winner_median"), ".3f")
    put("BasePPreObs", _base("P:before", "observed_best"), ".3f")
    put("BasePPreLargest", _base("P:before", "largest_tested"), ".3f")
    put("BasePPreCapped", _base("P:before", "fitted_capped"), ".3f")
    put("BasePPreN", bl.get("P:before", {}).get("n_cells"))
    put("BasePPreSystems", bl.get("P:before", {}).get("n_systems"))
    put("BasePPreObsBetter", _base("P:before", "observed_best", "n_better_than_winner"))
    put("BasePPreObsWorse", _base("P:before", "observed_best", "n_worse_than_winner"))
    put("BasePPreObsSysBetter", _base("P:before", "observed_best", "per_system_policy_better"))
    put("BasePPreObsSysWorse", _base("P:before", "observed_best", "per_system_policy_worse"))
    put("BasePPreObsSysN", _base("P:before", "observed_best", "per_system_n"))
    put("BasePPreObsSysDiff", _base("P:before", "observed_best", "per_system_median_diff"), "+.3f")
    put("BasePAtWinner", bl.get("P:at", {}).get("winner_median"), ".3f")
    put("BasePAtObs", _base("P:at", "observed_best"), ".3f")
    put("BasePAtN", bl.get("P:at", {}).get("n_cells"))
    put("BasePAtObsBetter", _base("P:at", "observed_best", "n_better_than_winner"))
    put("BasePAtObsWorse", _base("P:at", "observed_best", "n_worse_than_winner"))
    put("BasePPastWinner", bl.get("P:past", {}).get("winner_median"), ".3f")
    put("BasePPastObs", _base("P:past", "observed_best"), ".3f")
    put("BasePPastN", bl.get("P:past", {}).get("n_cells"))
    # independent replicate evaluation
    rp = rg.get("replicates", {})
    pre = rp.get("traffic CAs, ladder P before-peak", {})
    put("RepPreN", pre.get("n"))
    put("RepPreSystems", pre.get("n_systems"))
    put("RepPreFitted", pre.get("regret_fitted", {}).get("median"), ".3f")
    put("RepPreObs", pre.get("regret_observed_best", {}).get("median"), ".3f")
    put("RepPreFloor", pre.get("regret_noise_floor", {}).get("median"), ".3f")
    put("RepPreFittedBetter", pre.get("fitted_better_than_observed_best"))
    put("RepPreObsBetter", pre.get("observed_best_better_than_fitted"))
    at = rp.get("traffic CAs, ladder P at-peak", {})
    put("RepAtN", at.get("n"))
    put("RepAtFitted", at.get("regret_fitted", {}).get("median"), ".3f")
    put("RepAtObs", at.get("regret_observed_best", {}).get("median"), ".3f")
    post = rp.get("traffic CAs, ladder P past-peak", {})
    put("RepPostN", post.get("n"))
    put("RepPostFitted", post.get("regret_fitted", {}).get("median"), ".3f")
    put("RepPostObs", post.get("regret_observed_best", {}).get("median"), ".3f")
    # LMAPF, narrow window on seeds >= 32 (local-window regret)
    lw = rp.get("LMAPF window (local-window regret), all cells", {})
    put("RepLmapfWinSeeds", rp.get("lmapf_window_min_seed"))
    put("RepLmapfWinN", lw.get("n"))
    put("RepLmapfWinPairedN", lw.get("paired", {}).get("n"))
    put("RepLmapfWinFitted", lw.get("paired", {}).get("median_fitted"), ".4f")
    put("RepLmapfWinObs", lw.get("paired", {}).get("median_observed_best"), ".4f")
    put("RepLmapfWinFittedBetter", lw.get("paired", {}).get("fitted_better"))
    put("RepLmapfWinObsBetter", lw.get("paired", {}).get("observed_best_better"))
    lm = rp.get("lmapf_evaluable:lmapf_window_seeds_ge32", {})
    put("RepLmapfEval", lm.get("n"))
    put("RepLmapfEvalOf", lm.get("of"))
    lwb = rp.get("LMAPF window (local-window regret), before-peak", {})
    put("RepLmapfWinBeforeEval", lwb.get("regret_fitted", {}).get("n"))
    # LMAPF, full dense grid on independent seeds (full-domain regret)
    lf = rp.get("LMAPF full grid (full-domain regret), all cells", {})
    put("RepLmapfFullN", lf.get("n"))
    put("RepLmapfFullMaps", lf.get("n_systems"))
    put("RepLmapfFullPairedN", lf.get("paired", {}).get("n"))
    put("RepLmapfFullFitted", lf.get("paired", {}).get("median_fitted"), ".3f")
    put("RepLmapfFullObs", lf.get("paired", {}).get("median_observed_best"), ".3f")
    put("RepLmapfFullFittedBetter", lf.get("paired", {}).get("fitted_better"))
    put("RepLmapfFullObsBetter", lf.get("paired", {}).get("observed_best_better"))
    put("RepLmapfFullSysFittedBetter", lf.get("paired", {}).get("per_system_fitted_better"))
    put("RepLmapfFullSysN", lf.get("paired", {}).get("n_systems"))
    for st, tag in (("before", "Before"), ("at", "At"), ("past", "Past")):
        g = rp.get(f"LMAPF full grid (full-domain regret), {st}-peak", {})
        put(f"RepLmapfFull{tag}N", g.get("n"))
        put(f"RepLmapfFull{tag}Maps", g.get("n_systems"))
        put(f"RepLmapfFull{tag}Fitted", g.get("regret_fitted", {}).get("median"), ".3f")
        put(f"RepLmapfFull{tag}FittedN", g.get("regret_fitted", {}).get("n"))
        put(f"RepLmapfFull{tag}Obs", g.get("regret_observed_best", {}).get("median"), ".3f")
        put(f"RepLmapfFull{tag}Floor", g.get("regret_noise_floor", {}).get("median"), ".3f")
        put(f"RepLmapfFull{tag}FittedBetter", g.get("paired", {}).get("fitted_better"))
        put(f"RepLmapfFull{tag}ObsBetter", g.get("paired", {}).get("observed_best_better"))
        put(f"RepLmapfFull{tag}SysDiff", g.get("paired", {}).get("per_system_median_diff"), "+.3f")
    put("RepLmapfOf", lm.get("of"))
    # narrow-window campaign, before-peak stratum: almost nothing is
    # evaluable there (the grid sits around the optimum); the full-grid
    # macros above carry the before-peak result
    lmo = rp.get("LMAPF window (local-window regret), before-peak", {})
    put("RepLmapfPreFitted", lmo.get("regret_fitted", {}).get("median"), ".3f")
    put("RepLmapfPreObs", lmo.get("regret_observed_best", {}).get("median"), ".3f")
    put("RepLmapfPreN", lmo.get("regret_fitted", {}).get("n"))
    # warm vs cold training-SSE counts
    put("WarmBetterTrain", ws.get("warm_better_train"))
    put("ColdBetterTrain", ws.get("cold_better_train"))
    put("WarmPairs", ws.get("n_pairs"))
    # digitisation floor
    dfl = R.get("digitisation_floor", {})
    put("DigiRMS", dfl.get("rms_diff_pct"), ".2f")
    put("DigiPerTrace", dfl.get("per_trace_pct"), ".2f")
    put("DigiPoints", dfl.get("n_shared_points"))
    put("DigiMarkerLo", dfl.get("marker_min_pct"), ".2f")
    put("DigiMarkerHi", dfl.get("marker_max_pct"), ".2f")
    # zero-jitter optimiser control
    dn_path = f"{A}/digitization_noise.csv"
    jz = (None, None, None)
    if os.path.exists(dn_path):
        dn = pd.read_csv(dn_path)
        if "retention_0permille" in dn.columns:
            jz = (float(dn.retention_0permille.median()),
                  int((dn.retention_0permille < 1.0).sum()), int(len(dn)))
    put("JitZeroMedian", jz[0], ".2f")
    put("JitZeroBelowOne", jz[1])
    put("JitZeroTotal", jz[2])
    # SR promotion before/after
    srp = R.get("sr_promotion", {})
    put("SRPromoChanged", srp.get("n_winner_changed"))
    # fit diagnostics
    fdg = R.get("fit_diagnostics", {})
    put("DiagNested", fdg.get("nested_pairs"))
    put("DiagNestedViol", fdg.get("nested_violations"))
    put("DiagCondHigh", fdg.get("n_cond_over_1e8"))
    put("DiagGradUnpinned", fdg.get("n_grad_rel_over_1e3_unpinned"))
    put("DiagFits", fdg.get("n_fits"))
    # orientation gate
    skipped = rg.get("orientation_gate_skipped", {})
    put("RegSkipped", len(skipped))

    # ---- simulator-study claims the Results quote by hand (review: no typed numbers) ----
    from functions import canonical_func_name as _cf
    lw = f"{ROOT}/sims/lmapf/lmapf_window_fits.csv"
    if os.path.exists(lw):
        w = pd.read_csv(lw)
        w.columns = [c.lower() for c in w.columns]
        w = w[w.y_variant == "throughput_mean"] if "y_variant" in w.columns else w
        pub = w[w.window.str.startswith("published")].set_index("map")
        ext = w[w.window.str.startswith("extended")].set_index("map")
        maps = sorted(set(pub.index) & set(ext.index))
        flips = sum(_cf(pub.loc[m, "winner"]) != _cf(ext.loc[m, "winner"]) for m in maps)
        ties = int((pub.loc[maps, "delta_aicc_2nd"] <= 2.0).sum())
        put("LmapfMaps", len(maps))
        put("LmapfFlips", flips)
        put("LmapfPubTies", ties)
        put("LmapfPubTieMaxDelta", float(pub.loc[maps, "delta_aicc_2nd"].sort_values().iloc[max(ties - 1, 0)]) if ties else None, ".1f")
        if "Paris_1_256_small" in pub.index:
            put("LmapfParisPubWinner", tex(pub.loc["Paris_1_256_small", "winner"]))
            put("LmapfParisExtWinner", tex(ext.loc["Paris_1_256_small", "winner"]))
    lwf = f"{ROOT}/sims/lmapf/lmapf_weighted_fits.csv"
    if os.path.exists(lwf):
        wf2 = pd.read_csv(lwf)
        pubw = wf2[wf2.window.str.startswith("published")]
        extw = wf2[wf2.window.str.startswith("extended")]
        put("LmapfWeightedAgree", int(wf2.agree.sum()))
        put("LmapfWeightedCells", int(len(wf2)))
        # a mode that is a tie is reported as the tie, not as its
        # alphabetically first member (audit 2026-09-22: 3-3 on the
        # published window)
        def _mode(s):
            if not len(s):
                return None
            vc = s.map(_cf).value_counts()
            top = sorted(vc[vc == vc.max()].index)
            return " / ".join(tex(t) for t in top)
        put("LmapfWeightedPubMode", _mode(pubw.weighted_winner))
        put("LmapfWeightedExtMode", _mode(extw.weighted_winner))
    c8 = f"{ROOT}/sims/studies/c8_fits.csv"
    if os.path.exists(c8):
        c = pd.read_csv(c8)
        blk = c[c.block == "A_env_cut6_k2"].copy()
        blk = blk[blk.aicc.notna()].sort_values("aicc")
        if len(blk) >= 2:
            fin = blk[blk.tail_nrmse.notna() & np.isfinite(blk.tail_nrmse)].copy()
            fin["tail_rank"] = fin.tail_nrmse.rank(method="min").astype(int)
            win, run = blk.iloc[0], blk.iloc[1]
            put("StickWinner", tex(win.func))
            put("StickWinnerTailRank", int(fin.loc[fin.func == win.func, "tail_rank"].iloc[0]) if (fin.func == win.func).any() else None)
            put("StickRanked", int(len(fin)))
            put("StickRunnerUp", tex(run.func))
            put("StickRunnerDelta", float(run.aicc - win.aicc), ".1f")
            put("StickRunnerTailRank", int(fin.loc[fin.func == run.func, "tail_rank"].iloc[0]) if (fin.func == run.func).any() else None)
    c5 = f"{ROOT}/sims/studies/c5_fits.csv"
    tm = f"{RESULTS_DIR}/metrics/toy_metrics.csv"
    if os.path.exists(c5) and os.path.exists(tm):
        c5f = pd.read_csv(c5)
        full = c5f[c5f.model == "nasch"].sort_values("aicc")
        put("CaFullWinner", tex(full.func.iloc[0]) if len(full) else None)
        t = pd.read_csv(tm)
        t = t[(t.dataset_name == "toy_nasch_traffic") & (t.converged == True) & t.aicc.notna()]
        put("CaHalfWinner", tex(t.sort_values(["aicc", "func_name"]).func_name.iloc[0]) if len(t) else None)

    # ---- the illustrated window ladder (window_ladder_summary.csv, written
    # by plot_window_ladder_per_dataset.py) ----
    wl = f"{A}/window_ladder_summary.csv"
    if os.path.exists(wl):
        from window_ladder import paired_summary
        # the curves that support all three windows, as Fig. 3(d,e) plots them
        W = paired_summary(pd.read_csv(wl))
        put("WinPairedN", int(W.v2_id.nunique()))
        for key, tag in (("before", "Before"), ("just_past", "JustPast"),
                         ("well_past", "WellPast")):
            g = W[W.stratum == key]
            put(f"Win{tag}N", int(len(g)))
            put(f"Win{tag}Median", float(g.regret.median()), ".3f")
            put(f"Win{tag}Censored", int((g.status == "censored_high").sum()))
            put(f"Win{tag}OverTen", int((g.regret > 0.10).sum()))
        put("WinTailA", "15\\%")
        put("WinTailB", "50\\%")

    # ---- competitive sets, as Fig. 2b plots them (aicc_winners_v2.csv) ----
    aw = f"{A}/aicc_winners_v2.csv"
    if os.path.exists(aw):
        AW = pd.read_csv(aw)
        put("CSUnique", int((AW.n_competitive == 1).sum()))
        put("CSUniqueFour", int((AW.n_competitive4 == 1).sum()))
        put("CSMaxRivals", int((AW.n_competitive - 1).max()))
        put("CSMaxRivalsFour", int((AW.n_competitive4 - 1).max()))
        gp = AW[AW.family == "gamma_peak"]
        put("GammaPeakWins", int(len(gp)))
        put("GammaPeakAlone", int((gp.n_competitive == 1).sum()))

    # ---- single-form coverage across fields (analysis_coverage.py) ----
    cv = f"{A}/coverage_summary.json"
    if os.path.exists(cv):
        C = json.load(open(cv))
        th = C["thresholds"]
        put("CovGapTight", th["gap_tight"], ".2f")
        put("CovGapLoose", th["gap_loose"], ".2f")
        put("CovTopForm", tex(C["top_form"]))
        for fam, tag in (("double_power", "DP"), ("gen_hamann", "GH"),
                         ("gamma_peak", "Ham"), ("gunther", "USL"),
                         ("gen_lamb_oseen", "GLO"), ("gen_planck", "GPL"),
                         ("hill_survival", "HS"), ("weibull_survival", "WS"),
                         ("broken_power", "BP"), ("floor_double_power", "FDP")):
            if fam not in C["forms"]:
                continue
            f = C["forms"][fam]
            put(f"Cov{tag}Near", f["near_best"])
            put(f"Cov{tag}Close", f["close"])
            put(f"Cov{tag}CSFour", f["cs4"])
            put(f"Cov{tag}Wins", f["wins"])
            put(f"Cov{tag}Tail", f["median_tail_nrmse"], ".3f")
            put(f"Cov{tag}Class", f["modal_class"])
            put(f"Cov{tag}ClassN", f["modal_class_n"])
        put("CovPairNear", C["broad_pair_near_best"])
        put("CovMinCover", C["min_cover_size"])
        put("CovMinCoverSets", len(C["min_cover_sets"]))
        if C.get("survival_pair_near_best") is not None:
            put("CovSurvPairNear", C["survival_pair_near_best"])
        put("CovBestPairNear", C["best_pair_near_best"])
        put("CovMissClose", len(C["broadA_misses_close"]))
        put("CovMissCloseNonRetro", C["broadA_misses_close_nonretro"])
        put("CovOtherTail", C["best_other_tail_nrmse"], ".3f")
        d = C["disagreement"]
        put("CovBothN", d["n_both"])
        put("CovDiffTwoMedianPct", round(100 * d["median_2x"]))
        put("CovDiffTwoMaxPct", round(100 * d["max_2x"]))
        put("CovOptDiffMedianPct", round(100 * d["median_opt_diff_rel"]))

    # ---- window-result robustness (analysis_window_robustness.py, 8 Nov
    # 2026): capped and censored/uncensored medians, the observable
    # inside/beyond split, paired counts and bootstrap intervals.  A cell
    # with no windows (NaN) gets no macro rather than the string "nan".
    wr = f"{A}/window_robustness.json"
    if os.path.exists(wr):
        for k, (v, fmt) in json.load(open(wr))["macros"].items():
            if v is None or (isinstance(v, float) and v != v):
                continue
            if k.endswith("SignP") and 0 < v < 0.0005:
                # a p value would round to "0.000" (the prose writes
                # "$p = \X$"): one significant digit instead
                m, e = f"{v:.0e}".split("e")
                put(k, f"0.{'0' * (-int(e) - 1)}{m}" if int(e) >= -4
                    else f"{m}\\times10^{{{int(e)}}}")
                continue
            put(k, v, fmt)

    out = f"{ROOT}/paper/nums.tex"
    with open(out, "w") as fh:
        fh.write("% GENERATED by corpus_v2.py — do not edit.  Every number the\n"
                 "% paper prose cites lives here (plan 5.2).\n")
        for k, v in M.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    missing = [k for k, v in M.items() if v == "??"]
    print(f"Wrote {out}  ({len(M)} macros"
          + (f", {len(missing)} UNRESOLVED: {missing}" if missing else "") + ")")
    return M


if __name__ == "__main__":
    main()
    paper_nums()
