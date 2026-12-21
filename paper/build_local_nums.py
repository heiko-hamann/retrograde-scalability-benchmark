#!/usr/bin/env python3.11
"""Generate nums_local.tex and the local SI table rows for the manuscript.

paper/nums.tex (corpus_v2.py) is the source of every result number.  The
values below have no macro there yet (skeleton_sentences.md section 9), so
this script reads them from the code constants and the result files and
writes them as \\Loc... macros.  Nothing is typed by hand, nothing is fitted,
and nothing outside this folder is written.  When corpus_v2.paper_nums
gains these values, delete the macro here and rename it in the text.

    python3.11 paper/build_local_nums.py

Sources (relative to the repository root):
  config.py, functions.py, nesting.py, corpus_shape.py, fit_all.py,
  analysis_extrapolation.py, analysis_extrapolation_peak.py,
  window_ladder.py, analysis_window_robustness.py, analysis_regret.py,
  analysis_semantic_clustering.py, analysis_perturbation.py,
  bootstrap_winners.py                      constants
  results/analysis/window_ladder_summary.csv  largest regret of an inside fit
  results/analysis/regret_winners.csv         peak-relative window endpoints
  sims/studies/c6_fits.csv                  automata: R^2 and reduced chi^2
  sims/nasch*/nasch*_raw.csv                automata: sizes and replicates
  sims/studies/c5_curves.csv                the extended Nagel-Schreckenberg
                                            sweep (study C5, N = 5..1000)
  datasets/{digitized,supplied,generated}/  corpus composition

The script finds the repository root by walking up to config.py, so it runs
from paper/ here and in the public release.
nums_local.tex goes next to the script, tab_chi2_automata.tex into tables/.  In the release the LMAPF curve (v1 id 40) is
withheld; it is counted as "supplied" without its file.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.exists(os.path.join(ROOT, "config.py")):
    if os.path.dirname(ROOT) == ROOT:
        raise SystemExit("repository root (config.py) not found above " + HERE)
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config                                   # noqa: E402
import functions                                # noqa: E402
import nesting                                  # noqa: E402
import corpus_shape                             # noqa: E402
import fit_all                                  # noqa: E402
import analysis_extrapolation as ae             # noqa: E402
import analysis_extrapolation_peak as ap        # noqa: E402
import window_ladder as wl                      # noqa: E402
from scipy.stats import binomtest               # noqa: E402
import analysis_window_robustness as awr        # noqa: E402
import analysis_regret as ar                    # noqa: E402
import analysis_semantic_clustering as sc       # noqa: E402

# v1 ids of the corpus whose file may be absent: the LMAPF curve supplied by
# its authors, withheld from the public release until they permit it
WITHHELD_SUPPLIED = {40}

M: dict[str, str] = {}          # macro name -> TeX value
SRC: dict[str, str] = {}        # macro name -> source note


def put(name, value, src):
    assert name.startswith("Loc") and name.isalpha(), name
    assert name not in M, name
    M[name] = str(value)
    SRC[name] = src


def num(x, nd=None):
    """Plain number: ints without decimals, floats with nd decimals."""
    if nd is None:
        return str(int(x)) if float(x).is_integer() else repr(float(x))
    return f"{float(x):.{nd}f}"


def sci(x):
    e = int(math.floor(math.log10(abs(x))))
    return f"{x / 10 ** e:.1f}\\times10^{{{e}}}"


def words_list(xs):
    xs = [num(x) for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


# ---- corpus composition ---------------------------------------------------
v2 = sorted(config.V2_FROM_V1)                   # v1 ids kept in corpus v2
assert len(v2) == 32, len(v2)
where = {}
for ds in v2:
    for sub in ("digitized", "supplied", "generated"):
        if os.path.exists(os.path.join(ROOT, "datasets", sub, f"{ds}.csv")):
            # Haase et al., Table 5 (v1 id 13), replaced the figure trace.
            where[ds] = "tabulated" if ds == 13 else sub
            break
    else:
        if ds not in WITHHELD_SUPPLIED:
            raise SystemExit(f"dataset {ds} not found")
        where[ds] = "supplied"
comp = pd.Series(where).value_counts()
put("LocCorpusDigitized", comp["digitized"], "figure traces, excluding Haase Table 5 (v1 id 13)")
put("LocCorpusSupplied", comp["supplied"], "datasets/supplied, v2 ids")
put("LocCorpusGenerated", comp["generated"], "datasets/generated, v2 ids")

# ---- library --------------------------------------------------------------
reg = functions.FUNCTION_REGISTRY
names = [r.name for r in reg]
sr = [n for n in names if n in ("sqrt_affine", "double_gompertz")]
# the four forms derived from heterogeneous interference (revision 2026-12)
derived = [n for n in names if n in ("gen_lamb_oseen", "gen_planck",
                                     "hill_survival", "weibull_survival")]
assert len(sr) == 2 and len(derived) == 4 and len(names) == 32
put("LocFormsSR", len(sr), "functions.FUNCTION_REGISTRY (docstrings: symbolic regression)")
put("LocFormsDerived", len(derived), "functions.FUNCTION_REGISTRY (heterogeneous interference)")
put("LocFormsLit", len(names) - len(sr) - len(derived), "functions.FUNCTION_REGISTRY")
put("LocFormsMaxK", max(r.n_params for r in reg), "functions.FUNCTION_REGISTRY")
pairs = nesting.NESTED_EMBED
put("LocNestedPairs", len(pairs), "nesting.NESTED_EMBED")

# ---- symbolic-regression search (Methods, provenance of the two forms) ----
from sr import run_sr as srr                    # noqa: E402
from sr import sr_to_fitfunction as srf         # noqa: E402
put("LocSRCorpus", len(srr.REAL), "sr/run_sr.py REAL")
put("LocSRSim", len(srr.CONTROLS), "sr/run_sr.py CONTROLS")
put("LocSRSeeds", len(srr.SEEDS), "sr/run_sr.py SEEDS")
put("LocSRIter", srr.NITER, "sr/run_sr.py NITER")
put("LocSRSize", srr.MAXSIZE, "sr/run_sr.py MAXSIZE")
put("LocSRMaxK", srf.MAX_PARAMS, "sr/sr_to_fitfunction.py MAX_PARAMS")
# the corpus curve that a symbolic-regression form wins; it must be one of
# the curves the search ran on
_w = pd.read_csv("results/analysis/aicc_winners_v2.csv")
_w = _w[_w.family.isin(sr)]
assert len(_w) == 1 and int(_w.v1_id.iloc[0]) in {v[2] for k, v in srr.TARGETS.items() if k in srr.REAL}
put("LocSRCurve", int(_w.v2_id.iloc[0]), "aicc_winners_v2.csv: curve won by a symbolic-regression form")

# ---- shape ----------------------------------------------------------------
put("LocShapeTail", corpus_shape.N_TAIL, "corpus_shape.N_TAIL")
put("LocRetroThreshold", num(corpus_shape.RETROGRADE_CUT, 2), "corpus_shape.RETROGRADE_CUT")
put("LocMildThreshold", num(corpus_shape.MILD_CUT, 2), "corpus_shape.MILD_CUT")

# ---- fitting ----------------------------------------------------------------
put("LocRestarts", config.N_RESTARTS, "config.N_RESTARTS")
put("LocRestartsWindow", ae.N_RESTARTS_EX, "analysis_extrapolation.N_RESTARTS_EX")
put("LocDETrigger", num(config.DE_TRIGGER_R2, 1), "config.DE_TRIGGER_R2")
put("LocPolishTol", num(fit_all.POLISH_TOL_AICC, 2), "fit_all.POLISH_TOL_AICC")
put("LocArchiveDigits", 17, "curate_fits.py / fit_all.py: 17 significant digits")
put("LocMinTrain", config.MIN_WINDOW_TRAIN, "config.MIN_WINDOW_TRAIN")
put("LocMinTest", ae.MIN_TEST, "analysis_extrapolation.MIN_TEST")

# ---- windows ----------------------------------------------------------------
put("LocCutsPct", words_list([100 * c for c in ae.CUTS]), "analysis_extrapolation.CUTS")
put("LocPeakFactors", words_list(ap.PEAK_FACTORS), "analysis_extrapolation_peak.PEAK_FACTORS")
caps = [f for f in awr.CAP_FACTORS if np.isfinite(f)]
put("LocCapFactors", words_list(caps), "analysis_window_robustness.CAP_FACTORS")
put("LocGrid", ar.N_GRID, "analysis_regret.N_GRID")

# ---- statistics -------------------------------------------------------------
put("LocPerm", f"{sc.N_PERM:,}".replace(",", "{,}"), "analysis_semantic_clustering.N_PERM")
doms = pd.Series({d: g for d, g in sc.DOMAIN.items() if d in v2})
assert len(doms) == 32
put("LocDomainGroups", doms.nunique(), "analysis_semantic_clustering.DOMAIN on v2")
import analysis_perturbation as pe               # noqa: E402
import bootstrap_winners as bw                  # noqa: E402
assert pe.ROBUST_THRESH == 0.80                 # report_numbers.py uses >= 0.8 for the bootstrap too
put("LocStablePct", num(100 * pe.ROBUST_THRESH), "analysis_perturbation.ROBUST_THRESH; report_numbers.py:315")
put("LocBootReps", bw.N_REPS, "bootstrap_winners.N_REPS")
put("LocBootTop", bw.TOP_K, "bootstrap_winners.TOP_K")
put("LocBoot", f"{awr.N_BOOT:,}".replace(",", "{,}"), "analysis_window_robustness.N_BOOT")

# ---- largest regret of a fit that peaks inside its first window ------------
S = pd.read_csv("results/analysis/window_ladder_summary.csv")
paired = S.groupby("v2_id").stratum.nunique()
S = S[S.v2_id.isin(paired[paired == 3].index) & (S.stratum == "before")]
assert len(S) == 17, len(S)   # 18 before the data corrections of Dec 2026
# Results 2.4: compare the tested limits and check which optima are in reach.
_M = {k: v[0] for k, v in json.load(
    open("results/analysis/window_robustness.json"))["macros"].items()}
_caps = [_M[f"RobPBeforeCap{k}Fit"]
         for k in ("One", "OneHalf", "Two", "Three", "Four", "Full")]
assert min(_caps) == _M["RobPBeforeCapTwoFit"], _caps
# The nominal cutoff can fall between measurements. The cap uses the last
# included measurement, just as in analysis_window_robustness.ladder_frame.
pre = pd.read_csv("results/analysis/regret_winners.csv").query(
    "ladder == 'P' and interp == 'linear' and peak_stratum == 'before'")
assert len(pre) == _M["RobPBeforeN"]
assert (pre.largest_tested_x < pre.x_opt).all()
short = pre[2 * pre.largest_tested_x < pre.x_opt]
assert short.cut.eq(0.5).all(), "Results attribute all shortfalls to the half-peak cutoff"
put("LocPeakBeyondDouble", len(short),
    "regret_winners.csv: peak-relative windows before the optimum, 2 x last size < optimum")
assert (_M["RobSBeforeCapTwoCurvesN"] == _M["RobSBeforeCapTwoCurvesFitBetter"]
        == 2), "prose says 'both eligible curves'"
inside = S[S.x_hat_opt <= S.x_cut + awr.TIE_TOL]
assert len(inside) == 3, len(inside)
put("LocInsideMaxRegret", num(inside.regret.max(), 3),
    "window_ladder_summary.csv: before stratum, paired curves, x_hat <= x_cut")
put("LocInsideMaxCurve", int(inside.loc[inside.regret.idxmax(), "v2_id"]),
    "same row, v2 id")

# ---- library of 28 against 32 forms, and where the fixed-fraction windows end
# (paper check 21 Dec 2026, items L4 and L5) --------------------------------
_new = {"gen_lamb_oseen", "gen_planck", "hill_survival", "weibull_survival"}
_iw = pd.read_csv("results/analysis/extrapolation_inwindow.csv")
_xf = pd.read_csv("results/analysis/extrapolation_full.csv").merge(
    _iw[["dataset_id", "cut"]], on=["dataset_id", "cut"])
# the declared selector: lowest training AICc among finite forecasts
_xf = _xf[np.isfinite(_xf.train_aicc) & np.isfinite(_xf.tail_nrmse)]


def _winner_tail(t):
    return (t.sort_values(["train_aicc", "func_name"], kind="mergesort")
            .drop_duplicates(["dataset_id", "cut"])
            .set_index(["dataset_id", "cut"]).tail_nrmse.sort_index())


_t28, _t32 = _winner_tail(_xf[~_xf.func_name.isin(_new)]), _winner_tail(_xf)
assert len(_t28) == len(_t32) == len(_iw)
assert abs(_t32.median() - _iw.tail_nrmse.median()) < 1e-6
_d = (_t32.groupby("dataset_id").median() - _t28.groupby("dataset_id").median())
_lo, _hi = int((_d < -1e-9).sum()), int((_d > 1e-9).sum())
put("LocOldLibTail", num(_t28.median(), 3),
    "extrapolation_full.csv: median tail error of the AICc winner, 28 forms")
put("LocLibCurvesBetter", _lo, "same: curves whose median tail error fell with 32 forms")
put("LocLibCurvesWorse", _hi, "same: curves whose median tail error rose")
put("LocLibCurvesTie", len(_d) - _lo - _hi, "same: curves unchanged")
put("LocLibSignP", f"{binomtest(_lo, _lo + _hi).pvalue:.2f}", "same: exact two-sided sign test")
_past, _bef = _iw[_iw.peak_stratum == "past"], _iw[_iw.peak_stratum == "before"]
assert len(_past) + len(_bef) == len(_iw)
put("LocIWPastN", len(_past), "extrapolation_inwindow.csv: windows ending past the optimum")
put("LocIWPastBeats", int(_past.beats_median.sum()), "same, winner beats the median family")
put("LocIWBeforeN", len(_bef), "extrapolation_inwindow.csv: windows ending before the optimum")
put("LocIWBeforeBeats", int(_bef.beats_median.sum()), "same, winner beats the median family")

# ---- traffic automata -------------------------------------------------------
AUTO = {"toy_nasch_traffic": "sims/nasch/nasch_raw.csv",
        "toy_nasch_vdr": "sims/nasch_vdr/nasch_vdr_raw.csv",
        "toy_nasch_krauss": "sims/nasch_krauss/nasch_krauss_raw.csv"}
reps, sizes, nmax = set(), set(), set()
for path in AUTO.values():
    raw = pd.read_csv(path)
    ncol = "N" if "N" in raw.columns else raw.columns[0]
    per = raw.groupby(ncol).size()
    reps.add(int(per.iloc[0])); assert per.nunique() == 1
    sizes.add(len(per)); nmax.add(int(per.index.max()))
assert len(reps) == len(sizes) == len(nmax) == 1, (reps, sizes, nmax)
# Discussion D.8, "most runs ended either in free flow or in a jam, so the
# fitted mean lies between two groups of runs": at the first size above the
# optimum of the automaton with velocity-dependent randomization, the runs
# split at their largest gap into two groups of at least ten runs each, and
# the mean over all runs lies between the two group means, further than a
# tenth of their distance from either.
_v = pd.read_csv(AUTO["toy_nasch_vdr"])
_m = _v.groupby("N").flow.mean()
_n1 = min(n for n in _m.index if n > _m.idxmax())
_f = np.sort(_v[_v.N == _n1].flow.values)
_k = int(np.diff(_f).argmax())
_lo, _hi = _f[:_k + 1], _f[_k + 1:]
assert min(len(_lo), len(_hi)) >= 10, (len(_lo), len(_hi))
assert 0.1 < (_f.mean() - _lo.mean()) / (_hi.mean() - _lo.mean()) < 0.9
put("LocAutoReps", reps.pop(), "sims/nasch*/…_raw.csv: runs per size")
put("LocAutoSizes", sizes.pop(), "sims/nasch*/…_raw.csv: sizes per automaton")
put("LocAutoNmax", nmax.pop(), "sims/nasch*/…_raw.csv: largest number of cars")
c6 = pd.read_csv("sims/studies/c6_fits.csv")
c6 = c6[c6.dataset.isin(AUTO)]
uw = c6[c6.kind == "unweighted"].sort_values("aicc").drop_duplicates("dataset")
ww = c6[c6.kind == "weighted"].sort_values("aicc").drop_duplicates("dataset")
assert len(uw) == len(ww) == 3
# prose: with weights the USL or the double power law stays best (L6)
assert set(ww.func) == {"gunther", "double_power"}, set(ww.func)
assert set(uw.func) <= _new, set(uw.func)
put("LocAutoRsqLo", num(uw.r2.min(), 3), "c6_fits.csv: R^2 of the unweighted AICc winner, min over 3 automata")
put("LocAutoRsqHi", num(uw.r2.max(), 3), "c6_fits.csv: same, max")
put("LocAutoChiLo", sci(ww.red_chi2.min()), "c6_fits.csv: reduced chi^2 of the weighted winner, min over 3 automata")
put("LocAutoChiHi", sci(ww.red_chi2.max()), "c6_fits.csv: same, max")

# ---- extended Nagel-Schreckenberg sweep (study C5) -------------------------
# The same curve as the video project's nasch_curve.csv (checked equal on all
# 200 points, 15 Nov 2026); read from the repository so no file outside it is
# needed.  The half window is study C5's training range (HALF).
_c5 = pd.read_csv("sims/studies/c5_curves.csv")
_c5 = _c5[_c5.model == "nasch"].sort_values("N")
from sims.studies import c5_full_density as _c5mod   # noqa: E402
assert _c5.N.max() == 1000 and _c5.N.is_unique, (_c5.N.max(), _c5.N.is_unique)
put("LocNaschOpt", num(_c5.N.iloc[int(np.argmax(_c5["mean"].to_numpy()))]),
    "c5_curves.csv: N of the largest measured mean flow (nasch)")
put("LocNaschHalfNmax", num(_c5.N[_c5.N <= _c5mod.HALF].max()),
    "c5_curves.csv: largest N of the half window (c5_full_density.HALF)")
put("LocNaschFullNmax", num(_c5.N.max()), "c5_curves.csv: largest N (nasch)")

# ---- write ------------------------------------------------------------------
out = ["% GENERATED by paper/build_local_nums.py -- do not edit.",
       "% Values without a macro in paper/nums.tex; source after each line."]
for k in M:
    out.append(f"\\newcommand{{\\{k}}}{{{M[k]}}}  % {SRC[k]}")
with open(os.path.join(HERE, "nums_local.tex"), "w") as fh:
    fh.write("\n".join(out) + "\n")

# Supplementary Table S3: the automaton rows only (the LMAPF rows of
# paper/tables/tab_chi2.tex wait for the data-release permission).
label = {"toy_nasch_traffic": "Nagel--Schreckenberg",
         "toy_nasch_vdr": "Velocity-dependent randomization",
         "toy_nasch_krauss": "Krauss"}
# display names of the registry, as in the other supplementary tables
# (tab_master.tex, tab_formulas.tex), so the three tables can be matched
from functions import FUNCTION_MAP as _FMAP          # noqa: E402
disp = {k: v.display_name for k, v in _FMAP.items()}
rows = ["% GENERATED by paper/build_local_nums.py from sims/studies/c6_fits.csv"]
for name in AUTO:
    u = uw[uw.dataset == name].iloc[0]
    w = ww[ww.dataset == name].iloc[0]
    rows.append(f"{label[name]} & {disp.get(u.func, u.func)} & {u.r2:.3f} & "
                f"{disp.get(w.func, w.func)} & ${sci(w.red_chi2)}$ \\\\")
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
with open(os.path.join(HERE, "tables", "tab_chi2_automata.tex"), "w") as fh:
    fh.write("\n".join(rows) + "\n")

# Print copy of the verified bibliography: ../references.bib carries a
# provenance note per entry (verified <date>, <route>, <read depth>), which
# the bibliography style would print.  The copy drops those notes only.
# Not part of the public release: skipped when ../references.bib is absent.
_BIB = os.path.join(HERE, "..", "references.bib")
n_notes = None
if os.path.exists(_BIB):
    import re                                        # noqa: E402
    bib = open(_BIB).read()
    clean, n_notes = re.subn(r"\n[ \t]*note[ \t]*=[ \t]*\{verified[^\n]*\},?[ \t]*(?=\n)", "", bib)
    clean = re.sub(r",(\s*\n\})", r"\1", clean)      # no trailing comma before a closing brace
    assert n_notes == bib.count("{verified") - bib.count("note = {verified <date>"), n_notes
    with open(os.path.join(HERE, "refs_print.bib"), "w") as fh:
        fh.write("% GENERATED by build_local_nums.py from ../references.bib (provenance notes removed) -- do not edit.\n" + clean)

print(f"wrote nums_local.tex ({len(M)} macros), tab_chi2_automata.tex"
      + (f" and refs_print.bib ({n_notes} notes removed)" if n_notes is not None else ""))
for k in M:
    print(f"  {k:22s} {M[k]:28s} {SRC[k]}")
