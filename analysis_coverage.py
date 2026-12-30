"""
analysis_coverage.py — how far does ONE functional form reach across fields?

The paper's R1 counts AICc *wins* (15 of 26 families win at least once).  This
producer asks the complementary question the single-law tradition asked
(Hamann 2013's swarm-performance form, Gunther's Universal Scalability Law):
on how many of the 32 benchmark curves does a given family describe the data
almost as well as the best family in the library?  It then checks whether two
forms that both describe a curve also agree beyond the measured range.

Everything is read from stored tables; nothing is refitted.

Inputs
    results/analysis/aicc_full_table.csv       (analysis_aicc.py)
    results/analysis/fit_classes.csv           (asymptotics.py)
    results/analysis/extrapolation_by_function.csv (analysis_extrapolation.py)
    results/analysis/corpus_shape.csv          (corpus_shape.py)
    results/archive/best_ever_params.json      (archive, for the tail check)
    datasets via fit_all.load_dataset

Outputs
    results/analysis/coverage_by_family.csv    one row per family
    results/analysis/coverage_gaps.csv         dataset x family: R2 gap, dAICc
    results/analysis/coverage_disagreement.csv per curve both broad forms describe
    results/analysis/coverage_summary.json     numbers for corpus_v2.paper_nums

Definitions (all by FAMILY: hamann->gamma_peak, amdahl->mm merged)
    R2 gap      best family R2 on the curve minus this family's R2
    near-best   R2 gap <= GAP_TIGHT (0.02); "close" = R2 gap <= GAP_LOOSE (0.05)
    cover       smallest set of families such that every curve has a
                near-best member (exhaustive search up to MAX_COVER)
    disagreement  |f_A(m x_max) - f_B(m x_max)| / max|y_obs|, for the two
                broad forms A, B on curves where both are near-best, at
                m = 1.5, 2, 5; plus |x*_A - x*_B| / x*_obs for the in-window
                optimum (x* = argmax of the fit on a dense in-window grid)

Run with:  python3.11 analysis_coverage.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

from config import RESULTS_DIR, CORPUS_V2_IDS, V2_FROM_V1
from fit_all import load_dataset, prepare_xy
from analysis_extrapolation import empirical_optimum
from functions import FUNCTION_REGISTRY, canonical_func_name

A = os.path.join(RESULTS_DIR, "analysis")
ARCHIVE = os.path.join(RESULTS_DIR, "archive", "best_ever_params.json")
FUNCS = {f.name: f for f in FUNCTION_REGISTRY}

GAP_TIGHT = 0.02
GAP_LOOSE = 0.05
DAICC_CS = 4.0          # competitive set, as Fig. 2b's second series
DAICC_WEAK = 10.0       # "not strongly rejected" (Burnham & Anderson)
MAX_COVER = 5
MULTIPLES = (1.5, 2.0, 5.0)

# Forms the prose names.  Canonical family names (functions.MERGED_ALIASES).
BROAD_A = "double_power"     # a x^b / (1 + (x/K)^c)
BROAD_B = "gen_hamann"       # a x^b exp(c x^d)
HAMANN2013 = "gamma_peak"    # a x^b exp(-c x)  (== hamann, Hamann 2013)
USL = "gunther"              # Gunther's Universal Scalability Law
# the four forms from heterogeneous interference (revision 2026-12)
GLO, GPL = "gen_lamb_oseen", "gen_planck"
HSURV, WSURV = "hill_survival", "weibull_survival"
# the two forms suggested by EqFind (29 Dec 2026)
BROKEN, FLOORDP = "broken_power", "floor_double_power"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gap_table():
    full = pd.read_csv(f"{A}/aicc_full_table.csv")
    full = full[full.dataset_id.isin(CORPUS_V2_IDS)].copy()
    full["family"] = full.func_name.map(canonical_func_name)
    g = (full.groupby(["dataset_id", "family"])
             .agg(r2=("r2", "max"), daicc=("delta_aicc", "min"),
                  k=("n_params", "min"))
             .reset_index())
    # the family member that fits best (its realised class is reported)
    top = full.loc[full.groupby(["dataset_id", "family"]).r2.idxmax(),
                   ["dataset_id", "family", "func_name"]]
    g = g.merge(top.rename(columns={"func_name": "best_member"}),
                on=["dataset_id", "family"])
    best = g.groupby("dataset_id").r2.transform("max")
    g["r2_gap"] = best - g.r2
    g["v2_id"] = g.dataset_id.map(V2_FROM_V1)
    n_ds = g.dataset_id.nunique()
    if n_ds != len(CORPUS_V2_IDS):
        sys.exit(f"aicc_full_table covers {n_ds} of {len(CORPUS_V2_IDS)} v2 curves")
    return g


def min_cover(g, thr):
    """Smallest family sets whose near-best curves cover the corpus."""
    S = {f: frozenset(d.dataset_id[d.r2_gap <= thr]) for f, d in g.groupby("family")}
    allds = frozenset(g.dataset_id)
    for r in range(1, MAX_COVER + 1):
        sols = [c for c in itertools.combinations(sorted(S), r)
                if frozenset().union(*(S[f] for f in c)) == allds]
        if sols:
            return r, sols
    return None, []


def best_k(g, thr, k):
    S = {f: set(d.dataset_id[d.r2_gap <= thr]) for f, d in g.groupby("family")}
    combo = max(itertools.combinations(sorted(S), k),
                key=lambda c: (len(set().union(*(S[f] for f in c))), c))
    return list(combo), len(set().union(*(S[f] for f in combo)))


def by_family(g):
    fc = pd.read_csv(f"{A}/fit_classes.csv")
    fc = fc[fc.dataset_id.isin(CORPUS_V2_IDS)].copy()
    # one realised class per (curve, family): the member with the higher R2
    fc = fc.merge(g[["dataset_id", "best_member"]],
                  left_on=["dataset_id", "func_name"],
                  right_on=["dataset_id", "best_member"])
    ef = pd.read_csv(f"{A}/extrapolation_by_function.csv")
    ef["family"] = ef.func_name.map(canonical_func_name)
    tail = ef.groupby("family").median_tail_nrmse.min()
    rows = []
    for fam, d in g.groupby("family"):
        cls = fc[fc.func_name.map(canonical_func_name) == fam]
        counts = cls.realised.value_counts().to_dict()
        rows.append(dict(
            family=fam, k=int(d.k.iloc[0]), n_curves=len(d),
            n_wins=int((d.daicc == 0).sum()),
            n_near_best=int((d.r2_gap <= GAP_TIGHT).sum()),
            n_close=int((d.r2_gap <= GAP_LOOSE).sum()),
            n_cs4=int((d.daicc < DAICC_CS).sum()),
            n_daicc10=int((d.daicc < DAICC_WEAK).sum()),
            median_r2=float(d.r2.median()),
            median_r2_gap=float(d.r2_gap.median()),
            realised_classes=json.dumps(counts, sort_keys=True),
            median_tail_nrmse=float(tail.get(fam, np.nan)),
        ))
    out = pd.DataFrame(rows).sort_values(["n_near_best", "n_close", "family"],
                                         ascending=[False, False, True])
    return out, fc


def _eval(name, params, x):
    with np.errstate(all="ignore"):
        return np.asarray(FUNCS[name].func(np.asarray(x, float), **params), float)


def disagreement(g):
    P = json.load(open(ARCHIVE))
    G = g.pivot(index="dataset_id", columns="family", values="r2_gap")
    both = G.index[(G[BROAD_A] <= GAP_TIGHT) & (G[BROAD_B] <= GAP_TIGHT)]
    rows = []
    for ds in both:
        lab = f"ds{int(ds):02d}"
        fA, fB = FUNCS[BROAD_A], FUNCS[BROAD_B]
        xr, yr = load_dataset(int(ds))
        x, y = prepare_xy(xr, yr, fA, int(ds))
        pA, pB = P[lab][BROAD_A]["params"], P[lab][BROAD_B]["params"]
        xmax, scale = float(np.max(x)), float(np.max(np.abs(y)))
        grid = np.linspace(float(np.min(x)), xmax, 2000)
        yA, yB = _eval(BROAD_A, pA, grid), _eval(BROAD_B, pB, grid)
        x_obs = empirical_optimum(x, y)[0]
        row = dict(dataset_id=int(ds), v2_id=int(V2_FROM_V1[int(ds)]),
                   x_max=xmax, y_scale=scale,
                   x_opt_obs=x_obs,
                   x_opt_A=float(grid[np.nanargmax(yA)]),
                   x_opt_B=float(grid[np.nanargmax(yB)]))
        row["opt_diff_rel"] = abs(row["x_opt_A"] - row["x_opt_B"]) / x_obs
        for m in MULTIPLES:
            a = _eval(BROAD_A, pA, [m * xmax])[0]
            b = _eval(BROAD_B, pB, [m * xmax])[0]
            row[f"diff_{m:g}x"] = abs(a - b) / scale
        rows.append(row)
    return pd.DataFrame(rows).sort_values("v2_id")


def main():
    g = gap_table()
    fam, fc = by_family(g)
    dis = disagreement(g)
    shape = pd.read_csv(f"{A}/corpus_shape.csv").set_index("dataset_id")

    g.sort_values(["v2_id", "family"]).to_csv(f"{A}/coverage_gaps.csv",
                                              index=False, float_format="%.6g")
    fam.to_csv(f"{A}/coverage_by_family.csv", index=False, float_format="%.6g")
    dis.to_csv(f"{A}/coverage_disagreement.csv", index=False, float_format="%.6g")

    F = fam.set_index("family")
    G = g.pivot(index="dataset_id", columns="family", values="r2_gap")
    cover_n, cover_sets = min_cover(g, GAP_TIGHT)
    pair, pair_n = best_k(g, GAP_TIGHT, 2)
    top = fam.iloc[0]

    def form(f):
        r = F.loc[f]
        cls = json.loads(r.realised_classes)
        return dict(k=int(r.k), near_best=int(r.n_near_best), close=int(r.n_close),
                    cs4=int(r.n_cs4), daicc10=int(r.n_daicc10), wins=int(r.n_wins),
                    median_tail_nrmse=float(r.median_tail_nrmse),
                    realised_classes=cls,
                    modal_class=max(cls, key=cls.get) if cls else None,
                    modal_class_n=max(cls.values()) if cls else None)

    missA = G.index[G[BROAD_A] > GAP_LOOSE]
    others_tail = F.drop([BROAD_A, BROAD_B]).median_tail_nrmse.dropna()
    S = dict(
        source_md5={"aicc_full_table.csv": md5(f"{A}/aicc_full_table.csv"),
                    "fit_classes.csv": md5(f"{A}/fit_classes.csv"),
                    "best_ever_params.json": md5(ARCHIVE)},
        thresholds=dict(gap_tight=GAP_TIGHT, gap_loose=GAP_LOOSE,
                        daicc_cs=DAICC_CS, daicc_weak=DAICC_WEAK),
        n_curves=int(g.dataset_id.nunique()),
        n_families=int(g.family.nunique()),
        top_form=str(top.family), top_form_near_best=int(top.n_near_best),
        forms={f: form(f) for f in (BROAD_A, BROAD_B, HAMANN2013, USL,
                                    GLO, GPL, HSURV, WSURV,
                                    BROKEN, FLOORDP) if f in F.index},
        survival_pair_near_best=(int(((G[HSURV] <= GAP_TIGHT)
                                      | (G[WSURV] <= GAP_TIGHT)).sum())
                                 if HSURV in G and WSURV in G else None),
        broad_pair=[BROAD_A, BROAD_B],
        broad_pair_near_best=int(((G[BROAD_A] <= GAP_TIGHT)
                                  | (G[BROAD_B] <= GAP_TIGHT)).sum()),
        best_pair=pair, best_pair_near_best=pair_n,
        min_cover_size=cover_n,
        min_cover_sets=[list(c) for c in cover_sets],
        broadA_misses_close=[int(V2_FROM_V1[int(d)]) for d in missA],
        broadA_misses_close_nonretro=int(sum(
            shape.loc[int(d), "shape_name"] != "retrograde" for d in missA)),
        best_other_tail_family=str(others_tail.idxmin()),
        best_other_tail_nrmse=float(others_tail.min()),
        disagreement=dict(
            n_both=int(len(dis)),
            **{f"median_{m:g}x": float(dis[f"diff_{m:g}x"].median()) for m in MULTIPLES},
            **{f"max_{m:g}x": float(dis[f"diff_{m:g}x"].max()) for m in MULTIPLES},
            median_opt_diff_rel=float(dis.opt_diff_rel.median()),
            max_opt_diff_rel=float(dis.opt_diff_rel.max()),
        ),
    )
    with open(f"{A}/coverage_summary.json", "w") as fh:
        json.dump(S, fh, indent=2)

    pd.set_option("display.width", 200)
    print(fam[["family", "k", "n_wins", "n_near_best", "n_close", "n_cs4",
               "n_daicc10", "median_tail_nrmse", "realised_classes"]]
          .head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\ntop single form: {S['top_form']} near-best on "
          f"{S['top_form_near_best']}/{S['n_curves']}")
    print(f"{BROAD_A}+{BROAD_B}: near-best on {S['broad_pair_near_best']}/{S['n_curves']}"
          f"; best pair {pair} -> {pair_n}")
    print(f"min cover at R2 gap <= {GAP_TIGHT}: {cover_n} families, {cover_sets[:3]}")
    print(f"{BROAD_A} misses at gap > {GAP_LOOSE}: v2 {S['broadA_misses_close']} "
          f"({S['broadA_misses_close_nonretro']} non-retrograde)")
    d = S["disagreement"]
    print(f"both near-best on {d['n_both']} curves: |A-B| at 2x x_max median "
          f"{d['median_2x']:.3f}, max {d['max_2x']:.3f} (of max|y|); in-window "
          f"optimum differs by median {d['median_opt_diff_rel']:.3f} of x*_obs")
    print(f"Wrote {A}/coverage_{{by_family,gaps,disagreement}}.csv + coverage_summary.json")


if __name__ == "__main__":
    main()
