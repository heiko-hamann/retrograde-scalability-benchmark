"""
analysis_regret_replicates.py — decision regret with INDEPENDENT evaluation
replicates (review 2026-09-05 item 7; re-worked for review 2026-09-05b items
2, 4 and 5).

The corpus regret analysis scores a recommendation against the same measured
points that trained the fit, so once the optimum is inside the training
window the "observed best" policy has zero regret by construction.  The
simulator systems have per-seed data, so selection and evaluation can use
DISJOINT replicates:

  traffic CAs (sims/nasch*/…_raw.csv, 30 replicates per N):
      seeds are split by parity into A (selection) and B (evaluation).  The
      library is fitted on the A-mean curve truncated at the ladder-S cuts
      (0.6/0.7/0.8 of the x-range) and at the ladder-P cuts (f x_peak_A,
      f in 0.5..1.25); the raw AICc winner (with the declared fallback) makes
      its recommendation; regret is scored on the B-mean curve against the
      B optimum, for the fitted winner and for the three operational policies
      (observed_best, largest_tested, fitted_capped) and for the A-curve's
      own full-range argmax (the replicate noise floor of the decision).
  LMAPF (sims/lmapf): the truncation-ladder fits were selected on the 32-seed
      dense means (seeds 0-31).  Two independent evaluations:
      (i)  WINDOW: lmapf_window_raw.csv, the 300-seed campaign on the narrow
           [0.9, 1.3] N* grid.  Its seed ids 0-299 overlap the selection
           campaign, so only seeds >= 32 are used (268 replicates per point,
           disjoint by id).  A recommendation outside the grid is not
           evaluable there; this is a LOCAL-WINDOW regret against the best
           mean inside the grid.
      (ii) FULL GRID: lmapf_eval_raw.csv (sims/lmapf/sweep_eval.py), the
           whole dense grid re-simulated with seeds 100000-100031, a
           namespace no earlier campaign used.  Every recommendation —
           censored ones included — is scored on that curve against ITS OWN
           optimum: FULL-DOMAIN regret, the estimand the corpus analysis
           uses, now on independent outcomes.

Seeds (item 5).  Every optimiser stream is keyed on explicit integer indices
(system, ladder, cut, function) — never on a string hash, which Python salts
per process.

Strata (item 2).  `peak_stratum` (before / at / past) comes from the actual
training support against the selection curve's optimum.

Outputs: results/analysis/regret_replicates.csv, regret_replicates.txt,
         regret_replicates.json
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from config import RESULTS_DIR, RANDOM_SEED
from functions import FUNCTION_REGISTRY
from fit_all import prepare_xy, clean_dataset
from analysis_extrapolation import (_fit_train, train_aicc, MIN_TEST,
                                    MIN_TRAIN_MARGIN, nested_reseed_window,
                                    peak_stratum, PEAK_STRATA, scored_windows,
                                    empirical_optimum)
from analysis_regret import argmax_of_fit, policy_regret, RANKABLE

ANALYSIS = os.path.join(RESULTS_DIR, "analysis")
ROOT = os.path.dirname(os.path.abspath(__file__))
CUTS_S = (0.6, 0.7, 0.8)
CUTS_P = (0.5, 0.67, 0.83, 1.0, 1.25)
LADDER_IDX = {"S": 0, "P": 1}
STREAM_BASE = RANDOM_SEED + 3400
TOYS = {  # name -> (raw csv, toy id used for p0 lookup, system index)
    "toy_nasch_traffic": ("sims/nasch/nasch_raw.csv", 103, 0),
    "toy_nasch_vdr":     ("sims/nasch_vdr/nasch_vdr_raw.csv", 104, 1),
    "toy_nasch_krauss":  ("sims/nasch_krauss/nasch_krauss_raw.csv", 105, 2),
}
LMAPF_WINDOW_MIN_SEED = 32        # dense selection campaign used seeds 0-31
POLICIES = ("regret_fitted", "regret_observed_best", "regret_largest_tested",
            "regret_fitted_capped", "regret_noise_floor")


def _split_means(raw: pd.DataFrame, xcol, repcol, ycol, min_rep=None):
    r = raw if min_rep is None else raw[raw[repcol] >= min_rep]
    a = r[r[repcol] % 2 == 0].groupby(xcol)[ycol].mean()
    b = r[r[repcol] % 2 == 1].groupby(xcol)[ycol].mean()
    x = np.array(sorted(set(a.index) & set(b.index)), float)
    return x, a.loc[x].to_numpy(float), b.loc[x].to_numpy(float)


def _select_and_recommend(x, y, tr, ds_id, stream_key):
    """Fit the library on (x[tr], y[tr]); return the winner's recommendation.

    stream_key: (system_idx, ladder_idx, cut_idx) — explicit integers, so the
    restart stream of every (system, ladder, cut, function) cell is the same
    in every process (review 2026-09-05b item 5).
    """
    x_tr, y_tr = x[tr], y[tr]
    x_hi = float(x.max())
    fits, xy, keep = {}, {}, {}
    for func_idx, func in enumerate(FUNCTION_REGISTRY):
        xf, yf = prepare_xy(x_tr, y_tr, func, ds_id)
        if len(xf) <= func.n_params + MIN_TRAIN_MARGIN:
            continue
        rng = np.random.default_rng([STREAM_BASE, *stream_key, func_idx])
        p, sse = _fit_train(func, xf, yf, ds_id, rng)
        if p is None:
            continue
        fits[func.name] = (np.asarray(p, float), float(sse))
        xy[func.name] = (xf, yf)
        keep[func.name] = func
    # same three-stage protocol as the ladders (review 2026-09-05b item 1)
    fits, sources, _viol = nested_reseed_window(fits, xy)
    cands = []
    for name, func in keep.items():
        p, sse = fits[name]
        aicc = train_aicc(sse, len(xy[name][0]), func.n_params)
        if not np.isfinite(aicc):
            continue
        with np.errstate(all="ignore"):
            tail = func.func(x[~tr], *p)
        cands.append((aicc, name, p, bool(np.all(np.isfinite(tail)))))
    if len(cands) < 3:
        return None
    cands.sort(key=lambda c: (c[0], c[1]))
    raw = cands[0]
    fin = [c for c in cands if c[3]]
    if not fin:
        return None
    win = raw if raw[3] else fin[0]
    a = argmax_of_fit(win[1], win[2], float(x.min()), x_hi,
                      float(y.max() - y.min()) or 1.0)
    return {"winner": win[1], "raw_winner": raw[1], "fallback_used": not raw[3],
            "seed_source": sources.get(win[1], "restart"),
            "x_hat": a["x_hat_opt"], "status": a["status"],
            "n_nested_reseeded": len(sources)}


def run_toy(name, path, ds_id, sys_idx, rows):
    raw = pd.read_csv(path)
    raw.columns = raw.columns.str.strip()
    xcol = next(c for c in raw.columns if c.lower() in ("n", "x", "num", "density"))
    repcol = next(c for c in raw.columns if "rep" in c.lower() or "seed" in c.lower())
    ycol = "flow" if "flow" in raw.columns else \
        [c for c in raw.select_dtypes("number").columns if c not in (xcol, repcol)][-1]
    if "init" in raw.columns:
        # VDR was run from several initial conditions; use the one whose mean
        # curve is the registered toy (datasets/generated/toy_nasch_vdr.csv)
        toy = pd.read_csv(os.path.join(ROOT, "datasets", "generated", f"{name}.csv"))
        toy.columns = toy.columns.str.strip()
        best, best_err = None, np.inf
        for init, g in raw.groupby("init"):
            m = g.groupby(xcol)[ycol].mean()
            common = sorted(set(m.index) & set(toy.x))
            if not common:
                continue
            err = float(np.mean(np.abs(m.loc[common].to_numpy()
                                       - toy.set_index("x").y.loc[common].to_numpy())))
            if err < best_err:
                best, best_err = init, err
        raw = raw[raw["init"] == best]
        print(f"  using init={best!r} (mean abs deviation from the toy curve {best_err:.3g})")
    x, ya, yb = _split_means(raw, xcol, repcol, ycol)
    x, ya = clean_dataset(x, ya, ds_id=ds_id)
    yb = yb[-len(x):] if len(yb) != len(x) else yb
    x_opt_a = empirical_optimum(x, ya)[0]
    noise_floor = policy_regret(x_opt_a, x, yb)        # A's own optimum scored on B
    plan = [("S", i, c, x.min() + c * (x.max() - x.min())) for i, c in enumerate(CUTS_S)]
    plan += [("P", i, f, f * x_opt_a) for i, f in enumerate(CUTS_P)]
    # the ladders' window gate (audit 2026-09-22): MIN_WINDOW_TRAIN points and
    # no duplicate windows, applied per ladder
    keep = set()
    for lad in ("S", "P"):
        sub_plan = [(k, p[3]) for k, p in enumerate(plan) if p[0] == lad]
        keep |= {k for k, _thr, _n in scored_windows(x, sub_plan, verbose=False)}
    for k, (ladder, cut_idx, cut, thr) in enumerate(plan):
        tr = x <= thr
        if k not in keep or (~tr).sum() < MIN_TEST:
            continue
        rec = _select_and_recommend(x, ya, tr, ds_id,
                                    (sys_idx, LADDER_IDX[ladder], cut_idx))
        if rec is None:
            continue
        x_tr, ya_tr = x[tr], ya[tr]
        x_ob, x_lt = empirical_optimum(x_tr, ya_tr)[0], float(x_tr[-1])
        x_cap = (min(rec["x_hat"], x_lt) if rec["status"] in RANKABLE
                 and np.isfinite(rec["x_hat"]) else np.nan)
        rows.append({
            "system": name, "ladder": ladder, "cut": cut,
            "evaluation": "replicate_half_B", "regret_kind": "full_domain",
            "n_train": int(tr.sum()), "x_train_max": x_lt,
            "peak_in_training": bool(np.max(ya_tr) >= np.max(ya)),
            "peak_stratum": peak_stratum(x_tr, x_opt_a),
            "winner": rec["winner"], "raw_winner": rec["raw_winner"],
            "fallback_used": rec["fallback_used"], "seed_source": rec["seed_source"],
            "winner_status": rec["status"],
            "x_hat": rec["x_hat"], "x_opt_A": x_opt_a,
            "x_opt_B": float(x[int(np.argmax(yb))]),
            "regret_fitted": (policy_regret(rec["x_hat"], x, yb)
                              if rec["status"] in RANKABLE else np.nan),
            "regret_observed_best": policy_regret(x_ob, x, yb),
            "regret_largest_tested": policy_regret(x_lt, x, yb),
            "regret_fitted_capped": policy_regret(x_cap, x, yb),
            "regret_noise_floor": noise_floor,
            "evaluable": True,
        })
        print(f"  {name:20s} {ladder} {cut:<5} {rows[-1]['peak_stratum']:6s} "
              f"{rec['winner']:14s} x_hat={rec['x_hat']:8.3g}"
              f"  fitted {rows[-1]['regret_fitted']:.3f}  obs-best "
              f"{rows[-1]['regret_observed_best']:.3f}  floor {noise_floor:.3f}")


def _lmapf_rows(win, curves, rows, evaluation, kind, full_domain):
    """Score every LMAPF ladder recommendation on an independent curve.

    curves: map -> (x, y_eval).  full_domain=True scores against the
    independent curve's own optimum over its whole grid; False restricts to
    the grid's range (local-window regret against the best mean inside it).
    """
    for m, (x, y_ev) in curves.items():
        lo, hi = float(x.min()), float(x.max())
        for _, r in win[win.key == m].iterrows():
            def score(xr):
                if xr is None or not np.isfinite(xr) or xr < lo or xr > hi:
                    return np.nan
                return policy_regret(xr, x, y_ev)
            rows.append({
                "system": f"lmapf:{m}", "ladder": "LMAPF", "cut": float(r.cut),
                "evaluation": evaluation, "regret_kind": kind,
                "n_train": int(r.n_train),
                "x_train_max": float(r.cut),
                "peak_in_training": bool(r.peak_in_training),
                "peak_stratum": str(r.peak_stratum),
                "winner": r.inwindow_winner, "raw_winner": r.get("raw_winner", ""),
                "fallback_used": bool(r.get("fallback_used", False)),
                "seed_source": "", "winner_status": r.winner_status,
                "x_hat": r.winner_x_hat_opt, "x_opt_A": r.x_opt,
                "x_opt_B": float(x[int(np.argmax(y_ev))]),
                "regret_fitted": (score(r.winner_x_hat_opt)
                                  if r.winner_status in RANKABLE else np.nan),
                "regret_observed_best": score(r.get("observed_best_x")),
                "regret_largest_tested": score(r.get("largest_tested_x")),
                "regret_fitted_capped": score(r.get("fitted_capped_x")),
                "regret_noise_floor": score(r.x_opt),
                "evaluable": bool(np.isfinite(score(r.winner_x_hat_opt))
                                  and r.winner_status in RANKABLE),
            })


def run_lmapf(rows):
    rw = os.path.join(ANALYSIS, "regret_winners.csv")
    if not os.path.exists(rw):
        print("  LMAPF: regret_winners.csv missing, skipped")
        return
    win = pd.read_csv(rw)
    win = win[(win.ladder == "LMAPF") & (win.interp == "linear")]
    if "peak_stratum" not in win.columns:
        raise SystemExit("regret_winners.csv has no peak_stratum — re-run analysis_regret.py")

    # (i) narrow window, seeds >= 32 only (disjoint by id from the selection
    #     campaign's 0-31); local-window regret
    wr = os.path.join(ROOT, "sims", "lmapf", "lmapf_window_raw.csv")
    if os.path.exists(wr):
        raw = pd.read_csv(wr)
        raw["throughput_full"] = raw["throughput_full"].astype(str).str.replace(
            r"np\.float64\((.*)\)", r"\1", regex=True).astype(float)
        raw = raw[raw.seed >= LMAPF_WINDOW_MIN_SEED]
        curves = {}
        for m, g in raw.groupby("map"):
            mean = g.groupby("num_robots")["throughput_full"].mean()
            curves[m] = (mean.index.to_numpy(float), mean.to_numpy(float))
        n_seeds = int(raw.seed.nunique())
        print(f"  LMAPF window campaign: seeds >= {LMAPF_WINDOW_MIN_SEED} "
              f"({n_seeds} per point), {len(curves)} maps")
        _lmapf_rows(win, curves, rows, f"lmapf_window_seeds_ge{LMAPF_WINDOW_MIN_SEED}",
                    "local_window", full_domain=False)
    else:
        print("  LMAPF window campaign missing, skipped")

    # (ii) full dense grid, independent seed namespace; full-domain regret
    er = os.path.join(ROOT, "sims", "lmapf", "lmapf_eval_raw.csv")
    if os.path.exists(er):
        raw = pd.read_csv(er)
        raw["throughput_full"] = raw["throughput_full"].astype(str).str.replace(
            r"np\.float64\((.*)\)", r"\1", regex=True).astype(float)
        curves = {}
        for m, g in raw.groupby("map"):
            mean = g.groupby("num_robots")["throughput_full"].mean()
            curves[m] = (mean.index.to_numpy(float), mean.to_numpy(float))
        print(f"  LMAPF full-grid campaign: seeds {int(raw.seed.min())}-"
              f"{int(raw.seed.max())} ({int(raw.seed.nunique())} per point), "
              f"{len(curves)} maps, {raw.groupby('map').num_robots.nunique().to_dict()} points")
        _lmapf_rows(win, curves, rows, "lmapf_fullgrid_independent",
                    "full_domain", full_domain=True)
    else:
        print("  LMAPF full-grid campaign (lmapf_eval_raw.csv) missing, skipped")


def _summarise(g: pd.DataFrame, L: list, label: str) -> dict:
    """Medians per policy with coverage, plus the PAIRED comparison on the
    common cohort where both the fitted winner and observed-best are
    evaluable, and per-system summaries (equal system weight)."""
    L.append(f"{label}: n = {len(g)} windows, {g.system.nunique()} systems")
    rec = {"n": int(len(g)), "n_systems": int(g.system.nunique())}
    for p in POLICIES:
        v = g[p].dropna()
        rec[p] = {"n": int(len(v)), "coverage": float(len(v) / max(len(g), 1))}
        if len(v):
            rec[p].update({"median": float(v.median()), "p90": float(v.quantile(0.9))})
            L.append(f"    {p:24s} median {v.median():.3f}   p90 {v.quantile(0.9):.3f}"
                     f"   (evaluable {len(v)}/{len(g)})")
    ff = g.dropna(subset=["regret_fitted", "regret_observed_best"])
    if len(ff):
        d = ff.regret_fitted - ff.regret_observed_best
        per_sys = d.groupby(ff.system).mean()
        rec["paired"] = {
            "n": int(len(ff)), "n_systems": int(ff.system.nunique()),
            "median_fitted": float(ff.regret_fitted.median()),
            "median_observed_best": float(ff.regret_observed_best.median()),
            "median_diff": float(d.median()),
            "fitted_better": int((d < -1e-12).sum()),
            "observed_best_better": int((d > 1e-12).sum()),
            "per_system_median_diff": float(per_sys.median()),
            "per_system_fitted_better": int((per_sys < -1e-12).sum()),
            "per_system_observed_best_better": int((per_sys > 1e-12).sum()),
        }
        rec["fitted_better_than_observed_best"] = rec["paired"]["fitted_better"]
        rec["observed_best_better_than_fitted"] = rec["paired"]["observed_best_better"]
        L.append(f"    PAIRED cohort (both evaluable) n={len(ff)}: fitted "
                 f"{ff.regret_fitted.median():.3f} vs observed-best "
                 f"{ff.regret_observed_best.median():.3f}; fitted better on "
                 f"{rec['paired']['fitted_better']}, observed-best better on "
                 f"{rec['paired']['observed_best_better']}; per-system median "
                 f"diff {per_sys.median():+.3f} (fitted better in "
                 f"{rec['paired']['per_system_fitted_better']}/{len(per_sys)} systems)")
    # per system
    rec["per_system"] = {}
    for sys_name, gs in g.groupby("system"):
        rs = {"n": int(len(gs))}
        for p in ("regret_fitted", "regret_observed_best"):
            v = gs[p].dropna()
            rs[p] = {"n": int(len(v)), "median": (float(v.median()) if len(v) else None)}
        rec["per_system"][sys_name] = rs
        L.append(f"      {sys_name:28s} n={len(gs):>2d}  fitted "
                 + (f"{gs.regret_fitted.median():.3f}" if gs.regret_fitted.notna().any() else "  —  ")
                 + f" ({int(gs.regret_fitted.notna().sum())})  obs-best "
                 + (f"{gs.regret_observed_best.median():.3f}" if gs.regret_observed_best.notna().any() else "  —  ")
                 + f" ({int(gs.regret_observed_best.notna().sum())})")
    L.append("")
    return rec


def main():
    os.makedirs(ANALYSIS, exist_ok=True)
    rows = []
    for name, (rel, ds_id, sys_idx) in TOYS.items():
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            print(f"\n{name}")
            run_toy(name, path, ds_id, sys_idx, rows)
    print("\nLMAPF")
    run_lmapf(rows)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ANALYSIS, "regret_replicates.csv"), index=False,
              float_format="%.6g")

    L = ["Decision regret with independent evaluation replicates", "=" * 66,
         "  traffic CAs: selection on replicate half A, evaluation on half B;",
         "  LMAPF: selection on the 32-seed dense means (seeds 0-31);",
         f"  window evaluation on seeds >= {LMAPF_WINDOW_MIN_SEED} of the narrow",
         "  300-seed campaign (LOCAL-WINDOW regret), full-grid evaluation on the",
         "  independent seeds 100000+ campaign (FULL-DOMAIN regret).",
         "  regret = 1 - P_eval(x_rec) / max P_eval.  Strata from the training",
         "  support: before / at / past the selection curve's optimum.",
         f"  optimiser streams keyed on (base={STREAM_BASE}, system, ladder, cut, function).",
         ""]
    SUM = {"stream_key": "default_rng([RANDOM_SEED + 3400, system_idx, ladder_idx, "
                         "cut_idx, func_idx])",
           "lmapf_window_min_seed": LMAPF_WINDOW_MIN_SEED}
    T = df[df.ladder != "LMAPF"]
    groups = [("traffic CAs, ladder S", T[T.ladder == "S"])]
    groups += [(f"traffic CAs, ladder P {st}-peak",
                T[(T.ladder == "P") & (T.peak_stratum == st)]) for st in PEAK_STRATA]
    for ev, lab in ((f"lmapf_window_seeds_ge{LMAPF_WINDOW_MIN_SEED}",
                     "LMAPF window (local-window regret)"),
                    ("lmapf_fullgrid_independent",
                     "LMAPF full grid (full-domain regret)")):
        M = df[(df.ladder == "LMAPF") & (df.evaluation == ev)]
        if not len(M):
            continue
        groups.append((f"{lab}, all cells", M))
        groups += [(f"{lab}, {st}-peak", M[M.peak_stratum == st]) for st in PEAK_STRATA]
    for grp, g in groups:
        if not len(g):
            continue
        SUM[grp] = _summarise(g, L, grp)
    for ev in df[df.ladder == "LMAPF"].evaluation.unique():
        lm = df[(df.ladder == "LMAPF") & (df.evaluation == ev)]
        L.append(f"LMAPF cells whose fitted recommendation is evaluable under "
                 f"{ev}: {int(lm.evaluable.sum())}/{len(lm)}")
        SUM[f"lmapf_evaluable:{ev}"] = {"n": int(lm.evaluable.sum()), "of": int(len(lm))}
    if len(T):
        SUM["traffic_nested_reseeded_winners"] = int(
            T.seed_source.astype(str).str.startswith("nested").sum())
    txt = "\n".join(L)
    with open(os.path.join(ANALYSIS, "regret_replicates.txt"), "w") as fh:
        fh.write(txt + "\n")
    with open(os.path.join(ANALYSIS, "regret_replicates.json"), "w") as fh:
        json.dump(SUM, fh, indent=2, default=float)
    print("\n" + txt)


if __name__ == "__main__":
    main()
