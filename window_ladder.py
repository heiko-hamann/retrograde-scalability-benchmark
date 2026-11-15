"""
window_ladder.py — the three illustrated observation windows, and the fitting
behind them.  Shared by paper/fig_window_ladder.py (the paper figure, one
dataset) and plot_window_ladder_per_dataset.py (every dataset, for browsing).

WHY A SECOND WINDOW RULE.  Ladder P (analysis_extrapolation_peak.py) cuts at
x_cut = f * x_peak for f in {0.5, 0.67, 0.83, 1.0, 1.25}: fractions of the
optimum's LOCATION on the x-axis, measured from zero.  That is the right rule
for a statistical ladder — it is defined without reference to how the points
are spaced, so the same f means the same thing on every curve — but it makes
poor panels.  f = 1.0 ends the window exactly at the optimum, which is a
knife-edge condition no practitioner is ever in, and on curves whose x starts
far from zero (x_peak = 4.25 with x_min = 1.02) the low-f windows keep only a
handful of points.

The illustration instead counts POINTS relative to the optimum, so that each
window describes a situation a practitioner can recognise:

    before      the last training point lies strictly below the optimum
                (the optimum has not been observed at all)
    just_past   the optimum plus the first TAIL_A of the measured decline
    well_past   the optimum plus TAIL_B of the measured decline

Selection inside a window is unchanged from the ladder: prepare_xy ->
_fit_train (restarts + scaled polish) -> nested_reseed_window -> AICc under
the K = k + 1 convention, cold, with the same n_train > k + 1 rule.  The
recommendation and its regret come from analysis_regret.decision_from_params,
so a cell here is scored exactly as a ladder cell is.

Three gates (review 8 Sep 2026): a curve enters only if its y is a declared
performance measure (eligible); a window is scored only with MIN_TRAIN or more
training points, so the whole library competes; the summary statistics use
paired_summary, the curves that support all three windows.

Usage:  from window_ladder import window_cuts, fit_window, winners_for
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fit_all import load_dataset, prepare_xy                       # noqa: E402
from functions import FUNCTION_MAP, FUNCTION_REGISTRY              # noqa: E402
from metrics import information_criteria                           # noqa: E402
from analysis_extrapolation import (_fit_train, empirical_optimum, nested_reseed_window,
                                    peak_stratum)                  # noqa: E402
from analysis_regret import (decision_from_params, policy_regret,
                             LATENCY_OFFSET)                      # noqa: E402
from config import (dataset_objective, DATASET_Y_TRANSFORM,
                    MIN_WINDOW_TRAIN)                              # noqa: E402
from functions import canonical_func_name                          # noqa: E402

# Fraction of the measured decline (counted in POINTS past the optimum) that
# each of the two post-peak windows contains.
TAIL_A = 0.15          # "the optimum and a bit more"
TAIL_B = 0.50          # "the optimum and half the decline"
MIN_TEST = 2           # held-out points a window must leave, as in the ladder
# Under the K = k + 1 convention AICc is finite only for n > k + 2, so the
# four-parameter forms need n >= 7.  A shorter window selects among a subset
# of the library (on n = 4 only the straight line competes), which is not the
# benchmark's selection; such windows are not scored (review 8 Sep 2026).
MIN_TRAIN = MIN_WINDOW_TRAIN        # = 7, shared with every ladder (config)

STRATA = ("before", "just_past", "well_past")
STRATUM_TITLE = {
    "before":    "window ends BEFORE the optimum",
    "just_past": "optimum + first {a:.0%} of the decline",
    "well_past": "optimum + {b:.0%} of the decline",
}


def eligible(ds_id: int) -> tuple[bool, str]:
    """Whether a curve can carry a decision regret at all: y must be a
    declared performance measure (config.DATASET_OBJECTIVE; the Ising
    relaxation time is not), and a min-objective curve must have its
    registered inversion so regret is scored on the raw scale, exactly as
    analysis_regret._orientation_ok requires."""
    obj = dataset_objective(ds_id)
    if not obj.get("performance", True):
        return False, f"not a performance measure ({obj.get('perspective', '')})"
    if obj.get("direction") == "min" and (
            ds_id not in DATASET_Y_TRANSFORM or ds_id not in LATENCY_OFFSET):
        return False, "min-objective but no registered inversion"
    return True, ""


def paired_summary(S: pd.DataFrame) -> pd.DataFrame:
    """The rows of the curves that support ALL THREE windows with a finite
    regret, so that the three strata are compared on one set of curves.
    Used by the paper figure and by corpus_v2.py, so they cannot disagree."""
    S = S[S.regret.notna()]
    have = S.groupby("v2_id").stratum.nunique()
    keep = have[have == len(STRATA)].index
    return S[S.v2_id.isin(keep)].copy()


def peak_index(x: np.ndarray, y: np.ndarray) -> int:
    """Index of the LAST point at the optimum's location on the x-sorted
    curve, the location being analysis_extrapolation.empirical_optimum
    (replicates averaged, smallest x attaining the maximum mean; audit
    2026-09-22 C5).  The points after this index are exactly those beyond
    the optimum."""
    x_pk = empirical_optimum(x, y)[0]
    return int(np.searchsorted(np.asarray(x, float), x_pk, side="right") - 1)


def window_cuts(x: np.ndarray, y: np.ndarray) -> dict:
    """The three cuts (as x values) for one curve, or {} where undefined.

    Returns a dict stratum -> x_cut.  A stratum is omitted when the curve
    cannot support it: no points below the optimum, no decline measured, or
    fewer than MIN_TEST points held out.
    """
    x = np.asarray(x, float)
    n = len(x)
    ip = peak_index(x, y)
    x_peak = float(x[ip])
    n_tail = n - 1 - ip
    out: dict[str, float] = {}
    if n_tail < 1:
        return out                       # optimum at the last point: no tail

    def n_train(cut):
        # a window trains on x <= cut; with repeated x values this is not
        # the index of the cut point plus one (audit 2026-09-22 A8)
        return int(np.sum(x <= cut))

    # before: the largest measured x strictly below the optimum, so the
    # window never contains a replicate AT the optimum (v1 ds24 has two)
    below = x[x < x_peak]
    if below.size and n_train(below.max()) >= MIN_TRAIN:
        out["before"] = float(below.max())

    ia = ip + max(1, int(np.ceil(TAIL_A * n_tail)))
    ib = ip + max(2, int(np.ceil(TAIL_B * n_tail)))
    if ib <= ia:                         # keep the two post-peak windows apart
        ib = ia + 1
    seen = set()
    for name, idx in (("just_past", ia), ("well_past", ib)):
        if idx > n - 1:
            continue
        cut = float(x[idx])
        nt = n_train(cut)
        if (cut > x_peak and nt >= MIN_TRAIN and n - nt >= MIN_TEST
                and nt not in seen):     # same points = same window: once
            out[name] = cut
            seen.add(nt)
    return out


def fit_window(ds_id: int, x_cut: float, seed: int = 0) -> pd.DataFrame:
    """Select on the window [x_min, x_cut] the way the ladder selects.

    One row per candidate form that fitted, sorted by training AICc; the first
    row is the in-window winner.  Empty frame if nothing could be fitted.
    """
    x_raw, y_raw = load_dataset(ds_id)
    fits, xy, ctx = {}, {}, {}
    for i, func in enumerate(FUNCTION_REGISTRY):
        xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
        o = np.argsort(xf)
        xf, yf = xf[o], yf[o]
        tr = xf <= x_cut
        # AICc needs n_train > k + 2 with K = k + 1; below that the criterion
        # the paper selects on is undefined and the form cannot compete.
        if int(tr.sum()) <= func.n_params + 1:
            continue
        params, sse = _fit_train(func, xf[tr], yf[tr], ds_id,
                                 np.random.default_rng((seed, ds_id, i)))
        if params is None:
            continue
        fits[func.name] = (np.asarray(params, float), float(sse))
        xy[func.name] = (xf[tr], yf[tr])
        ctx[func.name] = (func, xf, yf, tr)

    if not fits:
        return pd.DataFrame()
    fits, _sources, _viol = nested_reseed_window(fits, xy)

    rows = []
    for name, (params, sse) in fits.items():
        func, xf, yf, tr = ctx[name]
        ic = information_criteria(sse, int(tr.sum()), func.n_params)
        if not np.isfinite(ic["aicc"]):
            continue
        # min-objective curves (ds04, stored as 1200 - latency) are scored on
        # the raw latency scale, as every regret statistic of the paper is
        d = decision_from_params(name, params, np.asarray(xf, float),
                                 np.asarray(yf, float),
                                 latency_offset=LATENCY_OFFSET.get(ds_id))
        # is the forecast defined over the horizon (the held-out x only,
        # never the held-out y)?  The benchmark's declared fallback skips a
        # winner whose forecast is undefined there (_inwindow_table)
        with np.errstate(all="ignore"):
            tail_defined = bool(np.all(np.isfinite(func.func(xf[~tr], *params))))
        rows.append(dict(
            dataset_id=ds_id, x_cut=float(x_cut), func_name=name,
            family=canonical_func_name(name),
            k=func.n_params, n_train=int(tr.sum()), n_test=int((~tr).sum()),
            train_sse=sse, train_aicc=ic["aicc"], tail_defined=tail_defined,
            x_hat_opt=d["x_hat_opt"], status=d["status"], regret=d["regret"],
            x_opt=d["x_opt"], params=str(list(params))))
    if not rows:
        return pd.DataFrame()
    # the benchmark's order: training AICc, exact ties alphabetically
    # (audit 2026-09-22 A8; an unstable sort picked hamann over gamma_peak)
    return (pd.DataFrame(rows)
            .sort_values(["train_aicc", "func_name"], kind="mergesort")
            .reset_index(drop=True))


def observed_best(ds_id: int, x_cut: float, func_name: str) -> tuple:
    """(x, regret) of stopping at the best observed size in the window
    [x_min, x_cut]: the empirical optimum of the training points (replicates
    averaged), scored with analysis_regret.policy_regret on the curve the
    winning form saw.  The same rule as the observed_best baseline of
    analysis_regret, applied to the window-ladder cuts (Fig. 3 d, author
    decision Q-A9, 8 Nov 2026)."""
    x_raw, y_raw = load_dataset(ds_id)
    x, y = prepare_xy(x_raw, y_raw, FUNCTION_MAP[func_name], ds_id)
    o = np.argsort(x, kind="mergesort")
    x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]
    tr = x <= x_cut
    if not tr.any():
        return np.nan, np.nan
    x_ob = empirical_optimum(x[tr], y[tr])[0]
    return x_ob, policy_regret(x_ob, x, y,
                               latency_offset=LATENCY_OFFSET.get(ds_id))


def select_winner(t: pd.DataFrame) -> pd.Series:
    """The in-window winner under the benchmark's declared rule
    (analysis_extrapolation._inwindow_table): the lowest training AICc; if
    that form's forecast is undefined on the horizon, the lowest training
    AICc among forms whose forecast is defined.  `raw_winner` and
    `fallback_used` record what happened."""
    raw = t.iloc[0]
    ok = t[t.tail_defined]
    w = (raw if bool(raw.tail_defined) or ok.empty else ok.iloc[0]).copy()
    w["raw_winner"] = raw.func_name
    w["fallback_used"] = bool(w.func_name != raw.func_name)
    return w


def winners_for(ds_id: int, seed: int = 0):
    """(x, y, x_peak, winners) for one dataset.

    `winners` maps stratum -> the winning row of fit_window, with the fitted
    parameter vector as `params_arr` and the declared `peak_stratum` of the
    training support attached.  Strata the curve cannot support are absent.
    """
    x_raw, y_raw = load_dataset(ds_id)
    o = np.argsort(x_raw)
    x, y = np.asarray(x_raw, float)[o], np.asarray(y_raw, float)[o]
    x_peak = empirical_optimum(x, y)[0]

    winners, tables = {}, []
    ok, _why = eligible(ds_id)
    cuts = window_cuts(x, y) if ok else {}
    for stratum, cut in cuts.items():
        t = fit_window(ds_id, cut, seed=seed)
        if t.empty:
            continue
        t["stratum"] = stratum
        t["peak_stratum"] = peak_stratum(x[x <= cut], x_peak)
        tables.append(t)
        w = select_winner(t)
        w["params_arr"] = np.asarray(eval(w.params), float)  # noqa: S307
        # how many FAMILIES actually competed on this window (a form without
        # a valid fit, or with undefined AICc, drops out); counted in the
        # unit of the paper's 26 (audit 2026-09-22 A9)
        w["n_candidates"] = int(t.family.nunique())
        winners[stratum] = w
    table = (pd.concat(tables, ignore_index=True) if tables
             else pd.DataFrame())
    return x, y, x_peak, winners, table
