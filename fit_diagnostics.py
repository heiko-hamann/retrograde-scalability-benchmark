"""
fit_diagnostics.py — convergence diagnostics of the archived full-curve fits
(review 2026-09-05 item 14): "returned a finite prediction" is not
"converged".

Per converged archive fit of the v2 corpus:
  n_pinned      parameters ON a finite registry bound (config.n_pinned_params)
  jac_cond      condition number of the column-scaled Jacobian d f(x_i)/d p_j
                at the stored parameters (central differences); large values
                mean the parameters are poorly identified jointly
  grad_rel      |J^T r| / (|J| |r|): relative gradient of the SSE at the
                stored vector; ~0 at an interior optimum
  nested_ok     for nesting pairs (complex ⊇ simple), whether SSE_complex <=
                SSE_simple — an optimiser failure if violated
Outputs:
  results/analysis/fit_diagnostics.csv        one row per fit
  results/analysis/fit_diagnostics_nested.csv one row per (dataset, pair)
  results/analysis/fit_diagnostics.txt        summary
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import RESULTS_DIR, CORPUS_V2_SET, n_pinned_params
from fit_all import load_dataset, prepare_xy
from functions import FUNCTION_MAP

ANALYSIS = os.path.join(RESULTS_DIR, "analysis")
ARCHIVE = os.path.join(RESULTS_DIR, "archive", "best_ever.csv")
from nesting import NESTED_PAIRS   # one table for the whole project


def jacobian(func, x, p, rel=1e-6):
    p = np.asarray(p, float)
    J = np.empty((len(x), len(p)))
    for j in range(len(p)):
        h = rel * max(abs(p[j]), 1e-12)
        pp, pm = p.copy(), p.copy()
        pp[j] += h
        pm[j] -= h
        with np.errstate(all="ignore"):
            J[:, j] = (func.func(x, *pp) - func.func(x, *pm)) / (2 * h)
    return J


def main():
    arc = pd.read_csv(ARCHIVE)
    arc = arc[(arc.converged == True) & arc.dataset_id.isin(CORPUS_V2_SET)]
    rows, sse_of, params_of = [], {}, {}
    cache = {}
    for _, r in arc.iterrows():
        ds, fn = int(r.dataset_id), str(r.func_name)
        func = FUNCTION_MAP.get(fn)
        if func is None:
            continue
        cols = [f"p_{q}" for q in func.param_names]
        if not all(c in r.index and pd.notna(r[c]) for c in cols):
            continue
        p = np.array([float(r[c]) for c in cols])
        if (ds, fn) not in cache:
            x_raw, y_raw = load_dataset(ds)
            cache[(ds, fn)] = prepare_xy(x_raw, y_raw, func, ds)
        x, y = cache[(ds, fn)]
        with np.errstate(all="ignore"):
            resid = y - func.func(x, *p)
        sse = float(np.sum(resid ** 2))
        sse_of[(ds, fn)] = sse
        params_of[(ds, fn)] = p
        J = jacobian(func, x, p)
        ok = np.all(np.isfinite(J))
        cond = grad_rel = np.nan
        if ok:
            norms = np.linalg.norm(J, axis=0)
            norms = np.where(norms > 0, norms, 1.0)
            Js = J / norms
            try:
                cond = float(np.linalg.cond(Js))
            except Exception:
                cond = np.nan
            g = J.T @ resid
            denom = np.linalg.norm(J) * np.linalg.norm(resid)
            grad_rel = float(np.linalg.norm(g) / denom) if denom > 0 else 0.0
        rows.append({"dataset_id": ds, "func_name": fn, "n": len(x), "k": len(p),
                     "sse": sse, "n_pinned": n_pinned_params(fn, func.param_names, p),
                     "jac_cond": cond, "grad_rel": grad_rel,
                     "jac_finite": bool(ok)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ANALYSIS, "fit_diagnostics.csv"), index=False,
              float_format="%.6g")

    # The inequality SSE(complex) <= SSE(simple) is only implied when the
    # simple fit has a FEASIBLE image inside the complex form's registered
    # box (nesting.embed_params); a simple fit outside that box (e.g. ds32,
    # whose gamma_peak amplitude lies below hamann's a >= 1e-9 floor) is not
    # a candidate the complex form could have reached, so it is listed with
    # `embeddable = False` and does not count as a violation (the same rule
    # the validation-window gate applies; review 2026-09-05b item 1).
    from nesting import embed_params
    nest = []
    for ds in sorted({k[0] for k in sse_of}):
        for cx, sp in NESTED_PAIRS:
            if (ds, cx) in sse_of and (ds, sp) in sse_of:
                a, b = sse_of[(ds, cx)], sse_of[(ds, sp)]
                emb = embed_params(cx, sp, params_of.get((ds, sp), [])) \
                    if (ds, sp) in params_of else None
                feasible = emb is not None
                nest.append({"dataset_id": ds, "complex": cx, "simple": sp,
                             "sse_complex": a, "sse_simple": b,
                             "embeddable": feasible,
                             "nested_ok": bool((not feasible) or a <= b * (1 + 1e-9)),
                             "excess_rel": (a - b) / b if b > 0 else np.nan})
    nd = pd.DataFrame(nest)
    nd.to_csv(os.path.join(ANALYSIS, "fit_diagnostics_nested.csv"), index=False,
              float_format="%.6g")

    L = ["Fit diagnostics (converged v2 archive fits)", "=" * 60,
         f"  fits: {len(df)}",
         f"  fits with a pinned parameter: {int((df.n_pinned > 0).sum())}",
         f"  relative gradient > 1e-3 (not at a stationary point of the SSE, "
         f"possibly pinned): {int((df.grad_rel > 1e-3).sum())}",
         f"    of which with no pinned parameter: "
         f"{int(((df.grad_rel > 1e-3) & (df.n_pinned == 0)).sum())}",
         f"  scaled Jacobian condition number > 1e8: {int((df.jac_cond > 1e8).sum())}",
         f"  non-finite Jacobian: {int((~df.jac_finite).sum())}",
         "",
         f"  nested pairs checked: {len(nd)}   violations (SSE_complex > SSE_simple): "
         f"{int((~nd.nested_ok).sum()) if len(nd) else 0}"]
    if len(nd) and (~nd.nested_ok).any():
        for _, r in nd[~nd.nested_ok].iterrows():
            L.append(f"    ds{r.dataset_id:02d} {r.complex} > {r.simple} "
                     f"by {100 * r.excess_rel:.2g}%")
    L.append("")
    L.append("  per function: median cond, share pinned, share grad_rel>1e-3")
    for fn, g in df.groupby("func_name"):
        L.append(f"    {fn:16s} n={len(g):3d}  cond {g.jac_cond.median():9.3g}  "
                 f"pinned {100 * (g.n_pinned > 0).mean():5.1f}%  "
                 f"grad>1e-3 {100 * (g.grad_rel > 1e-3).mean():5.1f}%")
    txt = "\n".join(L)
    with open(os.path.join(ANALYSIS, "fit_diagnostics.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
