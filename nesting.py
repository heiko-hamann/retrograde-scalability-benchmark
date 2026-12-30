"""
nesting.py — exact nested-model relations of the function library, in ONE
place (review 2026-09-05b item 1; the archive repair, the fit diagnostics and
every validation fitter used to carry their own partial lists).

A pair (complex, simple, embed) states that for every admissible parameter
vector p of `simple`, `embed(p)` is a parameter vector of `complex` that
evaluates to the SAME function on x > 0 (the common support of the library).
`embed` returns None where the simple fit has no image inside the complex
form's bounds (e.g. hamann with c > 0 has no gen_hamann image, whose c is
bounded above by 0).  `embed_params()` additionally checks the registry box,
so a returned vector is always a feasible start for the complex form.

Consequence used everywhere: a successful minimisation of the complex form
cannot have a training SSE above the simple form's on the same points.  Where
it does, the optimiser failed, and the embedding is a deterministic repair
seed (`analysis_extrapolation.nested_reseed_window`, `repair_archive.py`);
`verify_consistency.check_nested_windows` asserts the inequality on every
stored validation window.

Linear-in-parameters pairs (electrolyte2 ⊇ electrolyte, quad_peak/g ⊇ linear)
are solved exactly by least squares and are listed only so the gate covers
them.
"""

from __future__ import annotations

import numpy as np

from functions import FUNCTION_MAP


def _pos(v):
    return v is not None and np.isfinite(v) and v > 0


# (complex, simple, embed).  Order: simplest complex forms first, so that a
# chain power_law -> hamann -> gen_hamann resolves in one sweep.
NESTED_EMBED = [
    # a x^b exp(c x) family
    ("hamann",     "power_law",  lambda p: [p[0], p[1], 0.0]),
    ("hamann",     "f",          lambda p: [p[0], 1.0, -p[1]]),
    ("hamann",     "gamma_peak", lambda p: [p[0], p[1], -p[2]]),
    ("gamma_peak", "f",          lambda p: [p[0], 1.0, p[1]]),
    ("gamma_peak", "hamann",     lambda p: ([p[0], p[1], -p[2]]
                                           if p[2] < 0 else None)),
    ("gen_hamann", "power_law",  lambda p: [p[0], p[1], 0.0, 1.0]),
    ("gen_hamann", "f",          lambda p: [p[0], 1.0, -p[1], 1.0]),
    ("gen_hamann", "gamma_peak", lambda p: [p[0], p[1], -p[2], 1.0]),
    ("gen_hamann", "hamann",     lambda p: ([p[0], p[1], p[2], 1.0]
                                           if p[2] <= 0 else None)),
    # rational / saturating family
    ("gunther",      "amdahl",  lambda p: [p[1], 0.0, p[0]]),
    ("hill",         "mm",      lambda p: [p[0], p[1], 1.0]),
    ("double_power", "mm",      lambda p: ([p[0] / p[1], 1.0, p[1], 1.0]
                                           if _pos(p[1]) else None)),
    ("double_power", "hayes",   lambda p: ([1.0 / p[0], 1.0,
                                            float(np.sqrt(p[0] / p[1])), 2.0]
                                           if _pos(p[0]) and _pos(p[1]) else None)),
    # heterogeneous interference (Dec 2026)
    #   hamel (1 - e^{-a3 x^2})/(b3 x) = gen_lamb_oseen(a=a3/b3, b=1, K=a3^{-1/2}, d=2)
    ("gen_lamb_oseen", "hamel",   lambda p: ([p[0] / p[1], 1.0,
                                              float(1.0 / np.sqrt(p[0])), 2.0]
                                             if _pos(p[0]) and _pos(p[1]) else None)),
    #   weibull a(1 - e^{-(x/b)^c}) = gen_lamb_oseen(a=a/b^c, b=c, K=b, d=c)
    ("gen_lamb_oseen", "weibull", lambda p: ([p[0] / p[1] ** p[2], p[2], p[1], p[2]]
                                             if _pos(p[0]) and _pos(p[1]) else None)),
    #   planck a x^b/(e^{cx} - 1) = gen_planck(a=a/c, b=b-1, K=1/c, d=1)
    ("gen_planck",     "planck",  lambda p: ([p[0] / p[2], p[1] - 1.0,
                                              1.0 / p[2], 1.0]
                                             if _pos(p[2]) else None)),
    # symbolic regression with eqfind (29 Dec 2026)
    #   a x^b = broken_power(A=a, x0=1, p=b, q=-b)
    ("broken_power", "power_law", lambda p: [p[0], 1.0, p[1], -p[1]]),
    #   double_power = floor_double_power(y0=0); after every double_power pair
    ("floor_double_power", "double_power", lambda p: [0.0, p[0], p[1], p[2], p[3]]),
    # sigmoids
    ("richards", "logistic", lambda p: [p[0], p[1], p[2], 1.0]),
    ("weibull",  "neg_exp",  lambda p: ([p[0], 1.0 / p[1], 1.0]
                                        if _pos(p[1]) else None)),
    # linear-in-parameters (exact least squares; listed for the gate)
    ("electrolyte2", "electrolyte", lambda p: [p[0], p[1], 0.0]),
    ("quad_peak",    "linear",      lambda p: [0.0, p[0], 0.0]),
    ("g",            "linear",      lambda p: [0.0, p[0], 0.0]),
]

NESTED_PAIRS = [(c, s) for c, s, _ in NESTED_EMBED]


def in_bounds(func_name: str, p) -> bool:
    """True when p lies inside the registry box of func_name (closed)."""
    func = FUNCTION_MAP[func_name]
    p = np.asarray(p, float)
    if not np.all(np.isfinite(p)) or len(p) != func.n_params:
        return False
    if func.bounds is None:
        return True
    lo, hi = (np.asarray(b, float) for b in func.bounds)
    return bool(np.all(p >= lo) and np.all(p <= hi))


def embed_params(complex_name: str, simple_name: str, p_simple):
    """Feasible complex-form vector equal to the simple fit, or None."""
    for c, s, fn in NESTED_EMBED:
        if c == complex_name and s == simple_name:
            try:
                out = fn(list(np.asarray(p_simple, float)))
            except Exception:
                return None
            if out is None:
                return None
            out = np.asarray(out, float)
            return out if in_bounds(complex_name, out) else None
    raise KeyError(f"no nesting {complex_name} ⊇ {simple_name}")


def interior_start(func_name: str, p, rel: float = 1e-9):
    """Nudge p off a bounds wall so trust-region solvers accept it."""
    func = FUNCTION_MAP[func_name]
    p = np.asarray(p, float).copy()
    if func.bounds is None:
        return p
    lo, hi = (np.asarray(b, float) for b in func.bounds)
    eps = rel * np.maximum(np.abs(p), 1.0)
    p = np.where(p <= lo, np.where(np.isfinite(lo), lo + eps, p), p)
    p = np.where(p >= hi, np.where(np.isfinite(hi), hi - eps, p), p)
    return p
