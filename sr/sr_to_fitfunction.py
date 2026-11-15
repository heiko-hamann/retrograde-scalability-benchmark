"""
sr_to_fitfunction.py — Bridge from symbolic-regression output to the fitting
pipeline (Phase A of docs/PLAN_SYMBOLIC_REGRESSION.md).

SR discovers *structure*; the existing pipeline scores it.  Given a sympy
expression in x (with numeric constants from the SR run, or with explicit
free-parameter symbols), this module:

  1. parameterize()      — replaces every Float constant with a free parameter
                           symbol c0, c1, ... (Integers/Rationals stay
                           structural: x**2 keeps its 2, x**1.5 becomes x**c).
  2. canonical_key()     — canonical srepr string for structural dedup across
                           seeds/datasets (imperfect dedup is harmless: dupes
                           just refit to the same AICc).
  3. make_fitfunction()  — wraps the expression as a FitFunction and registers
                           its p0 (the SR-fitted constants) + generic DE bounds
                           in config, so fit_all.fit_one can fit it with the
                           identical cascade, restarts, and validity gates used
                           for the 26 library functions.

Domain guards follow functions.py conventions: return np.nan, never raise;
non-finite predictions at any support point cause fit_one to reject that
parameter vector (same rule the library plays by).

Run as a script for the Phase A.3 smoke test:
    python3.11 sr/sr_to_fitfunction.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import sympy as sp

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from functions import FitFunction  # noqa: E402

# All corpus data are cleaned to x > 0 (fit_all.clean_dataset), so the
# positive assumption is valid and lets sympy simplify log/power forms.
X = sp.Symbol("x", positive=True)

MAX_PARAMS = 5   # beyond k=5, AICc on our n is not defensible (plan §C.1)


# ---------------------------------------------------------------------------
# 1. Structure extraction
# ---------------------------------------------------------------------------

def parameterize(expr: sp.Expr) -> tuple[sp.Expr, list[sp.Symbol], list[float]]:
    """
    Replace every distinct Float atom with a fresh parameter symbol.

    Equal-valued Floats collapse to one parameter (for fitted SR constants an
    exact collision essentially only happens when the constant IS structurally
    tied).  Integers and Rationals are treated as structural: x**2 stays x**2,
    while a fitted exponent x**1.47 becomes x**c_i.

    Returns (parameterized_expr, param_symbols, p0_values) where p0_values are
    the SR-fitted constants — the natural initialization for the refit.
    """
    seen: list[sp.Float] = []
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Float) and not any(node == s for s in seen):
            seen.append(node)

    expr_p = expr
    params: list[sp.Symbol] = []
    p0: list[float] = []
    for i, f in enumerate(seen):
        s = sp.Symbol(f"c{i}", real=True)
        expr_p = expr_p.subs(f, s)
        params.append(s)
        p0.append(float(f))
    return expr_p, params, p0


def free_params(expr: sp.Expr) -> list[sp.Symbol]:
    """Free symbols other than x, in deterministic preorder-appearance order."""
    order: list[sp.Symbol] = []
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Symbol) and node != X and node not in order:
            order.append(node)
    return order


def canonical_key(expr_p: sp.Expr) -> str:
    """
    Canonical structural fingerprint: re-canonicalize through srepr/sympify,
    then rename parameters q0, q1, ... by first appearance in the canonical
    form.  Two SR candidates with the same key are the same structure.
    """
    e = sp.sympify(sp.srepr(expr_p))
    ren = {p: sp.Symbol(f"q{i}", real=True)
           for i, p in enumerate(free_params(e))}
    return sp.srepr(e.subs(ren, simultaneous=True))


def _needs_positive_x(expr: sp.Expr) -> bool:
    """True if the form contains log(...x...) or x raised to a non-integer
    (including parametric) exponent — mirroring functions.py's
    requires_positive_x convention (hamann, power_law, ...)."""
    for node in sp.preorder_traversal(expr):
        if node.func == sp.log and node.has(X):
            return True
        if isinstance(node, sp.Pow) and node.base.has(X):
            if not node.exp.is_Integer:
                return True
    return False


# ---------------------------------------------------------------------------
# 2. FitFunction construction + registration
# ---------------------------------------------------------------------------

def make_fitfunction(expr_p: sp.Expr,
                     params: list[sp.Symbol],
                     name: str,
                     p0: list[float],
                     display_name: str | None = None) -> FitFunction:
    """
    Wrap a parameterized sympy expression as a FitFunction and register its
    p0 / DE bounds in config so fit_all.fit_one can fit it unchanged.

    A parameter-free structure (e.g. bare 'x') is wrapped as a*expr so the
    refit always has k >= 1.
    """
    if not expr_p.has(X):
        raise ValueError(f"{name}: expression has no x dependence: {expr_p}")

    if len(params) == 0:
        a = sp.Symbol("c0", real=True)
        expr_p, params, p0 = a * expr_p, [a], [1.0]

    if len(params) > MAX_PARAMS:
        raise ValueError(f"{name}: k={len(params)} exceeds cap {MAX_PARAMS}")

    f_np = sp.lambdify([X] + list(params), expr_p, modules=["numpy"])

    def func(x, *theta):
        x_arr = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            try:
                y = f_np(x_arr, *theta)
            except Exception:
                return np.full(x_arr.shape, np.nan)
        y = np.asarray(y)
        if np.iscomplexobj(y):
            y = np.where(np.abs(y.imag) < 1e-9 * (1.0 + np.abs(y.real)),
                         y.real, np.nan)
        y = np.asarray(y, dtype=float)
        if y.shape != x_arr.shape:            # x-free subtree collapsed
            y = np.broadcast_to(y, x_arr.shape).copy()
        return np.where(np.isfinite(y), y, np.nan)

    # Register p0 (SR constants) + generic wide DE bounds under this name so
    # fit_all.get_p0 / random_restarts / the DE fallback all work unchanged.
    # Runtime-only registration: config on disk is untouched.
    from config import DEFAULT_P0, DE_BOUNDS
    DEFAULT_P0[name] = np.asarray(p0, dtype=float)
    DE_BOUNDS[name] = [(-1e8, 1e8)] * len(params)

    return FitFunction(
        name=name,
        display_name=display_name or name,
        func=func,
        param_names=[str(s) for s in params],
        n_params=len(params),
        default_p0_key=name,
        bounds=None,                       # unconstrained LM, like the SR search
        formula=sp.sstr(expr_p),
        primitives=["sr-discovered"],
        requires_positive_x=_needs_positive_x(expr_p),
    )


def candidate_from_string(expr_str: str, name: str):
    """
    Parse an SR output string -> (FitFunction, canonical_key, expr_p, p0).
    Floats become free parameters initialized at the SR-fitted values.
    """
    expr = sp.sympify(expr_str, locals={"x": X})
    expr_p, params, p0 = parameterize(expr)
    key = canonical_key(expr_p)
    ff = make_fitfunction(expr_p, params, name, p0)
    return ff, key, expr_p, p0


# ---------------------------------------------------------------------------
# 3. Phase A.3 smoke test
# ---------------------------------------------------------------------------

def _smoke_test():
    """
    Feed the known form a·x^b·exp(c·x^d) (= gen_hamann) through the SR bridge
    and fit_one on toy_distributed_interference; the refit AICc must match the
    library's gen_hamann AICc.  Validates the whole integration before any SR
    runs (plan §A.3).
    """
    import pandas as pd
    from fit_all import fit_one, prepare_xy
    from fit_toys import load_toy
    from config import RANDOM_SEED

    x_raw, y_raw = load_toy("toy_distributed_interference")

    tm = pd.read_csv(os.path.join(_REPO, "results/metrics/toy_metrics.csv"))
    ref = tm[(tm.dataset_id == 102) & (tm.func_name == "gen_hamann")].iloc[0]
    ref_aicc = float(ref["aicc"])
    ref_params = [float(ref[c]) for c in ("p_a", "p_b", "p_c", "p_d")]

    # The exact scenario the scorer faces: SR hands us a formula whose
    # constants are its fitted values; we strip them to free params and refit
    # (p0 = those constants, +50 perturbed restarts).
    expr_str = ("{a}*x**{b}*exp({c}*x**{d})"
                .format(a=ref_params[0], b=ref_params[1],
                        c=ref_params[2], d=ref_params[3]))
    ff, key, expr_p, p0 = candidate_from_string(expr_str, "sr_smoke")
    print(f"expr_p = {sp.sstr(expr_p)}   k={ff.n_params}")
    print(f"requires_positive_x = {ff.requires_positive_x}")
    print(f"canonical key: {key[:70]}...")
    assert ff.n_params == 4, "expected 4 free parameters"

    rng = np.random.default_rng(RANDOM_SEED)
    x_fit, y_fit = prepare_xy(x_raw, y_raw, ff, ds_id=102)
    res = fit_one(102, ff, x_fit, y_fit, rng)
    assert res.converged, f"smoke refit failed: {res.error_msg}"
    d = res.aicc - ref_aicc
    print(f"refit AICc = {res.aicc:.4f}   library gen_hamann = {ref_aicc:.4f}"
          f"   Δ = {d:+.2e}")
    assert abs(d) < 0.5, "refit AICc does not reproduce the library value"

    # Cold-start variant: generic p0 (all ones, c=-0.1) — reports whether the
    # cascade alone finds the basin without SR's constants. Informative only.
    ff2, _, _, _ = candidate_from_string("1.0*x**1.0*exp(-0.1*x**1.0)",
                                         "sr_smoke_cold")
    res2 = fit_one(102, ff2, x_fit, y_fit, np.random.default_rng(RANDOM_SEED))
    tag = "matches" if (res2.converged and abs(res2.aicc - ref_aicc) < 0.5) \
        else "does NOT match"
    print(f"cold-start refit AICc = "
          f"{res2.aicc if res2.converged else 'FAILED'}   ({tag})")

    # Dedup sanity: same structure, different constants -> same key.
    _, key2, _, _ = candidate_from_string("2.5*x**0.7*exp(-0.5*x**2.2)",
                                          "sr_smoke_dupe")
    assert key == key2, "canonical_key failed to identify identical structure"
    print("canonical_key dedup: OK")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    _smoke_test()
