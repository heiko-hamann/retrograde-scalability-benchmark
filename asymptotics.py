"""
asymptotics.py — forced large-N behaviour of every function in the library.

Every candidate function carries a NOMINAL large-N class: the branch it takes
in its usual peaked/scalability role.  For 14 of the 28 registered forms the
sign constraints in config.PARAM_BOUNDS force that branch; for the other 14 the
class is decided by the fitted parameters, not by the function (review B2).
CLASS_OF gives the nominal class (library table, palette legend);
class_of_fit(func, params) gives the REALISED class of an individual fit, and
every analysis that scores tails must use the latter.

Classes (predictive grouping, complementary to the mechanistic families):

  A  persistent growth        — no ceiling or decline is expressible
  B  nonzero ceiling          — saturates at a positive asymptote
  C  algebraic decline        — power-law tail to zero (cannot reach 0 at finite N)
  D  exponential-family decline — exponential / stretched / super-exponential tail
  E  lognormal decline        — between any power law and an ordinary exponential
  F  local polynomial         — eventually negative and divergent; local shape only

Where a class depends on the *sign* of a fitted parameter that the bounds do
not constrain, the entry says so in `conditions` and the class given is the
one the function takes in its usual peaked/scalability role.  Counts quoted in
`conditions` / `warning` are <<PLACEHOLDERS>> filled from the archive by
conditions_text() / warning_text(); never hard-code one (review B3).

Completeness against functions.FUNCTION_REGISTRY is asserted at import time:
adding a function to the registry without classifying it here is an error.
"""

from dataclasses import dataclass

import numpy as np

from functions import FUNCTION_REGISTRY, FUNCTION_MAP

CLASS_NAMES = {
    "A": "persistent growth",
    "B": "nonzero ceiling",
    "C": "algebraic decline",
    "D": "exponential-family decline",
    "E": "lognormal decline",
    "F": "local polynomial",
}

# Mechanistic-family grouping used by the library table (Appendix B).
FAMILIES = {
    "monotone / saturating": ["linear", "power_law", "amdahl", "mm", "neg_exp",
                              "log_linear", "g", "gunther"],
    "sigmoid": ["hill", "logistic", "gompertz", "weibull", "richards"],
    "peaked / unimodal": ["hayes", "hamel", "f", "hamann", "gamma_peak",
                          "gumbel", "lognormal_peak", "gen_hamann"],
    "rational + polynomial": ["planck", "electrolyte", "electrolyte2",
                              "quad_peak", "double_power"],
    "SR-discovered": ["sqrt_affine", "double_gompertz",
                      "broken_power", "floor_double_power"],
    "heterogeneous interference": ["gen_lamb_oseen", "gen_planck",
                                   "hill_survival", "weibull_survival"],
}


@dataclass(frozen=True)
class Asymptotic:
    """Large-N commitment of one function.

    formula_tex   : registry formula in LaTeX math (no surrounding $)
    family        : mechanistic family (Appendix B grouping)
    role          : short mechanistic-role text for the library table
    cls           : predictive class key into CLASS_NAMES
    limit_tex     : leading-order behaviour as N -> infinity, LaTeX math
    conditions    : parameter conditions, citing the enforced bounds.  May
                    carry <<COUNT>> placeholders — read it via conditions_text()
    tail_params   : parameter(s) controlling the remote tail
    warning       : one-line extrapolation warning
    """
    formula_tex: str
    family: str
    role: str
    cls: str
    limit_tex: str
    conditions: str
    tail_params: str
    warning: str


ASYMPTOTICS = {
    # ---------------------------------------------------------- A: growth
    "linear": Asymptotic(
        r"\lambda x", "monotone / saturating", "monotone, no interference",
        "A", r"\lambda N \to \infty",
        r"$\lambda$ unconstrained; growth for $\lambda>0$",
        r"$\lambda$",
        "can never bend over, saturate, or decline"),
    "power_law": Asymptotic(
        r"a x^{b}", "monotone / saturating", "monotone",
        "A", r"a N^{b} \to \infty",
        r"$a>0$ enforced; $b$ free (growth for $b>0$, algebraic decline for "
        r"$b<0$ — the declining branch on <<POWERLAW_BNEG>> of <<N_V2>> "
        r"corpus fits, i.e. class C, not A)",
        r"$b$",
        r"exponent error $\Delta b$ becomes a factor $r^{\Delta b}$ at "
        r"extrapolation ratio $r$"),
    "log_linear": Asymptotic(
        r"a \ln x + b", "monotone / saturating", "monotone",
        "A", r"a \ln N \to \infty",
        r"unconstrained; growth for $a>0$; $a<0$ (class F$-$) on "
        r"<<LOGLINEAR_ANEG>> of <<N_V2>> corpus fits",
        r"$a$",
        r"unbounded, arbitrarily slowly; a finite-horizon win does not "
        r"validate the $N\to\infty$ behaviour"),
    "g": Asymptotic(
        r"a\sqrt{x} + b x + c", "monotone / saturating", "monotone, mixed powers",
        "A", r"b N \;(\text{or } a\sqrt{N} \text{ if } b=0)",
        r"unconstrained (exact least squares); sign of $b$ decides — $b<0$ "
        r"(class F$-$) on <<G_BNEG>> of <<N_V2>> corpus fits",
        r"$b$ (then $a$)",
        r"fitted $b<0$ turns it into an unbounded decline; no ceiling either way"),
    "sqrt_affine": Asymptotic(
        r"(a + \sqrt{b + c x})(d + x)", "SR-discovered",
        r"SR growth form ($\sim x^{3/2}$ with shifts)",
        "A", r"\sqrt{c}\, N^{3/2} \;(c>0)",
        r"unconstrained; $c>0$: $N^{3/2}$ growth; $c=0$: linear; "
        r"$c<0$: undefined beyond $N=-b/c$ (finite-domain edge, on "
        r"<<SQRTAFFINE_EDGE>> of <<N_V2>> corpus fits)",
        r"$c$ (and $-b/c$ if $c<0$)",
        r"class flips with the sign of $c$; with $c<0$ every prediction past "
        r"$N=-b/c$ is NaN"),
    # --------------------------------------------------------- B: ceiling
    "amdahl": Asymptotic(
        r"\sigma x / (1 + \alpha(x-1))", "monotone / saturating",
        "monotone, serial-fraction limit",
        "B", r"\sigma/\alpha \;(\alpha>0)",
        r"$\sigma>0$, $\alpha\in[0,1]$ enforced; $\alpha=0$ degenerates to "
        r"linear growth. SAME MODEL as mm: $\sigma x/(1+\alpha(x-1)) = "
        r"(\sigma/\alpha)x/((1-\alpha)/\alpha + x)$, so amdahl and mm are one "
        r"family, not two",
        r"$\sigma/\alpha$",
        r"algebraic ($\propto 1/N$) approach; ceiling weakly identified if "
        r"the window shows no plateau"),
    "mm": Asymptotic(
        r"a x / (b + x)", "monotone / saturating", "monotone saturation",
        "B", r"a",
        r"$a,b>0$ enforced",
        r"$a$",
        r"algebraic ($\propto 1/N$) approach to the ceiling"),
    "neg_exp": Asymptotic(
        r"a(1 - e^{-b x})", "monotone / saturating", "monotone saturation",
        "B", r"a",
        r"$a,b>0$ enforced",
        r"$a$",
        r"exponential approach; ceiling extrapolated from curvature alone "
        r"when the window is pre-plateau"),
    "hill": Asymptotic(
        r"a x^{n} / (b^{n} + x^{n})", "sigmoid", "sigmoid",
        "B", r"a",
        r"$a,b>0$, $n\in[0.1,20]$ enforced ($n>0$: cannot decline)",
        r"$a$, $n$",
        r"power-law approach $\propto (b/N)^n$; structurally forced to "
        r"saturate even when the truth declines"),
    "logistic": Asymptotic(
        r"L / (1 + e^{-k(x-x_0)})", "sigmoid", "sigmoid",
        "B", r"L",
        r"$L>0$, $k>0$ enforced",
        r"$L$",
        r"exponential approach; $L$ weakly identified without plateau data"),
    "gompertz": Asymptotic(
        r"a\, e^{-b e^{-c x}}", "sigmoid", "sigmoid, asymmetric",
        "B", r"a",
        r"$a,b,c>0$ enforced",
        r"$a$",
        r"exponential approach; same pre-plateau identifiability caveat"),
    "weibull": Asymptotic(
        r"a(1 - e^{-(x/b)^{c}})", "sigmoid", "sigmoid",
        "B", r"a",
        r"$a,b>0$, $c\in[0.1,20]$ enforced",
        r"$a$, $c$",
        r"stretched ($c<1$) or compressed ($c>1$) exponential approach"),
    "richards": Asymptotic(
        r"L / (1 + e^{-k(x-x_0)})^{\nu}", "sigmoid", "sigmoid, free asymmetry",
        "B", r"L \;(k>0)",
        r"$L>0$, $\nu\in[0.1,20]$ enforced; $k$ NOT sign-constrained — "
        r"$k<0$ decays to 0 as $e^{-|k|\nu N}$",
        r"$L$, sign of $k$",
        r"ceiling only on the $k>0$ branch; corpus fits use the decaying "
        r"$k<0$ branch on <<RICHARDS_KNEG>> of <<N_V2>> datasets"),
    # -------------------------------------------------- C: algebraic decline
    "gunther": Asymptotic(
        r"c_1 x / (1 + a_1(x-1) + b_1 x(x-1))", "monotone / saturating",
        "monotone with contention + coherency",
        "C", r"c_1/(b_1 N) \to 0 \;(b_1>0)",
        r"unconstrained; $b_1>0$: $1/N$ tail; $b_1=0$: Amdahl-like ceiling "
        r"$c_1/a_1$; $b_1<0$: pole at finite $N$ (<<GUNTHER_POLE>> of "
        r"<<N_V2>> corpus fits)",
        r"$b_1$ (coherency)",
        r"peak $N^{*}=\sqrt{(1-a_1)/b_1}$ is meaningful only if "
        r"$b_1$ is distinguishable from 0"),
    "hayes": Asymptotic(
        r"x / (a + b x^{2})", "peaked / unimodal", "peaked, symmetric",
        "C", r"1/(b N) \to 0",
        r"unconstrained; $1/N$ tail for $b>0$, pole for $b<0$",
        r"$b$",
        r"cannot reach zero at finite $N$; asymptotically USL-like"),
    "hamel": Asymptotic(
        r"(1 - e^{-a x^{2}})/(b x)", "peaked / unimodal", "peaked",
        "C", r"1/(b N) \to 0",
        r"$a,b>0$ enforced",
        r"$b$",
        r"cannot reach zero at finite $N$; asymptotically USL-like"),
    "double_power": Asymptotic(
        r"a x^{b} / (1 + (x/K)^{c})", "rational + polynomial",
        "rational, two power-law branches",
        "C", r"a K^{c} N^{\,b-c}",
        r"$a,K>0$, $b\in[0.01,15]$, $c\in[0.1,20]$ enforced; declines iff "
        r"$c>b$, plateaus iff $c=b$, grows iff $c<b$ (all admissible; "
        r"<<DOUBLEPOWER_CGTB>> of <<N_V2>> corpus fits have $c>b$, "
        r"<<DOUBLEPOWER_BGTC>> has $b>c$ and grows without bound). The "
        r"threshold form is only APPROACHED, not nested: $c$ is capped at 20 "
        r"(\texttt{config.DE\_BOUNDS}), so the $c\to\infty$ limit is "
        r"unreachable",
        r"$b-c$",
        r"tail exponent is a difference of two estimates — far less certain "
        r"than either alone; cannot terminate at zero; the realised class is a "
        r"property of the FIT (C when $c>b$, A when $b>c$)"),
    # -------------------------------------- D: exponential-family decline
    "f": Asymptotic(
        r"a x e^{-b x}", "peaked / unimodal", "peaked decay",
        "D", r"a N e^{-b N} \to 0",
        r"$a,b>0$ enforced",
        r"$b$",
        r"exponential tail; rate $b$ set by the visible peak"),
    "hamann": Asymptotic(
        r"a x^{b} e^{c x}", "peaked / unimodal", "peaked (swarm interference)",
        "D", r"a N^{b} e^{-|c| N} \to 0 \;(c<0)",
        r"$a>0$ enforced; $b,c$ free — $c<0$ on <<HAMANN_CNEG>> of <<N_V2>> "
        r"corpus fits; $c>0$ diverges, $c=0$ is a power law",
        r"$c$",
        r"class rides on the fitted sign of $c$; same model as gamma\_peak "
        r"under $c\to-c$"),
    "gamma_peak": Asymptotic(
        r"a x^{b} e^{-c x}", "peaked / unimodal",
        r"\emph{same model as hamann} ($c\to-c$)",
        "D", r"a N^{b} e^{-c N} \to 0",
        r"$a>0$, $b\in(0,20]$, $c>0$ enforced (decline forced)",
        r"$c$",
        r"exponential tail; count as one family with hamann"),
    "gumbel": Asymptotic(
        r"(c/\beta) e^{-(x-\mu)/\beta} e^{-e^{-(x-\mu)/\beta}}",
        "peaked / unimodal", "peaked, extreme-value",
        "D", r"(c/\beta)\, e^{-(N-\mu)/\beta} \to 0",
        r"$\beta>0$, $c>0$ enforced",
        r"$\beta$",
        r"exponential right tail of rate $1/\beta$; left branch double-"
        r"exponential"),
    "planck": Asymptotic(
        r"a x^{b} / (e^{c x} - 1)", "rational + polynomial",
        "rational / physics-inspired",
        "D", r"a N^{b} e^{-c N} \to 0",
        r"$a>0$, $b\in[0.01,15]$, $c\in(0,2000]$ enforced",
        r"$c$",
        r"exponential tail beyond the onset scale $1/c$"),
    "gen_hamann": Asymptotic(
        r"a x^{b} e^{c x^{d}}", "peaked / unimodal",
        "peaked, free interference exponent",
        "D", r"a N^{b} e^{-|c| N^{d}} \to 0",
        r"$a>0$, $c\le 0$, $d\in[0.01,5]$ enforced; $d<1$: stretched-"
        r"exponential (heavier tail); $d=1$: exponential; $d>1$: faster; "
        r"$c=0$ boundary degenerates to pure power-law growth",
        r"$c$, $d$",
        r"$d$ is a high-leverage tail parameter, weakly identified without "
        r"substantial post-peak data; fits with $|c|\sim10^{-20}$ are "
        r"formally class D but pure power-law growth over any reachable $N$ "
        r"(<<GENHAMANN_EFF_A>> of <<N_V2>> corpus fits)"),
    "gen_lamb_oseen": Asymptotic(
        r"a x^{b} (1 - e^{-(x/K)^{d}}) / (x/K)^{d}",
        "heterogeneous interference",
        "parallel tasks, uniform susceptibility (arithmetic mean)",
        "C", r"a K^{d} N^{\,b-d}",
        r"$a,K>0$, $b\in[0.01,15]$, $d\in[0.1,20]$ enforced; declines iff "
        r"$d>b$, plateaus iff $d=b$ (Weibull saturation), grows iff $d<b$",
        r"$b-d$",
        r"same algebraic tail as double\_power; the crossover is an "
        r"exponential, not a rational, switch"),
    "gen_planck": Asymptotic(
        r"a x^{b} (x/K)^{d} / (e^{(x/K)^{d}} - 1)",
        "heterogeneous interference",
        "serial tasks, uniform susceptibility (harmonic mean)",
        "D", r"a K^{-d} N^{b+d} e^{-(N/K)^{d}} \to 0",
        r"$a,K>0$, $b\in[0.01,15]$, $d\in[0.1,20]$ enforced (decline forced)",
        r"$K$, $d$",
        r"stretched- ($d<1$) or compressed- ($d>1$) exponential tail"),
    "broken_power": Asymptotic(
        r"A (x/x_0)^{p} \;(x<x_0),\; A (x/x_0)^{-q} \;(x\ge x_0)",
        "SR-discovered",
        "sharp switch between two power laws",
        "C", r"A x_0^{q} N^{-q}",
        r"$A,x_0>0$, $p\in[-15,15]$, $q\in[-15,20]$ enforced; declines iff "
        r"$q>0$, plateaus iff $q=0$, grows iff $q<0$",
        r"$q$",
        r"$x_0$ and $q$ are unidentified while the window ends before the break"),
    "floor_double_power": Asymptotic(
        r"y_0 + a x^{b} / (1 + (x/K)^{c})",
        "SR-discovered",
        "constant plus double power, five parameters",
        "B", r"y_0 \;(c>b)",
        r"$y_0\ge 0$, $a,K>0$, $b\in[0.01,15]$, $c\in[0.1,20]$ enforced; "
        r"tends to $y_0$ iff $c>b$ (to 0 if also $y_0=0$), plateaus iff "
        r"$c=b$, grows iff $c<b$",
        r"$y_0$, $b-c$",
        r"the limit $y_0$ equals the value at $x\to 0$; the approach is "
        r"slow when $c-b$ is small"),
    "hill_survival": Asymptotic(
        r"C (x/K)^{b} e^{-(x/L)^{d}} / (1 + (x/K)^{b})",
        "heterogeneous interference",
        "activation (Hill) x survival, five parameters",
        "D", r"C e^{-(N/L)^{d}} \to 0",
        r"$C,K,L>0$, $b\in[0.01,15]$, $d\in[0.1,20]$ enforced (decline forced)",
        r"$L$, $d$",
        r"tail set by the survival factor alone once activation saturates"),
    "weibull_survival": Asymptotic(
        r"C (1 - e^{-(x/K)^{b}}) e^{-(x/L)^{d}}",
        "heterogeneous interference",
        "activation (Weibull) x survival, five parameters",
        "D", r"C e^{-(N/L)^{d}} \to 0",
        r"$C,K,L>0$, $b\in[0.01,15]$, $d\in[0.1,20]$ enforced (decline forced)",
        r"$L$, $d$",
        r"tail set by the survival factor alone once activation saturates"),
    "double_gompertz": Asymptotic(
        r"a\, e^{b\, e^{e^{c x}}}", "SR-discovered",
        "SR collapse form (double-exponential clock)",
        "D", r"\to 0 \text{ doubly exponentially}",
        r"$a>0$, $b<0$, $c\in(0,100]$ enforced; left plateau $a e^{b}$",
        r"$c$ (then $b$)",
        r"the fastest tail in the library — faster than any exponential; "
        r"collapse location extremely sensitive to $c$"),
    # ------------------------------------------------------- E: lognormal
    "lognormal_peak": Asymptotic(
        r"a\exp\!\big(-\tfrac{(\ln x-\mu)^{2}}{2\sigma^{2}}\big)", "peaked / unimodal",
        "peaked, multiplicative noise",
        "E", r"\to 0 \text{ (lognormal)}",
        r"$a>0$, $\sigma>0$ enforced",
        r"$\sigma$",
        r"faster than any power law, slower than any exponential; remote "
        r"predictions highly sensitive to $\sigma$"),
    # ------------------------------------------------ F: local polynomial
    "electrolyte": Asymptotic(
        r"a x - b x^{3/2}", "rational + polynomial", "polynomial interference",
        "F", r"-b N^{3/2} \to -\infty \;(b>0)",
        r"unconstrained; peaked shape requires $b>0$; first zero at "
        r"$N_0=(a/b)^{2}$",
        r"$b$",
        r"local shape model only — predictions beyond the first zero are "
        r"invalid, not merely uncertain"),
    "electrolyte2": Asymptotic(
        r"a x - b x^{3/2} - c x^{2}", "rational + polynomial",
        "polynomial interference",
        "F", r"-c N^{2} \to \mp\infty \;(\text{sign} = -\,\mathrm{sign}\,c)",
        r"unconstrained; the peaked shape requires $b,c>0$, but the fitted "
        r"$c<0$ on <<ELECTROLYTE2_CNEG>> of <<N_V2>> corpus fits, where the "
        r"limit is $+\infty$, not $-\infty$",
        r"$c$ (then $b$)",
        r"local shape model only — invalid past its first zero; the sign of "
        r"the divergence is a property of the fit"),
    "quad_peak": Asymptotic(
        r"a + b x + c x^{2}", "rational + polynomial", "polynomial",
        "F", r"c N^{2} \to -\infty \;(c<0)",
        r"unconstrained (exact least squares); peak requires $c<0$",
        r"$c$",
        r"local shape model only — invalid past its first zero"),
}

_registry_names = {f.name for f in FUNCTION_REGISTRY}
assert set(ASYMPTOTICS) == _registry_names, (
    "asymptotics.py out of sync with FUNCTION_REGISTRY: "
    f"missing={_registry_names - set(ASYMPTOTICS)}, "
    f"extra={set(ASYMPTOTICS) - _registry_names}")
_family_names = [n for names in FAMILIES.values() for n in names]
assert sorted(_family_names) == sorted(_registry_names), \
    "asymptotics.FAMILIES out of sync with FUNCTION_REGISTRY"

CLASS_OF = {name: a.cls for name, a in ASYMPTOTICS.items()}


# ===========================================================================
# Realised class of an individual fit  (review B2, B3)
# ===========================================================================
# CLASS_OF above is the NOMINAL class: the role the function plays in the
# library, i.e. the branch it takes in its usual peaked/scalability use.  For
# 14 of the 28 registered forms the bounds do NOT force that branch, so the
# large-N behaviour is a property of the FIT, not of the function.  Any
# analysis that scores tails must classify the fitted parameter vector.
#
# Realised-class vocabulary (a superset of CLASS_NAMES):
#   A   persistent growth
#   B   nonzero ceiling
#   C   algebraic decline
#   D   exponential-family decline
#   E   lognormal decline
#   F-  local polynomial, diverging to -infinity
#   F+  local polynomial, diverging to +infinity
#   P   pole at finite N (prediction invalid past it)
#   X   finite domain edge (prediction undefined past it)
#
# The note returned alongside says why.  Two properties are recorded per fit
# (review 2026-09-05 item 6): the EXACT limit class here, decided by parameter
# signs and pole roots only, and the finite-horizon behaviour from
# horizon_behaviour(), decided numerically over the stated prediction horizon.
# A gen_hamann fit with c ~ -1e-20 is class D with a "dormant" note and a
# horizon behaviour of "rising"; the two are never merged into one label.

REALISED_CLASS_NAMES = dict(CLASS_NAMES)
REALISED_CLASS_NAMES.update({
    "F-": "local polynomial, diverges to $-\\infty$",
    "F+": "local polynomial, diverges to $+\\infty$",
    "P":  "pole at finite $N$",
    "X":  "finite domain edge",
})

# Dormancy threshold used ONLY for the informational note (never for the
# class): a tail parameter whose effect over the window is below this is
# reported as "dormant", the exact limit is unchanged (review 2026-09-05 item 6).
_EFF_ZERO = 1e-9


def _sgn(v, tol=0.0):
    """Sign of v with a tolerance band: -1, 0 or +1."""
    if v is None or not np.isfinite(v):
        return None
    if v > tol:
        return 1
    if v < -tol:
        return -1
    return 0


def _positive_roots(coeffs):
    """Real positive roots of a polynomial (numpy coefficient order)."""
    c = np.asarray(coeffs, float)
    c = c[np.argmax(np.abs(c) > 0):] if np.any(np.abs(c) > 0) else c
    if len(c) < 2:
        return []
    try:
        r = np.roots(c)
    except Exception:
        return []
    out = [float(z.real) for z in r if abs(z.imag) < 1e-9 * max(1.0, abs(z.real))
           and z.real > 0]
    return sorted(out)


def pole_locations(func_name: str, params) -> list:
    """Positive real x at which the fitted rational form has a pole; [] if
    none.  Only gunther and hayes carry a denominator that can vanish."""
    p = [float(v) for v in params]
    if func_name == "gunther":               # 1 + a1 (x-1) + b1 x (x-1)
        a1, b1 = p[0], p[1]
        return _positive_roots([b1, a1 - b1, 1.0 - a1])
    if func_name == "hayes":                 # a6 + b6 x^2
        a6, b6 = p[0], p[1]
        if b6 == 0 or a6 * b6 >= 0:
            return []
        return [float(np.sqrt(-a6 / b6))]
    return []


def _pole_note(func_name, p, x_max, x_min):
    """(class-override, note) for a rational form with a positive pole."""
    poles = pole_locations(func_name, p)
    if not poles:
        return None, ""
    xm = float(x_max) if x_max and np.isfinite(x_max) else np.inf
    xl = float(x_min) if x_min is not None and np.isfinite(x_min) else 0.0
    beyond = [q for q in poles if q > xm]
    inside = [q for q in poles if xl <= q <= xm]
    below = [q for q in poles if q < xl]
    if beyond:
        return "P", f"pole at x={beyond[0]:.4g} beyond the window (prediction invalid past it)"
    if inside:
        return "P", f"pole at x={inside[0]:.4g} INSIDE the fitted window"
    return None, f"pole at x={below[0]:.4g} below the window (far-side branch fitted)"


def class_of_fit_detail(func_name: str, params, x_max: float | None = None,
                        x_min: float | None = None):
    """EXACT large-N limit class of ONE fitted parameter vector.

    The class follows from the SIGNS of the fitted parameters alone (the
    mathematical limit x -> infinity), never from the magnitude of a term over
    the observed window: a generalised-interference fit with c = -1e-20 is
    class D, a double-Gompertz fit with b = -1e-12 is class D, whatever they
    look like over any reachable N (review 2026-09-05 item 6).  What a fit
    does over a FINITE horizon is a separate property: horizon_behaviour().

    x_max / x_min are used only to place a rational form's pole relative to
    the fitted window (pole beyond or inside the window -> class P, the
    prediction is invalid past it; pole below the window -> the far-side
    branch was fitted, the limit class stands and the note says so).

    Returns (class, note).  `class` is a key of REALISED_CLASS_NAMES; `note`
    is "" for the ordinary branch, or a short reason for a degenerate / edge
    branch; a "dormant" note flags a tail term that is numerically inert over
    the window without changing the class.
    """
    if params is None:
        return CLASS_OF[func_name], "no params"
    p = [float(v) if v is not None and np.isfinite(float(v)) else np.nan
         for v in params]
    if any(not np.isfinite(v) for v in p):
        return CLASS_OF[func_name], "non-finite params"
    xm = float(x_max) if x_max and np.isfinite(x_max) else np.nan

    n = func_name
    # ---- A/B/C/D/E functions whose bounds DO force the branch -------------
    if n in ("mm", "neg_exp", "hill", "logistic", "gompertz", "weibull"):
        return "B", ""
    if n in ("hamel",):
        return "C", ""
    if n in ("f", "gamma_peak", "gumbel", "planck", "gen_planck",
             "hill_survival", "weibull_survival"):
        return "D", ""
    if n == "lognormal_peak":
        return "E", ""

    # ---- sign-conditional branches ---------------------------------------
    if n == "linear":
        s = _sgn(p[0])
        return ("A", "") if s > 0 else (("F-", "lambda<0") if s < 0 else ("B", "lambda=0"))
    if n == "power_law":
        s = _sgn(p[1])
        return ("A", "") if s > 0 else (("C", "b<0") if s < 0 else ("B", "b=0"))
    if n == "log_linear":
        s = _sgn(p[0])
        return ("A", "") if s > 0 else (("F-", "a<0") if s < 0 else ("B", "a=0"))
    if n == "g":                                    # a*sqrt(x) + b*x + c
        s = _sgn(p[1])
        if s > 0:
            return "A", ""
        if s < 0:
            return "F-", "b8<0"
        s = _sgn(p[0])
        return ("A", "b8=0") if s > 0 else (("F-", "b8=0, a8<0") if s < 0
                                            else ("B", "b8=a8=0"))
    if n == "sqrt_affine":                          # (a + sqrt(b + c x))(d + x)
        s = _sgn(p[2])
        if s < 0:
            return "X", f"c<0: undefined beyond N={-p[1]/p[2]:.4g}"
        if s > 0:
            return "A", ""
        lead = p[0] + np.sqrt(p[1]) if p[1] >= 0 else np.nan
        return ("A", "c=0 (linear)") if (np.isfinite(lead) and lead > 0) \
            else ("F-", "c=0, negative slope")
    if n == "amdahl":                               # sigma x/(1+alpha(x-1))
        return ("B", "") if _sgn(p[1]) > 0 else ("A", "alpha=0 (linear limit)")
    if n == "richards":
        s = _sgn(p[1])
        return ("B", "") if s > 0 else (("D", "k<0 (decays to 0)") if s < 0
                                        else ("B", "k=0"))
    if n == "gunther":                              # c1 x/(1 + a1(x-1) + b1 x(x-1))
        override, note = _pole_note(n, p, xm, x_min)
        if override:
            return override, note
        s = _sgn(p[1])
        if s > 0:
            return "C", note
        if s < 0:                                   # no positive pole found
            return "C", ("b1<0, negative far-side branch" + ("; " + note if note else ""))
        base = (("B", "b1=0 (Amdahl limit)") if _sgn(p[0]) > 0 else ("A", "b1=a1=0"))
        return base[0], (base[1] + ("; " + note if note else ""))
    if n == "hayes":                                # x/(a + b x^2)
        override, note = _pole_note(n, p, xm, x_min)
        if override:
            return override, note
        s = _sgn(p[1])
        if s > 0:
            return "C", note
        if s < 0:
            return "C", ("b6<0, a6<0: negative branch, |f| ~ 1/|b6| x"
                         + ("; " + note if note else ""))
        return "A", "b6=0 (linear)"
    if n in ("double_power", "gen_lamb_oseen"):     # tail a K^c x^(b-c)
        b, c = p[1], p[3]
        if c > b:
            return "C", ""
        if c < b:
            return "A", f"b>c: grows as N^{b - c:.3g}"
        return "B", "b=c (plateau)"
    if n == "broken_power":                         # tail A x0^q x^(-q)
        s = _sgn(p[3])
        return ("C", "") if s > 0 else (("A", f"q<0: grows as N^{-p[3]:.3g}")
                                        if s < 0 else ("B", "q=0 (plateau)"))
    if n == "floor_double_power":                   # y0 + a K^c x^(b-c)
        y0, b, c = p[0], p[2], p[4]
        if c > b:
            return ("B", "") if y0 > 0 else ("C", "y0=0 (double_power)")
        if c < b:
            return "A", f"b>c: grows as N^{b - c:.3g}"
        return "B", "b=c (plateau)"
    if n == "hamann":                               # a x^b e^{c x}
        s = _sgn(p[2])
        if s < 0:
            note = ("dormant: |c| x_max < 1e-9" if np.isfinite(xm)
                    and abs(p[2]) * xm < _EFF_ZERO else "")
            return "D", note
        if s > 0:
            return "A", "c2>0 (divergent)"
        return ("A", "c2=0 (power law)") if _sgn(p[1]) >= 0 else ("C", "c2=0, b2<0")
    if n == "gen_hamann":                           # a x^b e^{c x^d}
        c, d = p[2], p[3]
        s = _sgn(c)
        if s < 0:
            if d <= 0:
                return ("C", "d<=0, c<0: x^b e^{c}") if _sgn(p[1]) < 0 else \
                       ("A", "d<=0: pure power law")
            reach = abs(c) * xm ** d if np.isfinite(xm) and xm > 0 else np.inf
            note = ("dormant: |c| x_max^d < 1e-9 (exponential term inert over"
                    " the window; the limit is still 0)" if reach < _EFF_ZERO else "")
            return "D", note
        if s > 0:
            return "A", "c>0 (divergent)"
        sb = _sgn(p[1])
        return ("A", "c=0 (power law)") if sb > 0 else (("C", "c=0, b<0") if sb < 0
                                                        else ("B", "c=0, b=0"))
    if n == "double_gompertz":                      # a exp(b exp(exp(c x)))
        sb, sc = _sgn(p[1]), _sgn(p[2])
        if sb < 0 and sc > 0:
            note = ("dormant: |b| < 1e-9 (near-constant over the window; the"
                    " limit is still 0)" if abs(p[1]) < _EFF_ZERO else "")
            return "D", note
        if sb == 0:
            return "B", "b=0 (constant)"
        if sc <= 0:
            return "B", "c<=0: tends to a e^b"
        return "A", "b>0: divergent"
    if n == "electrolyte":                          # a x - b x^{3/2}
        s = _sgn(p[1])
        if s > 0:
            return "F-", ""
        if s < 0:
            return "F+", "b4<0: diverges upward"
        return ("A", "b4=0 (linear)") if _sgn(p[0]) > 0 else ("F-", "b4=0, a4<0")
    if n == "electrolyte2":                         # a x - b x^{3/2} - c x^2
        s = _sgn(p[2])
        if s > 0:
            return "F-", ""
        if s < 0:
            return "F+", "c5<0: diverges upward"
        return class_of_fit_detail("electrolyte", [p[0], p[1]], x_max, x_min)
    if n == "quad_peak":                            # a + b x + c x^2
        s = _sgn(p[2])
        if s < 0:
            return "F-", ""
        if s > 0:
            return "F+", "c>0: diverges upward"
        s = _sgn(p[1])
        return ("A", "c=0 (linear)") if s > 0 else (("F-", "c=0, b<0") if s < 0
                                                    else ("B", "constant"))
    raise KeyError(f"class_of_fit: unhandled function {func_name!r}")


def class_of_fit(func_name: str, params, x_max: float | None = None,
                 x_min: float | None = None) -> str:
    """Exact large-N class of one fitted parameter vector (see detail())."""
    return class_of_fit_detail(func_name, params, x_max, x_min)[0]


# ---------------------------------------------------------------------------
# Finite-horizon behaviour — the SECOND property of a fit (review item 6)
# ---------------------------------------------------------------------------
HORIZON_LABELS = {
    "rising":     "still rising at the end of the horizon",
    "falling":    "falling over the horizon",
    "flat":       "flat over the horizon (within 1% of the y-range)",
    "nonmono":    "non-monotone over the horizon (interior extremum)",
    "negative":   "goes below zero on non-negative data",
    "explosive":  "exceeds max|y| + 10 y-ranges",
    "undefined":  "non-finite somewhere on the horizon",
}
HORIZON_FLAT_TOL = 0.01      # fraction of the measured y-range
HORIZON_NEG_TOL = 0.05       # analysis_extrapolation's pred_negative rule
HORIZON_EXPLODE = 10.0       # analysis_extrapolation's pred_explosive rule


def horizon_behaviour(func_name: str, params, x_lo: float, x_hi: float,
                      y_range: float, y_absmax: float | None = None,
                      y_nonneg: bool = True, n_grid: int = 400) -> dict:
    """What the fitted curve DOES over a stated finite horizon [x_lo, x_hi].

    This is the property the tail statistics measure (the benchmark asks a
    fit to predict [x_cut, x_max], nothing beyond), kept apart from the exact
    limit class.  Returns dict(behaviour, rel_change, y_lo, y_hi, y_min,
    y_max) where rel_change = (f(x_hi) - f(x_lo)) / y_range.
    """
    func = FUNCTION_MAP[func_name]
    x_lo, x_hi = float(x_lo), float(x_hi)
    if not (np.isfinite(x_lo) and np.isfinite(x_hi)) or x_hi <= x_lo:
        return {"behaviour": "undefined", "rel_change": np.nan,
                "y_lo": np.nan, "y_hi": np.nan, "y_min": np.nan, "y_max": np.nan}
    g = (np.geomspace(x_lo, x_hi, n_grid) if x_lo > 0 and x_hi / x_lo > 20
         else np.linspace(x_lo, x_hi, n_grid))
    with np.errstate(all="ignore"):
        v = np.asarray(func.func(g, *[float(p) for p in params]), float)
    out = {"rel_change": np.nan, "y_lo": np.nan, "y_hi": np.nan,
           "y_min": np.nan, "y_max": np.nan}
    if not np.all(np.isfinite(v)):
        out["behaviour"] = "undefined"
        return out
    yr = float(y_range) if y_range and np.isfinite(y_range) and y_range > 0 else 1.0
    out.update(y_lo=float(v[0]), y_hi=float(v[-1]), y_min=float(v.min()),
               y_max=float(v.max()), rel_change=float((v[-1] - v[0]) / yr))
    if y_nonneg and v.min() < -HORIZON_NEG_TOL * yr:
        out["behaviour"] = "negative"
        return out
    if y_absmax is not None and np.isfinite(y_absmax) and \
            np.max(np.abs(v)) > y_absmax + HORIZON_EXPLODE * yr:
        out["behaviour"] = "explosive"
        return out
    d = np.diff(v)
    excursion = (v.max() - min(v[0], v[-1])) / yr
    dip = (max(v[0], v[-1]) - v.min()) / yr
    if abs(out["rel_change"]) < HORIZON_FLAT_TOL and excursion < HORIZON_FLAT_TOL \
            and dip < HORIZON_FLAT_TOL:
        out["behaviour"] = "flat"
    elif (np.any(d > 0) and np.any(d < 0)) and (excursion > HORIZON_FLAT_TOL
                                                 and dip > HORIZON_FLAT_TOL):
        out["behaviour"] = "nonmono"
    elif out["rel_change"] > 0:
        out["behaviour"] = "rising"
    else:
        out["behaviour"] = "falling"
    return out


# --- functions whose class is forced by the registry bounds ----------------
# The 14 forms whose registry BOUNDS force the exact limit class (review B2).
# gen_hamann (c <= 0, d > 0) and double_gompertz (b < 0, c > 0) are forced
# exactly; a fit that parks c or b next to zero is still class D in the limit,
# and its finite-horizon behaviour (which may be a plateau or a power law over
# the window) is reported by horizon_behaviour(), not by relabelling the class
# (review 2026-09-05 item 6).  gen_hamann's c = 0 wall is the one exception:
# ON the wall the exponential is absent and the limit is the power-law branch.
FORCED_CLASS = {"mm", "neg_exp", "hill", "logistic", "gompertz", "weibull",
                "hamel", "f", "gamma_peak", "gumbel", "planck",
                "lognormal_peak", "gen_hamann", "double_gompertz",
                "gen_planck", "hill_survival", "weibull_survival"}


# ===========================================================================
# Nominal x realised over the archive  (review B2/B3: fit_classes.csv)
# ===========================================================================

_ARCHIVE_CSV = None          # resolved lazily to avoid an import-time file read
_FIT_CLASSES = None          # cached DataFrame


def _archive_path():
    import os
    from config import RESULTS_DIR
    return os.path.join(RESULTS_DIR, "archive", "best_ever.csv")


def fit_classes(v2_only: bool = True, force: bool = False):
    """DataFrame (dataset_id, func_name, nominal, realised, note, x_max).

    One row per converged archive fit.  `nominal` is CLASS_OF[func]; `realised`
    is class_of_fit() on that row's own fitted parameters.
    """
    global _FIT_CLASSES
    import pandas as pd
    if _FIT_CLASSES is None or force:
        from config import CORPUS_V2_SET
        from fit_all import load_dataset
        arc = pd.read_csv(_archive_path())
        xmax, xmin, yrange, yabsmax, ynonneg = {}, {}, {}, {}, {}
        rows = []
        # A curve whose file is absent (the LMAPF curve withheld from the
        # public release, whose archive parameters are blanked there) keeps
        # the classification stored in fit_classes.csv instead of becoming
        # "unclassifiable".  Never used while every corpus file is present.
        import os
        stored_path = os.path.join(os.path.dirname(os.path.dirname(_archive_path())),
                                   "analysis", "fit_classes.csv")
        stored = None
        for _, r in arc.iterrows():
            ds = int(r["dataset_id"])
            fn = str(r["func_name"])
            if fn not in FUNCTION_MAP:
                continue
            if ds not in xmax:
                try:
                    x, _y = load_dataset(ds)
                    xmax[ds] = float(np.max(x))
                    xmin[ds] = float(np.min(x))
                    yrange[ds] = float(np.max(_y) - np.min(_y))
                    yabsmax[ds] = float(np.max(np.abs(_y)))
                    ynonneg[ds] = bool(np.min(_y) >= 0)
                except FileNotFoundError:
                    xmax[ds] = None                 # withheld curve, see above
                except Exception:
                    xmax[ds] = np.nan
            if xmax[ds] is None:
                if stored is None:
                    stored = (pd.read_csv(stored_path) if os.path.exists(stored_path)
                              else pd.DataFrame(columns=["dataset_id", "func_name"]))
                hit = stored[(stored.dataset_id == ds) & (stored.func_name == fn)]
                if len(hit):
                    rows.append(hit.iloc[0].to_dict())
                continue
            cols = [f"p_{q}" for q in FUNCTION_MAP[fn].param_names]
            if not all(c in arc.columns for c in cols):
                continue
            vals = [r[c] for c in cols]
            conv = str(r.get("converged", "")).strip().lower() in ("true", "1", "yes")
            try:
                cls, note = class_of_fit_detail(fn, vals, xmax[ds], xmin.get(ds))
            except Exception:
                cls, note = CLASS_OF[fn], "unclassifiable"
            poles = pole_locations(fn, vals) if fn in ("gunther", "hayes") else []
            # next-decade behaviour: the stated horizon [x_max, 10 x_max]
            hz = {"behaviour": "", "rel_change": np.nan}
            if conv and np.isfinite(xmax[ds]) and xmax[ds] > 0:
                try:
                    hz = horizon_behaviour(fn, vals, xmax[ds], 10.0 * xmax[ds],
                                           yrange.get(ds, np.nan),
                                           y_absmax=yabsmax.get(ds),
                                           y_nonneg=ynonneg.get(ds, True))
                except Exception:
                    pass
            rows.append({"dataset_id": ds, "func_name": fn,
                         "converged": conv, "x_max": xmax[ds],
                         "nominal": CLASS_OF[fn], "realised": cls, "note": note,
                         "pole_x": (poles[0] if poles else np.nan),
                         "horizon_10x": hz["behaviour"],
                         "horizon_10x_rel_change": hz["rel_change"],
                         "in_corpus_v2": ds in CORPUS_V2_SET})
        _FIT_CLASSES = pd.DataFrame(rows)
    df = _FIT_CLASSES
    return df[df.in_corpus_v2 & df.converged].copy() if v2_only else df.copy()


def condition_counts() -> dict:
    """Archive-derived counts cited in the `conditions` strings (review B3).

    Every count is over the CONVERGED fits of the frozen v2 corpus, so the
    library table can never again quote a stale "18 of 34".
    """
    import pandas as pd
    df = fit_classes(v2_only=True)
    n_ds = int(df.dataset_id.nunique())

    def _cnt(func, pred):
        g = df[df.func_name == func]
        return int(sum(pred(r) for _, r in g.iterrows()))

    return {
        "N_V2":                str(n_ds),
        "RICHARDS_KNEG":       str(_cnt("richards", lambda r: r.realised == "D")),
        "HAMANN_CNEG":         str(_cnt("hamann", lambda r: r.realised == "D")),
        "POWERLAW_BNEG":       str(_cnt("power_law", lambda r: r.realised == "C")),
        "LOGLINEAR_ANEG":      str(_cnt("log_linear", lambda r: r.realised == "F-")),
        "G_BNEG":              str(_cnt("g", lambda r: r.realised == "F-")),
        "ELECTROLYTE2_CNEG":   str(_cnt("electrolyte2", lambda r: r.realised == "F+")),
        "DOUBLEPOWER_CGTB":    str(_cnt("double_power", lambda r: r.realised == "C")),
        "DOUBLEPOWER_BGTC":    str(_cnt("double_power", lambda r: r.realised == "A")),
        "GUNTHER_POLE":        str(_cnt("gunther", lambda r: r.realised == "P")),
        "SQRTAFFINE_EDGE":     str(_cnt("sqrt_affine", lambda r: r.realised == "X")),
        "GENHAMANN_EFF_A":     str(_cnt("gen_hamann", lambda r: r.realised == "A")),
    }


def fill_counts(txt: str) -> str:
    """Fill <<COUNT>> placeholders in an Asymptotic field from the archive."""
    if "<<" not in txt:
        return txt
    for key, val in condition_counts().items():
        txt = txt.replace(f"<<{key}>>", val)
    return txt


def conditions_text(func_name: str) -> str:
    """`conditions` with its <<COUNT>> placeholders filled from the archive.

    Table builders must call this (and warning_text) instead of reading the
    dataclass fields directly; that is what keeps the counts from going stale
    (review B3: "richards k<0 on 18 of 34" had drifted to 16 of 32).
    """
    return fill_counts(ASYMPTOTICS[func_name].conditions)


def warning_text(func_name: str) -> str:
    """`warning` with its <<COUNT>> placeholders filled from the archive."""
    return fill_counts(ASYMPTOTICS[func_name].warning)


def write_fit_classes(out_path: str | None = None) -> str:
    """Write results/analysis/fit_classes.csv and print the confusion table.

    This table replaces the paper's claim that the large-N classes are "forced
    ... verified against the registry bounds" (review B2): for the functions
    outside FORCED_CLASS the class is a property of the fit, and this file says
    which branch each fit actually landed on.
    """
    import os
    import pandas as pd
    from config import RESULTS_DIR
    if out_path is None:
        out_path = os.path.join(RESULTS_DIR, "analysis", "fit_classes.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df = fit_classes(v2_only=False)
    df.to_csv(out_path, index=False, float_format="%.6g")

    v2 = fit_classes(v2_only=True)
    conf = pd.crosstab(v2["nominal"], v2["realised"])
    n_moved = int((v2.nominal != v2.realised).sum())
    forced = sorted(FORCED_CLASS)
    free = sorted(set(FUNCTION_MAP) - FORCED_CLASS)
    print("=" * 72)
    print(f"Realised asymptotic class per fit  ({len(v2)} converged v2 fits, "
          f"{v2.dataset_id.nunique()} datasets)")
    print("=" * 72)
    print(conf.to_string())
    print(f"\n  nominal == realised : {len(v2) - n_moved}/{len(v2)} "
          f"({100*(len(v2)-n_moved)/max(len(v2),1):.0f}%)")
    print(f"  class forced by the registry bounds: {len(forced)}/"
          f"{len(FUNCTION_MAP)} functions ({', '.join(forced)})")
    print(f"  class decided by the fit           : {len(free)}/"
          f"{len(FUNCTION_MAP)} functions ({', '.join(free)})")
    print("\n  Per-function branch counts (converged v2 fits):")
    for fn in sorted(FUNCTION_MAP):
        g = v2[v2.func_name == fn]
        if g.empty:
            continue
        vc = g.realised.value_counts().to_dict()
        star = " " if fn in FORCED_CLASS else "*"
        print(f"   {star}{fn:16s} nominal {CLASS_OF[fn]:2s} -> "
              + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items())))
    print(f"\nWrote {out_path}")
    return out_path


if __name__ == "__main__":
    write_fit_classes()
    print("\nArchive-derived condition counts:")
    for k, v in condition_counts().items():
        print(f"  {k:22s} {v}")
