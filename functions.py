"""
functions.py — Function registry for scalability fitting.

To add a new function:
  1. Define the Python callable: my_func(x, param1, param2, ...)
  2. Add default p0 to config.DEFAULT_P0
  3. Optionally add bounds to config.PARAM_BOUNDS and config.DE_BOUNDS
  4. Append a FitFunction instance to FUNCTION_REGISTRY

That is all — the fitting loop, plots, and CSV output pick it up automatically.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional
import numpy as np


# ---------------------------------------------------------------------------
# FitFunction dataclass
# ---------------------------------------------------------------------------

@dataclass
class FitFunction:
    """
    Complete specification of one fittable function.

    This is the atom for the fitting loop and for any future
    symbolic-regression / genetic programming layer.

    Attributes
    ----------
    name : str
        Unique key used in filenames and CSV columns.
    display_name : str
        Human-readable name for plot titles and tables.
    func : Callable
        The function: func(x, *params) -> np.ndarray.
        Must accept numpy arrays and return numpy arrays.
        Use np.nan (not raise) for domain violations.
    param_names : list[str]
        Ordered list of parameter names (must match func signature).
    n_params : int
        Number of free parameters k (used in AIC/BIC/chi²).
    default_p0_key : str
        Key into config.DEFAULT_P0.
    bounds : tuple or None
        (lower_bounds, upper_bounds) for scipy curve_fit / TRF.
        None → Levenberg-Marquardt (unconstrained).
    formula : str
        Human-readable formula string for annotations.
    primitives : list[str]
        Mathematical building blocks (for future GP vocabulary).
    linear_bases : list or None
        If not None, the function is linear in its parameters.
        Each element is a callable basis(x) -> array.
        fit_one will use numpy.linalg.lstsq instead of curve_fit.
        Order must match param_names.
    requires_positive_x : bool
        If True, prepare_xy filters x <= 0 before fitting.
    """
    name: str
    display_name: str
    func: Callable
    param_names: list
    n_params: int
    default_p0_key: str
    bounds: Optional[tuple] = None
    formula: str = ""
    primitives: list = field(default_factory=list)
    linear_bases: Optional[list] = None
    requires_positive_x: bool = False


# ---------------------------------------------------------------------------
# Function implementations
# All use numpy and return nan (not raise) for domain violations.
# ---------------------------------------------------------------------------

def gunther(x, a1, b1, c1):
    """Universal Scalability Law (Gunther).
    c1·x / (1 + a1·(x-1) + b1·x·(x-1))
    """
    denom = 1.0 + a1 * (x - 1.0) + b1 * x * (x - 1.0)
    return np.where(np.abs(denom) > 1e-300, c1 * x / denom, np.nan)


def hamann(x, a2, b2, c2):
    """Hamann power-exponential.
    a2·x^b2·exp(c2·x)
    x must be positive (x^b2 is undefined for x<=0 when b2 is non-integer).
    """
    x_safe = np.where(x > 0, x, np.nan)
    return a2 * x_safe**b2 * np.exp(c2 * x_safe)


def hamel(x, a3, b3):
    """Hamel saturating function.
    (1 - exp(-a3·x²)) / (b3·x)
    Undefined at x=0; caller must filter x<=0 before passing.
    """
    x_safe = np.where(x > 0, x, np.nan)
    return (1.0 - np.exp(-a3 * x_safe * x_safe)) / (b3 * x_safe)


def electrolyte(x, a4, b4):
    """Electrolyte / Debye-Hückel inspired.
    a4·x - b4·x^(3/2)
    """
    return a4 * x - b4 * x * np.sqrt(np.abs(x))


def electrolyte2(x, a5, b5, c5):
    """Extended electrolyte with quadratic term.
    a5·x - b5·x^(3/2) - c5·x²
    """
    return a5 * x - b5 * x * np.sqrt(np.abs(x)) - c5 * x * x


def hayes(x, a6, b6):
    """Hayes rational function.
    x / (a6 + b6·x²)
    """
    denom = a6 + b6 * x * x
    return np.where(np.abs(denom) > 1e-300, x / denom, np.nan)


def f_func(x, a7, b7):
    """Peaked decay (Amdahl-like with exponential suppression).
    a7·x·exp(-b7·x)
    Also known as the gamma / Erlang shape.
    """
    return a7 * x * np.exp(-b7 * x)


def g_func(x, a8, b8, c8):
    """Mixed-power linear model.
    a8·√x + b8·x + c8
    This is LINEAR in parameters → solved exactly via lstsq; no restarts needed.
    """
    return a8 * np.sqrt(np.abs(x)) + b8 * x + c8


def gumbel(x, beta, mu, c9):
    """Scaled / shifted Gumbel PDF.
    (c9/β) · exp(-(x-μ)/β) · exp(-exp(-(x-μ)/β))
    Requires beta > 0.
    """
    z = (x - mu) / np.where(np.abs(beta) > 1e-300, beta, np.nan)
    return (c9 / beta) * np.exp(-z) * np.exp(-np.exp(-z))


# ---------------------------------------------------------------------------
# New candidates
# ---------------------------------------------------------------------------

def linear(x, lam):
    """Ideal linear scaling.  f(x) = λ·x"""
    return lam * x


def power_law(x, a, b):
    """Power law.  f(x) = a·x^b   (requires x > 0)"""
    x_safe = np.where(x > 0, x, np.nan)
    return a * x_safe ** b


def amdahl(x, sigma, alpha):
    """Amdahl's Law.  f(x) = σ·x / (1 + α·(x-1))
    σ: single-unit throughput, α: serial fraction in [0,1].
    Monotone-saturating; special case of Gunther with b1=0.
    """
    denom = 1.0 + alpha * (x - 1.0)
    return np.where(np.abs(denom) > 1e-300, sigma * x / denom, np.nan)


def michaelis_menten(x, a, b):
    """Michaelis-Menten / Monod saturation.  f(x) = a·x / (b + x)
    a: maximum performance (Vmax), b: half-saturation constant (Km).
    """
    denom = b + x
    return np.where(np.abs(denom) > 1e-300, a * x / denom, np.nan)


def neg_exp(x, a, b):
    """Negative-exponential saturation.  f(x) = a·(1 − e^(−b·x))
    Saturates at a; simplest bounded-growth model.
    """
    return a * (1.0 - np.exp(-b * x))


def log_linear(x, a, b):
    """Log-linear.  f(x) = a·ln(x) + b   (requires x > 0)
    Logarithmic growth; arises in consensus/gossip protocols (O(log n) rounds).
    Linear in parameters → solved by lstsq.
    """
    x_safe = np.where(x > 0, x, np.nan)
    return a * np.log(x_safe) + b


def hill(x, a, b, n):
    """Hill / generalised Michaelis-Menten.  f(x) = a·x^n / (b^n + x^n)
    n=1: hyperbolic saturation (=MM); n>1: sigmoidal cooperativity.
    Requires x > 0.
    """
    x_safe = np.where(x > 0, x, np.nan)
    xn = x_safe ** n
    bn = b ** n
    return np.where(np.abs(bn + xn) > 1e-300, a * xn / (bn + xn), np.nan)


def logistic(x, L, k, x0):
    """Logistic (sigmoid).  f(x) = L / (1 + e^(−k·(x−x0)))
    L: upper asymptote, k: growth rate, x0: inflection point.
    Fills the S-shaped gap in the original function set.
    """
    return L / (1.0 + np.exp(-k * (x - x0)))


def gompertz(x, a, b, c):
    """Gompertz growth.  f(x) = a · exp(−b · e^(−c·x))
    Asymmetric sigmoid (slower right tail); common in adoption models.
    a: upper asymptote, b: displacement, c: growth rate.
    """
    return a * np.exp(-b * np.exp(-c * x))


def weibull_sat(x, a, b, c):
    """Weibull saturation.  f(x) = a · (1 − e^(−(x/b)^c))
    c<1: fast initial rise then slow saturation;
    c>1: slow start then rapid rise (sigmoidal);
    c=1: negative exponential (=neg_exp with b=1/rate).
    """
    return a * (1.0 - np.exp(-(x / np.where(np.abs(b) > 1e-300, b, np.nan)) ** c))


def quad_peak(x, a, b, c):
    """Quadratic peak.  f(x) = a + b·x + c·x²
    Unimodal when c < 0 (downward parabola); simplest polynomial that peaks.
    Linear in parameters → solved by lstsq.
    """
    return a + b * x + c * x * x


# ---------------------------------------------------------------------------
# Result 2 next-generation functions
# ---------------------------------------------------------------------------

def double_power(x, a, b, K, c):
    """Double power law: a·x^b / (1 + (x/K)^c).

    Nests: hayes (b=1, c=2), mm (b=1, c=1), power_law (K→∞), threshold (c→∞).
    """
    with np.errstate(all="ignore"):
        out = a * x ** b / (1.0 + (x / K) ** c)
    return np.where(np.isfinite(out), out, np.nan)


def gen_hamann(x, a, b, c, d):
    """Generalised hamann: a·x^b·exp(c·x^d).

    Nests: hamann (d=1), peaked-decay f (b=1, d=1).
    d<1 → sub-linear interference; d>1 → super-linear (cascade failures).
    """
    with np.errstate(all="ignore"):
        out = a * x ** b * np.exp(c * x ** d)
    return np.where(np.isfinite(out), out, np.nan)


def planck_form(x, a, b, c):
    """Planck-form: a·x^b / (exp(c·x) − 1).

    Nests: power_law (c→0), hamann (c·x ≫ 1).
    c encodes the onset-of-overhead scale 1/c.
    """
    with np.errstate(all="ignore"):
        out = a * x ** b / (np.exp(c * x) - 1.0)
    return np.where(np.isfinite(out), out, np.nan)


# ---------------------------------------------------------------------------
# Result 3 — additional candidates
# ---------------------------------------------------------------------------

def richards(x, L, k, x0, nu):
    """Richards / generalised logistic: L / (1 + exp(−k·(x−x0)))^nu.

    nu=1 → standard logistic; nu≠1 → asymmetric sigmoid.
    Nests logistic (nu=1), allows skewed inflection regions.
    """
    with np.errstate(all="ignore"):
        out = L / (1.0 + np.exp(-k * (x - x0))) ** nu
    return np.where(np.isfinite(out), out, np.nan)


def lognormal_peak(x, a, mu, sigma):
    """Log-normal peak: a·exp(−(ln x − μ)² / (2σ²)).

    Requires x > 0. Peak at x = exp(μ) (there is no 1/x factor, so this is
    NOT the mode exp(μ − σ²) of the lognormal density), right-skewed tail.
    Complements Gumbel and double_power for asymmetric rise-then-fall data.
    """
    with np.errstate(all="ignore"):
        x_safe = np.where(x > 0, x, np.nan)
        out = a * np.exp(-(np.log(x_safe) - mu) ** 2 / (2.0 * sigma ** 2))
    return np.where(np.isfinite(out), out, np.nan)


def sqrt_affine(x, a, b, c, d):
    """Shifted-sqrt growth: (a + sqrt(b + c·x))·(d + x).

    Discovered by the symbolic-regression pilot (docs/RESULTS_SR.md, ds05):
    ~x^1.5 growth like electrolyte's x^(3/2) term, but with an inner shift b
    and free offsets a, d that the fixed-power families cannot express.
    Domain: b + c·x >= 0 (nan outside, per library convention).
    """
    inner = b + c * x
    s = np.sqrt(np.where(inner >= 0, inner, np.nan))
    return (a + s) * (d + x)


def double_gompertz(x, a, b, c):
    """Double-exponential collapse: a·exp(b·e^(e^(c·x))), b < 0.

    Discovered by the symbolic-regression pilot (docs/RESULTS_SR.md,
    toy_sharp_onset): a Gompertz whose clock itself runs exponentially —
    the collapse sharpens doubly exponentially. With 3 parameters it
    outperformed every library sigmoid on the station-bottleneck toy.
    Left plateau a·e^b for c·x << 0 (e^(c·x) → 0, e^(e^(c·x)) → 1); drops to 0
    once e^(c·x) ~ ln(1/|b|).  Mathematical limit for x → ∞ with b < 0, c > 0
    is always 0, however small |b| is (asymptotics.limit_class).
    """
    inner = np.exp(np.exp(c * x))          # overflow -> inf; b<0 => exp -> 0
    return a * np.exp(b * inner)


def gen_lamb_oseen(x, a, b, K, d):
    """Generalized Lamb-Oseen: a·x^b·(1 − e^(−u))/u with u = (x/K)^d.

    Arithmetic mean of the retained rates e^(−z·u) over a susceptibility z
    uniform on [0, 1] (parallel tasks whose outputs add; note
    susceptibility_approach/interference-and-scalability.pdf, candidate A).
    Small x: a·x^b.  Large x: a·K^d·x^(b−d), so a unique maximum iff 0<b<d.
    Nests hamel (b=1, d=2) and weibull (b=d).
    """
    with np.errstate(all="ignore"):
        u = (x / K) ** d
        frac = np.where(u < 1e-8, 1.0 - 0.5 * u, -np.expm1(-u) / u)
        out = a * x ** b * frac
    return np.where(np.isfinite(out), out, np.nan)


def gen_planck(x, a, b, K, d):
    """Generalized Planck: a·x^b·u/(e^u − 1) with u = (x/K)^d.

    Harmonic mean of the retained rates e^(−z·u) over z uniform on [0, 1]
    (equal amounts of work processed in sequence; candidate H of the note).
    Small x: a·x^b.  Large x: a·x^(b+d)·K^(−d)·e^(−u): one peak for all
    b, d > 0.  Nests planck (d=1, b = b_planck − 1, K = 1/c).
    """
    with np.errstate(all="ignore"):
        u = (x / K) ** d
        frac = np.where(u < 1e-8, 1.0 - 0.5 * u, u / np.expm1(np.minimum(u, 700.0)))
        frac = np.where(u > 700.0, 0.0, frac)
        out = a * x ** b * frac
    return np.where(np.isfinite(out), out, np.nan)


def hill_survival(x, C, b, K, d, L):
    """Hill activation x survival: C·s/(1+s)·e^(−t), s=(x/K)^b, t=(x/L)^d.

    Accessibility X ~ Exp(1) to useful partners (Hill factor) times a fixed
    exposure to disruption (stretched exponential); note
    susceptibility_approach/susceptibility-and-controller-design.pdf, sec. 2.
    Small x: C·(x/K)^b.  Large x: C·e^(−(x/L)^d).  Five parameters.
    """
    with np.errstate(all="ignore"):
        s_log = b * np.log(x / K)
        act = 0.5 * (1.0 + np.tanh(0.5 * s_log))            # = s/(1+s), stable
        out = C * act * np.exp(-(x / L) ** d)
    return np.where(np.isfinite(out), out, np.nan)


def weibull_survival(x, C, b, K, d, L):
    """Weibull activation x survival: C·(1 − e^(−s))·e^(−t), s=(x/K)^b, t=(x/L)^d.

    Fixed accessibility X = 1 in the controller-design note (sec. 2).
    Nests nothing in the registry exactly (L -> inf gives weibull only as a
    limit).  Five parameters.
    """
    with np.errstate(all="ignore"):
        act = -np.expm1(-(x / K) ** b)
        out = C * act * np.exp(-(x / L) ** d)
    return np.where(np.isfinite(out), out, np.nan)


def broken_power(x, A, x0, p, q):
    """Broken power law: A·(x/x0)^p below x0, A·(x/x0)^(−q) from x0 on.

    A sharp switch between two limiting factors; p = q = 1 is min(a·x, b/x).
    Suggested by symbolic regression (eqfind, 29 Dec 2026) on v1 ds30, i.e.
    chosen after seeing the corpus.  q < 0 keeps growing after the break.
    Nests power_law (q = −p).
    """
    with np.errstate(all="ignore"):
        u = np.asarray(x, dtype=float) / x0
        out = A * np.where(u < 1, u ** p, u ** (-q))
    return np.where(np.isfinite(out), out, np.nan)


def floor_double_power(x, y0, a, b, K, c):
    """Constant + double power law: y0 + a·x^b / (1 + (x/K)^c), y0 >= 0.

    y0 is the value at x -> 0 and, when c > b, also the limit at x -> inf.
    Suggested by symbolic regression (eqfind, 29 Dec 2026) on v1 ds28, i.e.
    chosen after seeing the corpus.  Five parameters.  Nests double_power
    (y0 = 0).
    """
    with np.errstate(all="ignore"):
        out = y0 + a * x ** b / (1.0 + (x / K) ** c)
    return np.where(np.isfinite(out), out, np.nan)


def gamma_peak(x, a, b, c):
    """Gamma-shaped peak: a·x^b·exp(−c·x).

    Generalises f_func (which fixes b=1). Peak at x = b/c, height a·(b/c)^b·e^(−b).
    b controls left-flank steepness; c controls right-tail decay rate.
    """
    with np.errstate(all="ignore"):
        out = a * x ** b * np.exp(-c * x)
    return np.where(np.isfinite(out), out, np.nan)


# ---------------------------------------------------------------------------
# Linear basis functions (named, not lambdas, so they are picklable)
# ---------------------------------------------------------------------------

def _b_x(x):       return x.copy()
def _b_ones(x):    return np.ones_like(x)
def _b_sqrt(x):    return np.sqrt(np.abs(x))
def _b_neg_x32(x): return -x * np.sqrt(np.abs(x))    # electrolyte: −x^(3/2) term
def _b_neg_x2(x):  return -x * x                     # electrolyte2: −x² term
def _b_logx(x):    return np.log(np.where(x > 0, x, np.nan))
def _b_x2(x):      return x ** 2


# ---------------------------------------------------------------------------
# Function Registry
# ---------------------------------------------------------------------------
# Order here controls the subplot position in the 3×3 summary grid.
# Import bounds lazily to avoid circular imports.

def _make_registry():
    from config import PARAM_BOUNDS
    return [
        FitFunction(
            name="gunther",
            display_name="Gunther (USL)",
            func=gunther,
            param_names=["a1", "b1", "c1"],
            n_params=3,
            default_p0_key="gunther",
            bounds=PARAM_BOUNDS["gunther"],
            formula="c1·x / (1 + a1·(x-1) + b1·x·(x-1))",
            primitives=["linear", "quadratic", "rational"],
        ),
        FitFunction(
            name="hamann",
            display_name="Interference (= Gamma Peak)",
            func=hamann,
            param_names=["a2", "b2", "c2"],
            n_params=3,
            default_p0_key="hamann",
            bounds=PARAM_BOUNDS["hamann"],
            formula="a2·x^b2·exp(c2·x)",
            primitives=["power", "exponential"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="hamel",
            display_name="Lamb-Oseen",
            func=hamel,
            param_names=["a3", "b3"],
            n_params=2,
            default_p0_key="hamel",
            bounds=PARAM_BOUNDS["hamel"],
            formula="(1 − exp(−a3·x²)) / (b3·x)",
            primitives=["exponential", "rational"],
        ),
        FitFunction(
            name="electrolyte",
            display_name="Kohlrausch",
            func=electrolyte,
            param_names=["a4", "b4"],
            n_params=2,
            default_p0_key="electrolyte",
            bounds=PARAM_BOUNDS["electrolyte"],
            formula="a4·x − b4·x^(3/2)",
            primitives=["linear", "power"],
            # linear in (a4, b4): solved exactly by least squares, like g /
            # quad_peak (review 2026-09-05 item 14)
            linear_bases=[_b_x, _b_neg_x32],
        ),
        FitFunction(
            name="electrolyte2",
            display_name="Extended Kohlrausch",
            func=electrolyte2,
            param_names=["a5", "b5", "c5"],
            n_params=3,
            default_p0_key="electrolyte2",
            bounds=PARAM_BOUNDS["electrolyte2"],
            formula="a5·x − b5·x^(3/2) − c5·x²",
            primitives=["linear", "power", "quadratic"],
            linear_bases=[_b_x, _b_neg_x32, _b_neg_x2],
        ),
        FitFunction(
            name="hayes",
            display_name="Hayes",
            func=hayes,
            param_names=["a6", "b6"],
            n_params=2,
            default_p0_key="hayes",
            bounds=PARAM_BOUNDS["hayes"],
            formula="x / (a6 + b6·x²)",
            primitives=["rational", "quadratic"],
        ),
        FitFunction(
            name="f",
            display_name="Gamma Decay",
            func=f_func,
            param_names=["a7", "b7"],
            n_params=2,
            default_p0_key="f",
            bounds=PARAM_BOUNDS["f"],
            formula="a7·x·exp(−b7·x)",
            primitives=["linear", "exponential"],
        ),
        FitFunction(
            name="g",
            display_name="Mixed Powers",
            func=g_func,
            param_names=["a8", "b8", "c8"],
            n_params=3,
            default_p0_key="g",
            bounds=PARAM_BOUNDS["g"],
            formula="a8·√x + b8·x + c8",
            primitives=["sqrt", "linear", "constant"],
            linear_bases=[_b_sqrt, _b_x, _b_ones],
        ),
        FitFunction(
            name="gumbel",
            display_name="Gumbel",
            func=gumbel,
            param_names=["beta", "mu", "c9"],
            n_params=3,
            default_p0_key="gumbel",
            bounds=PARAM_BOUNDS["gumbel"],
            formula="(c9/β)·exp(−(x−μ)/β)·exp(−exp(−(x−μ)/β))",
            primitives=["exponential", "shifted"],
        ),
        # ---- New candidates ------------------------------------------------
        FitFunction(
            name="linear",
            display_name="Linear",
            func=linear,
            param_names=["lam"],
            n_params=1,
            default_p0_key="linear",
            bounds=PARAM_BOUNDS["linear"],
            formula="λ·x",
            primitives=["linear"],
            linear_bases=[_b_x],
        ),
        FitFunction(
            name="power_law",
            display_name="Power Law",
            func=power_law,
            param_names=["a", "b"],
            n_params=2,
            default_p0_key="power_law",
            bounds=PARAM_BOUNDS["power_law"],
            formula="a·x^b",
            primitives=["power"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="amdahl",
            display_name="Amdahl",
            func=amdahl,
            param_names=["sigma", "alpha"],
            n_params=2,
            default_p0_key="amdahl",
            bounds=PARAM_BOUNDS["amdahl"],
            formula="σ·x / (1 + α·(x−1))",
            primitives=["linear", "rational"],
        ),
        FitFunction(
            name="mm",
            display_name="Michaelis-Menten",
            func=michaelis_menten,
            param_names=["a", "b"],
            n_params=2,
            default_p0_key="mm",
            bounds=PARAM_BOUNDS["mm"],
            formula="a·x / (b + x)",
            primitives=["linear", "rational"],
        ),
        FitFunction(
            name="neg_exp",
            display_name="Exponential Saturation",
            func=neg_exp,
            param_names=["a", "b"],
            n_params=2,
            default_p0_key="neg_exp",
            bounds=PARAM_BOUNDS["neg_exp"],
            formula="a·(1 − e^(−b·x))",
            primitives=["exponential", "constant"],
        ),
        FitFunction(
            name="log_linear",
            display_name="Log-Linear",
            func=log_linear,
            param_names=["a", "b"],
            n_params=2,
            default_p0_key="log_linear",
            bounds=PARAM_BOUNDS["log_linear"],
            formula="a·ln(x) + b",
            primitives=["log", "constant"],
            linear_bases=[_b_logx, _b_ones],
            requires_positive_x=True,
        ),
        FitFunction(
            name="hill",
            display_name="Hill",
            func=hill,
            param_names=["a", "b", "n"],
            n_params=3,
            default_p0_key="hill",
            bounds=PARAM_BOUNDS["hill"],
            formula="a·x^n / (b^n + x^n)",
            primitives=["power", "rational"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="logistic",
            display_name="Logistic",
            func=logistic,
            param_names=["L", "k", "x0"],
            n_params=3,
            default_p0_key="logistic",
            bounds=PARAM_BOUNDS["logistic"],
            formula="L / (1 + e^(−k·(x−x0)))",
            primitives=["exponential", "shifted"],
        ),
        FitFunction(
            name="gompertz",
            display_name="Gompertz",
            func=gompertz,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="gompertz",
            bounds=PARAM_BOUNDS["gompertz"],
            formula="a·exp(−b·e^(−c·x))",
            primitives=["exponential", "shifted"],
        ),
        FitFunction(
            name="weibull",
            display_name="Weibull",
            func=weibull_sat,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="weibull",
            bounds=PARAM_BOUNDS["weibull"],
            formula="a·(1 − e^(−(x/b)^c))",
            primitives=["exponential", "power"],
        ),
        FitFunction(
            name="quad_peak",
            display_name="Quadratic",
            func=quad_peak,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="quad_peak",
            bounds=PARAM_BOUNDS["quad_peak"],
            formula="a + b·x + c·x²",
            primitives=["constant", "linear", "quadratic"],
            linear_bases=[_b_ones, _b_x, _b_x2],
        ),
        # --- Result 3 — asymmetric sigmoid and peak candidates ---
        FitFunction(
            name="richards",
            display_name="Richards",
            func=richards,
            param_names=["L", "k", "x0", "nu"],
            n_params=4,
            default_p0_key="richards",
            bounds=PARAM_BOUNDS["richards"],
            formula="L / (1 + e^(−k·(x−x0)))^nu",
            primitives=["exponential", "shifted", "power"],
        ),
        FitFunction(
            name="lognormal_peak",
            display_name="Lognormal Peak",
            func=lognormal_peak,
            param_names=["a", "mu", "sigma"],
            n_params=3,
            default_p0_key="lognormal_peak",
            bounds=PARAM_BOUNDS["lognormal_peak"],
            formula="a·exp(−(ln x − μ)² / (2σ²))",
            primitives=["log", "exponential"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="gamma_peak",
            display_name="Gamma Peak",
            func=gamma_peak,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="gamma_peak",
            bounds=PARAM_BOUNDS["gamma_peak"],
            formula="a·x^b·exp(−c·x)",
            primitives=["power", "exponential"],
            requires_positive_x=True,
        ),
        # --- Result 2 next-generation candidates ---
        FitFunction(
            name="double_power",
            display_name="Double Power",
            func=double_power,
            param_names=["a", "b", "K", "c"],
            n_params=4,
            default_p0_key="double_power",
            bounds=PARAM_BOUNDS["double_power"],
            formula="a·x^b / (1 + (x/K)^c)",
            primitives=["power", "rational"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="gen_hamann",
            display_name="Generalized Interference",
            func=gen_hamann,
            param_names=["a", "b", "c", "d"],
            n_params=4,
            default_p0_key="gen_hamann",
            bounds=PARAM_BOUNDS["gen_hamann"],
            formula="a·x^b·exp(c·x^d)",
            primitives=["power", "exponential"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="planck",
            display_name="Planck-form",
            func=planck_form,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="planck",
            bounds=PARAM_BOUNDS["planck"],
            formula="a·x^b / (exp(c·x) − 1)",
            primitives=["power", "exponential"],
            requires_positive_x=True,
        ),
        # --- SR-discovered candidates (Phase 4.3, docs/RESULTS_SR.md) ---
        FitFunction(
            name="sqrt_affine",
            display_name="Sqrt-Affine",
            func=sqrt_affine,
            param_names=["a", "b", "c", "d"],
            n_params=4,
            default_p0_key="sqrt_affine",
            bounds=PARAM_BOUNDS["sqrt_affine"],
            formula="(a + √(b + c·x))·(d + x)",
            primitives=["sqrt", "linear", "constant"],
        ),
        FitFunction(
            name="double_gompertz",
            display_name="Double Gompertz",
            func=double_gompertz,
            param_names=["a", "b", "c"],
            n_params=3,
            default_p0_key="double_gompertz",
            bounds=PARAM_BOUNDS["double_gompertz"],
            formula="a·exp(b·e^(e^(c·x)))",
            primitives=["exponential", "double-exponential"],
        ),
        # Heterogeneous-interference candidates (Dec 2026): power means of
        # e^(-z u) over z ~ U[0,1].  Appended LAST so that the per-pair RNG
        # streams (seeded with the registry index) of the 28 earlier forms
        # do not change.
        FitFunction(
            name="gen_lamb_oseen",
            display_name="Generalized Lamb-Oseen",
            func=gen_lamb_oseen,
            param_names=["a", "b", "K", "d"],
            n_params=4,
            default_p0_key="gen_lamb_oseen",
            bounds=PARAM_BOUNDS["gen_lamb_oseen"],
            formula="a·x^b·(1 − e^(−(x/K)^d))/(x/K)^d",
            primitives=["power", "exponential", "rational"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="gen_planck",
            display_name="Generalized Planck",
            func=gen_planck,
            param_names=["a", "b", "K", "d"],
            n_params=4,
            default_p0_key="gen_planck",
            bounds=PARAM_BOUNDS["gen_planck"],
            formula="a·x^b·(x/K)^d/(e^((x/K)^d) − 1)",
            primitives=["power", "exponential", "rational"],
            requires_positive_x=True,
        ),
        # Activation x survival (controller-design note, Dec 2026): FIVE
        # parameters, the only k=5 forms in the registry.
        FitFunction(
            name="hill_survival",
            display_name="Hill activation × survival",
            func=hill_survival,
            param_names=["C", "b", "K", "d", "L"],
            n_params=5,
            default_p0_key="hill_survival",
            bounds=PARAM_BOUNDS["hill_survival"],
            formula="C·(x/K)^b/(1 + (x/K)^b)·e^(−(x/L)^d)",
            primitives=["power", "rational", "exponential"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="weibull_survival",
            display_name="Weibull activation × survival",
            func=weibull_survival,
            param_names=["C", "b", "K", "d", "L"],
            n_params=5,
            default_p0_key="weibull_survival",
            bounds=PARAM_BOUNDS["weibull_survival"],
            formula="C·(1 − e^(−(x/K)^b))·e^(−(x/L)^d)",
            primitives=["power", "exponential"],
            requires_positive_x=True,
        ),
        # Suggested by symbolic regression with eqfind (29 Dec 2026); passed
        # the inclusion rule in analysis_candidate_forms.py.  Appended LAST so
        # the RNG streams of the 32 earlier forms do not change.
        FitFunction(
            name="broken_power",
            display_name="Broken power law",
            func=broken_power,
            param_names=["A", "x0", "p", "q"],
            n_params=4,
            default_p0_key="broken_power",
            bounds=PARAM_BOUNDS["broken_power"],
            formula="A·(x/x0)^p for x < x0; A·(x/x0)^(−q) for x ≥ x0",
            primitives=["power", "piecewise"],
            requires_positive_x=True,
        ),
        FitFunction(
            name="floor_double_power",
            display_name="Constant + double power",
            func=floor_double_power,
            param_names=["y0", "a", "b", "K", "c"],
            n_params=5,
            default_p0_key="floor_double_power",
            bounds=PARAM_BOUNDS["floor_double_power"],
            formula="y0 + a·x^b/(1 + (x/K)^c)",
            primitives=["constant", "power", "rational"],
            requires_positive_x=True,
        ),
    ]


FUNCTION_REGISTRY: list = _make_registry()
FUNCTION_MAP: dict = {f.name: f for f in FUNCTION_REGISTRY}

# Colorblind-friendly palette (one color per function, stable order)
FUNC_COLORS = [
    "#1f77b4",  # gunther          blue
    "#d62728",  # hamann           red
    "#2ca02c",  # hamel            green
    "#ff7f0e",  # electrolyte      orange
    "#9467bd",  # electrolyte2     purple
    "#8c564b",  # hayes            brown
    "#e377c2",  # f                pink
    "#7f7f7f",  # g                gray
    "#17becf",  # gumbel           cyan
    # new candidates
    "#bcbd22",  # linear           yellow-green
    "#aec7e8",  # power_law        light blue
    "#ffbb78",  # amdahl           light orange
    "#98df8a",  # mm               light green
    "#ff9896",  # neg_exp          salmon
    "#c5b0d5",  # log_linear       light purple
    "#c49c94",  # hill             tan
    "#f7b6d2",  # logistic         light pink
    "#dbdb8d",  # gompertz         khaki
    "#9edae5",  # weibull          light cyan
    "#ad494a",  # quad_peak        dark red
    # Result 3 — sigmoid and peak variants
    "#e7969c",  # richards         rose
    "#7b4173",  # lognormal_peak   plum
    "#a55194",  # gamma_peak       violet
    # Result 2
    "#637939",  # double_power     olive green
    "#843c39",  # gen_hamann       dark maroon
    "#5254a3",  # planck           indigo
    # SR-discovered (Phase 4.3)
    "#393b79",  # sqrt_affine      dark navy
    "#8ca252",  # double_gompertz  moss green
    # heterogeneous interference (Dec 2026)
    "#6b6ecf",  # gen_lamb_oseen   periwinkle
    "#e7ba52",  # gen_planck       mustard
    "#cedb9c",  # hill_survival    pale olive
    "#de9ed6",  # weibull_survival orchid
    # symbolic regression with eqfind (29 Dec 2026)
    "#843c39",  # broken_power       brick
    "#5254a3",  # floor_double_power indigo
]


# ---------------------------------------------------------------------------
# Merged duplicates (corpus v2, 29 Aug 2026)
# ---------------------------------------------------------------------------
# FAMILIES ARE DESCRIPTIVE GROUPINGS OF ONE FORMULA, NOT IDENTICAL MODEL SPACES
# (review 2026-09-05 item 5).
#
# hamann(a,b,c) = a x^b e^{c x} and gamma_peak(a,b,c) = a x^b e^{-c x} share the
# formula under c -> -c, but NOT the admissible parameter set: gamma_peak
# requires 0 < b <= 20 and c > 0 (a rising-then-decaying peak), hamann leaves
# b and the sign of c free (it can also decline from x = 0, or grow
# exponentially — one archived corpus fit, ds32, does).  The family is
# therefore the UNION of the two shape sets.
#
# amdahl(sigma, alpha) = sigma x / (1 + alpha (x-1)) and mm(a, b) = a x / (b + x)
# coincide on their interiors under a = sigma/alpha, b = (1-alpha)/alpha, but
# amdahl's closed box alpha in [0, 1] also admits alpha = 0 (linear growth)
# and alpha = 1 (constant), which mm reaches only as limits b -> inf, b -> 0.
#
# Consequences, applied everywhere a family is scored:
#   * a family's AICc on a dataset is the BEST of its members (min over the
#     registered forms), so pooling can only help the family, never hurt it;
#   * win counts, competitive sets, in-window ranks, model-averaging weights
#     and bootstrap shortlists count each family ONCE (canonical_func_name);
#   * the library is N_REGISTERED forms and N_FAMILIES families; the paper
#     says "families", never "distinct statistical models".
# Both members of each pair stay registered (archives reference all four
# names).  Reversible: consumers that ignore MERGED_ALIASES reproduce v1.
MERGED_ALIASES = {
    "hamann": "gamma_peak",
    "amdahl": "mm",
}


def canonical_func_name(name: str) -> str:
    """Map merged duplicates onto their canonical family name."""
    return MERGED_ALIASES.get(name, name)


# Registered forms vs distinct families.  NEVER hard-code either count: the
# paper's "N registered forms = M families" arithmetic reads these.
N_REGISTERED: int = len(FUNCTION_REGISTRY)
N_FAMILIES: int = len({canonical_func_name(f.name) for f in FUNCTION_REGISTRY})
FAMILY_NAMES: list = sorted({canonical_func_name(f.name)
                             for f in FUNCTION_REGISTRY})
