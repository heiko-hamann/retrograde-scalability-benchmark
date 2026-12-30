"""
build_catalogue.py — the complete function catalogue, generated from the
registry so that no formula can drift from the code that is fitted.

Sources (nothing here is refitted):
  functions.FUNCTION_REGISTRY   callables, parameter names, k, linear bases
  config.DEFAULT_P0 / PARAM_BOUNDS / DE_BOUNDS / DE_PARAM_ROLE
  asymptotics.ASYMPTOTICS       LaTeX formula, class, large-N limit, conditions
  nesting.NESTED_PAIRS          exact special-case relations
  this file                     parameter meanings, characteristic points
                                (maxima, inflections, half-ceilings, zeros),
                                origins with citations

Every LaTeX expression that is printed (formula, point locations and values)
is translated to sympy by tex_to_sympy() and checked numerically:
  * the formula against the Python callable at random admissible parameters;
  * a maximum by f' = 0 and f'' < 0, an inflection by f'' = 0, a stationary
    point by f' = 0, and every stated value against the Python callable.
A typeset formula that does not evaluate to the fitted function is an error.

Outputs
  paper/tables/tab_formulas.tex            rows of the library table (Table 5)
  paper/tables/supp_function_catalogue.tex catalogue body (paper appendix)
  docs/function_catalogue.tex              standalone document (+ .pdf, --pdf)
  docs/function_catalogue.json             machine-readable catalogue

Run with:  python3.11 paper/build_catalogue.py [--pdf]   (from the repo root)
           python3.11 paper/build_catalogue.py --check   (verify only)
"""
from __future__ import annotations

import ast
import inspect
import json
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (implicit_multiplication, parse_expr,
                                        standard_transformations)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(1, HERE)                                   # figstyle

import asymptotics as AS                                   # noqa: E402
from config import DE_BOUNDS, DE_PARAM_ROLE, DEFAULT_P0, PARAM_BOUNDS  # noqa: E402
from functions import (FUNCTION_MAP, FUNCTION_REGISTRY, MERGED_ALIASES,  # noqa: E402
                       N_FAMILIES, N_REGISTERED, canonical_func_name)
from nesting import NESTED_PAIRS                           # noqa: E402
import figstyle                                            # noqa: E402

TABLES = os.path.join(HERE, "tables")
DOCS = os.path.join(ROOT, "docs")
OUT_TABLE = os.path.join(TABLES, "tab_formulas.tex")
OUT_BODY = os.path.join(TABLES, "supp_function_catalogue.tex")
OUT_DOC = os.path.join(DOCS, "function_catalogue.tex")
OUT_JSON = os.path.join(DOCS, "function_catalogue.json")

# ---------------------------------------------------------------------------
# Order and labels of the library table (by nominal class)
# ---------------------------------------------------------------------------
ORDER = {
    "A": ["linear", "power_law", "log_linear", "g", "sqrt_affine"],
    "B": ["amdahl", "mm", "neg_exp", "hill", "logistic", "gompertz",
          "weibull", "richards", "floor_double_power"],
    "C": ["hamel", "hayes", "gunther", "double_power", "gen_lamb_oseen",
          "broken_power"],
    "D": ["f", "hamann", "gamma_peak", "gumbel", "planck", "gen_hamann",
          "double_gompertz", "gen_planck", "hill_survival", "weibull_survival"],
    "E": ["lognormal_peak"],
    "F": ["electrolyte", "electrolyte2", "quad_peak"],
}

ORIGIN = {
    "linear": "---",
    "power_law": "---",
    "log_linear": "---",
    "g": "---",
    "sqrt_affine": r"this project, search with PySR \cite{cranmer2023pysr}",
    "amdahl": r"\cite{amdahl1967validity}",
    "mm": r"\cite{michaelis1913kinetik}",
    "neg_exp": "---",
    "hill": r"\cite{hill1910possible}",
    "logistic": r"\cite{verhulst1838notice}",
    "gompertz": r"\cite{gompertz1825nature}",
    "weibull": r"\cite{weibull1951statistical}",
    "richards": r"\cite{richards1959flexible}",
    "hamel": r"Hamel--Oseen vortex \cite{hamel1917spiral,oseen1912wirbel}",
    "hayes": r"\cite{hayes2002how}",
    "gunther": r"\cite{gunther2007guerrilla}",
    "double_power": r"\cite{hopkins2007observational,caballero2023broken}",
    "f": "---",
    "hamann": r"\cite{hamann2013towards,hamann2026swarm}",
    "gamma_peak": r"(= Interference, $c\to-c$)",
    "gumbel": r"\cite{gumbel1958statistics}",
    "planck": r"Planck-form \cite{planck1901gesetz}",
    "gen_hamann": r"this project, generalizing \cite{hamann2013towards}; generalized gamma form \cite{stacy1962generalization}",
    "double_gompertz": r"this project, search with PySR \cite{cranmer2023pysr}",
    "lognormal_peak": "---",
    "electrolyte": r"Kohlrausch \cite{kohlrausch1900quadratwurzel}, theory \cite{onsager1927theorie}",
    "electrolyte2": "extended, this project",
    "quad_peak": "---",
    "gen_lamb_oseen": r"this project: arithmetic mean over a uniform "
                      r"frailty \cite{vaupel1979impact,balan2020tutorial}; "
                      r"generalizes Lamb--Oseen",
    "gen_planck": r"this project: harmonic mean over a uniform frailty; "
                  r"generalizes Planck-form",
    "hill_survival": r"this project, activation $\times$ survival; Hill "
                     r"activation \cite{hill1910possible}",
    "weibull_survival": r"this project, activation $\times$ survival; Weibull "
                        r"activation \cite{weibull1951statistical}",
    "broken_power": r"broken power law; suggested by a search with EqFind "
                    r"\cite{eqfind2026}",
    "floor_double_power": r"this project, search with EqFind \cite{eqfind2026}; "
                          r"extends the double power law",
}

# ---------------------------------------------------------------------------
# Parameters: code name -> (LaTeX symbol, meaning).  Order = signature order.
# ---------------------------------------------------------------------------
PARAMS = {
    "linear": [("lam", r"\lambda", "per-unit throughput (slope)")],
    "power_law": [("a", "a", r"scale, $f(1)=a$"),
                  ("b", "b", "scaling exponent")],
    "log_linear": [("a", "a", r"gain per $e$-fold of $x$"),
                   ("b", "b", r"value at $x=1$")],
    "g": [("a8", "a", r"coefficient of $\sqrt{x}$"),
          ("b8", "b", "linear coefficient; its sign sets the tail"),
          ("c8", "c", r"offset, $f(0)=c$")],
    "sqrt_affine": [("a", "a", "additive offset of the root factor"),
                    ("b", "b", "inner shift of the square root"),
                    ("c", "c", r"inner slope; sets the $x^{3/2}$ tail"),
                    ("d", "d", "shift of the linear factor")],
    "amdahl": [("sigma", r"\sigma", r"single-unit throughput, $f(1)=\sigma$"),
               ("alpha", r"\alpha", "serial fraction")],
    "mm": [("a", "a", r"ceiling ($V_{\max}$)"),
           ("b", "b", r"half-saturation scale ($K_m$)")],
    "neg_exp": [("a", "a", "ceiling"), ("b", "b", r"rate (units $1/x$)")],
    "hill": [("a", "a", "ceiling"), ("b", "b", "half-saturation scale"),
             ("n", "n", "Hill coefficient (steepness)")],
    "logistic": [("L", "L", "ceiling"), ("k", "k", "growth rate"),
                 ("x0", "x_0", "midpoint (inflection)")],
    "gompertz": [("a", "a", "ceiling"), ("b", "b", "displacement"),
                 ("c", "c", "growth rate")],
    "weibull": [("a", "a", "ceiling"), ("b", "b", "scale"),
                ("c", "c", r"shape ($c>1$: sigmoid)")],
    "richards": [("L", "L", r"ceiling (for $k>0$)"),
                 ("k", "k", r"rate; $k<0$ is the decaying branch"),
                 ("x0", "x_0", "location"),
                 ("nu", r"\nu", r"asymmetry exponent ($\nu=1$: logistic)")],
    "hamel": [("a3", "a", r"inverse squared core scale (peak at $\propto a^{-1/2}$)"),
              ("b3", "b", r"inverse amplitude; tail $1/(bx)$")],
    "hayes": [("a6", "a", r"inverse initial slope, $f\approx x/a$ for small $x$"),
              ("b6", "b", "crowding coefficient")],
    "gunther": [("a1", "a_1", r"contention coefficient (Gunther's $\sigma$)"),
                ("b1", "b_1", r"coherency coefficient (Gunther's $\kappa$)"),
                ("c1", "c_1", r"single-unit throughput, $f(1)=c_1$")],
    "broken_power": [("A", "A", "value at the break"),
                     ("x0", "x_0", "break point"),
                     ("p", "p", r"exponent before the break"),
                     ("q", "q", r"exponent after the break; tail $x^{-q}$")],
    "floor_double_power": [("y0", "y_0", r"value at $x\to0$; limit for $c>b$"),
                           ("a", "a", "amplitude"),
                           ("b", "b", r"rising exponent ($x\ll K$)"),
                           ("K", "K", "crossover scale"),
                           ("c", "c", r"crossover exponent; tail $y_0+O(x^{b-c})$")],
    "double_power": [("a", "a", "amplitude"),
                     ("b", "b", r"rising exponent ($x\ll K$)"),
                     ("K", "K", "crossover scale"),
                     ("c", "c", r"crossover exponent; tail $x^{b-c}$")],
    "f": [("a7", "a", r"initial slope, $f'(0)=a$"),
          ("b7", "b", r"decay rate (units $1/x$)")],
    "hamann": [("a2", "a", "amplitude"),
               ("b2", "b", "cooperation (power-law) exponent"),
               ("c2", "c", r"interference rate; $c<0$ decays")],
    "gamma_peak": [("a", "a", "amplitude"), ("b", "b", "shape exponent"),
                   ("c", "c", r"decay rate (units $1/x$)")],
    "gumbel": [("beta", r"\beta", "width (scale)"),
               ("mu", r"\mu", "location of the mode"),
               ("c9", "c", r"area, $\int_{\mathbb{R}} f\,dx = c$")],
    "planck": [("a", "a", "amplitude"), ("b", "b", "low-$x$ exponent is $b-1$"),
               ("c", "c", r"inverse onset scale $1/c$")],
    "gen_hamann": [("a", "a", "amplitude"),
                   ("b", "b", "cooperation exponent"),
                   ("c", "c", r"interference coefficient ($\le 0$)"),
                   ("d", "d", "interference exponent")],
    "gen_lamb_oseen": [("a", "a", "amplitude"),
                       ("b", "b", r"rising exponent ($x\ll K$)"),
                       ("K", "K", "interference scale"),
                       ("d", "d", r"interference exponent; tail $x^{b-d}$")],
    "gen_planck": [("a", "a", "amplitude"),
                   ("b", "b", r"rising exponent ($x\ll K$)"),
                   ("K", "K", "interference scale"),
                   ("d", "d", r"interference exponent; tail $e^{-(x/K)^{d}}$")],
    "hill_survival": [("C", "C", "capacity"),
                      ("b", "b", r"activation exponent ($x\ll K$)"),
                      ("K", "K", "activation scale"),
                      ("d", "d", "survival exponent"),
                      ("L", "L", "congestion scale")],
    "weibull_survival": [("C", "C", "capacity"),
                         ("b", "b", r"activation exponent ($x\ll K$)"),
                         ("K", "K", "activation scale"),
                         ("d", "d", "survival exponent"),
                         ("L", "L", "congestion scale")],
    "double_gompertz": [("a", "a", "scale"),
                        ("b", "b", r"collapse depth ($<0$); left plateau $a e^{b}$"),
                        ("c", "c", "clock rate")],
    "lognormal_peak": [("a", "a", "peak height"),
                       ("mu", r"\mu", r"log of the peak location"),
                       ("sigma", r"\sigma", "log-width")],
    "electrolyte": [("a4", "a", "linear (limiting) coefficient"),
                    ("b4", "b", r"Kohlrausch $x^{3/2}$ coefficient")],
    "electrolyte2": [("a5", "a", "linear coefficient"),
                     ("b5", "b", r"$x^{3/2}$ coefficient"),
                     ("c5", "c", "quadratic coefficient")],
    "quad_peak": [("a", "a", "offset"), ("b", "b", "linear coefficient"),
                  ("c", "c", r"curvature; $c<0$ peaks")],
}

# ---------------------------------------------------------------------------
# Characteristic points.  (kind, location, value, condition, example params)
# Location and value are LaTeX, verified numerically at the example params.
# kind: maximum | stationary | inflection | half | zero | edge | collapse
# `where` defines auxiliary symbols (substituted before translation);
# N^{*} in a value stands for the location.
# ---------------------------------------------------------------------------
HAMEL_U = r"-W_{-1}(-e^{-1/2}/2) - 1/2"
PLANCK_U = r"b + W_{0}(-b e^{-b})"
SQA_S = r"(-a + \sqrt{a^{2} - 3(c d - b)})/3"
EL2_S = r"(-3b + \sqrt{9b^{2} + 32 a c})/(8c)"
GLO_U = r"-W_{-1}(-(1 - b/d) e^{-(1 - b/d)}) - (1 - b/d)"
GPL_U = r"(1 + b/d) + W_{0}(-(1 + b/d) e^{-(1 + b/d)})"

POINTS = {
    "log_linear": [("zero", r"e^{-b/a}", "0", r"$a\neq0$",
                    {"a": 2.0, "b": -1.0})],
    "g": [("maximum", r"a^{2}/(4b^{2})", r"c - a^{2}/(4b)", r"$a>0>b$",
           {"a8": 2.0, "b8": -0.3, "c8": 1.0})],
    "sqrt_affine": [
        ("stationary", r"((s^{*})^{2} - b)/c",
         r"(a + s^{*})(d + N^{*})", r"$c\neq0$, $s^{*}>0$ real",
         {"a": -3.0, "b": 1.0, "c": 1.0, "d": 1.0},
         {r"s^{*}": SQA_S}),
        ("edge", r"-b/c", r"a(d - b/c)", r"$c<0$ (undefined beyond)",
         {"a": 1.0, "b": 2.0, "c": -0.5, "d": 1.0})],
    "amdahl": [("half", r"(1-\alpha)/\alpha", r"\sigma/(2\alpha)",
                r"$0<\alpha<1$", {"sigma": 2.0, "alpha": 0.2})],
    "mm": [("half", "b", "a/2", "", {"a": 3.0, "b": 2.0})],
    "neg_exp": [("half", r"\ln 2/b", "a/2", "", {"a": 3.0, "b": 0.4})],
    "hill": [("half", "b", "a/2", "", {"a": 3.0, "b": 2.0, "n": 3.0}),
             ("inflection", r"b((n-1)/(n+1))^{1/n}", r"a(n-1)/(2n)",
              r"$n>1$", {"a": 3.0, "b": 2.0, "n": 3.0})],
    "logistic": [("inflection", "x_0", "L/2", r"$k\neq0$",
                  {"L": 3.0, "k": 0.5, "x0": 4.0})],
    "gompertz": [("inflection", r"\ln b/c", "a/e", r"$b>1$",
                  {"a": 3.0, "b": 5.0, "c": 0.4}),
                 ("half", r"\ln(b/\ln 2)/c", "a/2", r"$b>\ln 2$",
                  {"a": 3.0, "b": 5.0, "c": 0.4})],
    "weibull": [("half", r"b(\ln 2)^{1/c}", "a/2", "",
                 {"a": 3.0, "b": 2.0, "c": 2.5}),
                ("inflection", r"b((c-1)/c)^{1/c}", r"a(1 - e^{-(c-1)/c})",
                 r"$c>1$", {"a": 3.0, "b": 2.0, "c": 2.5})],
    "richards": [("inflection", r"x_0 + \ln\nu/k",
                  r"L(\nu/(1+\nu))^{\nu}", r"$k>0$",
                  {"L": 3.0, "k": 0.5, "x0": 4.0, "nu": 2.5}),
                 ("half", r"x_0 - \ln(2^{1/\nu} - 1)/k", "L/2", r"$k>0$",
                  {"L": 3.0, "k": 0.5, "x0": 4.0, "nu": 2.5})],
    "hamel": [("maximum", r"\sqrt{u^{*}/a}",
               r"\sqrt{a}\,(1 - e^{-u^{*}})/(b\sqrt{u^{*}})", "",
               {"a3": 0.05, "b3": 0.5}, {r"u^{*}": HAMEL_U})],
    "hayes": [("maximum", r"\sqrt{a/b}", r"1/(2\sqrt{a b})", r"$a,b>0$",
               {"a6": 2.0, "b6": 0.05})],
    "gunther": [("maximum", r"\sqrt{(1-a_1)/b_1}",
                 r"c_1 N^{*}/(2(1-a_1) + (a_1 - b_1) N^{*})",
                 r"$a_1<1$, $b_1>0$",
                 {"a1": 0.05, "b1": 0.002, "c1": 1.5})],
    "double_power": [("maximum", r"K(b/(c-b))^{1/c}",
                      r"a (N^{*})^{b} (c-b)/c", r"$c>b$",
                      {"a": 1.0, "b": 1.5, "K": 5.0, "c": 4.0})],
    "floor_double_power": [("maximum", r"K(b/(c-b))^{1/c}",
                            r"y_0 + a (N^{*})^{b} (c-b)/c", r"$c>b$",
                            {"y0": 0.5, "a": 1.0, "b": 1.5, "K": 5.0, "c": 4.0})],
    "gen_lamb_oseen": [("maximum", r"K (u^{*})^{1/d}",
                        r"a (N^{*})^{b} (1 - e^{-u^{*}})/u^{*}", r"$0<b<d$",
                        {"a": 1.0, "b": 1.0, "K": 2.0, "d": 2.5},
                        {r"u^{*}": GLO_U})],
    "gen_planck": [("maximum", r"K (u^{*})^{1/d}",
                    r"a (N^{*})^{b} u^{*}/(e^{u^{*}} - 1)", "",
                    {"a": 1.0, "b": 1.5, "K": 2.0, "d": 1.5},
                    {r"u^{*}": GPL_U})],
    "f": [("maximum", "1/b", r"a/(b e)", "", {"a7": 2.0, "b7": 0.2})],
    "hamann": [("maximum", "-b/c", r"a(-b/c)^{b} e^{-b}", r"$b>0>c$",
                {"a2": 2.0, "b2": 1.5, "c2": -0.1})],
    "gamma_peak": [("maximum", "b/c", r"a(b/c)^{b} e^{-b}", "",
                    {"a": 2.0, "b": 1.5, "c": 0.1})],
    "gumbel": [("maximum", r"\mu", r"c/(\beta e)", "",
                {"beta": 2.0, "mu": 5.0, "c9": 10.0})],
    "planck": [("maximum", r"u^{*}/c",
                r"a(u^{*}/c)^{b}/(e^{u^{*}} - 1)", r"$b>1$ (else decreasing)",
                {"a": 1.0, "b": 3.0, "c": 0.2}, {r"u^{*}": PLANCK_U})],
    "gen_hamann": [("maximum", r"(-b/(c d))^{1/d}",
                    r"a (N^{*})^{b} e^{-b/d}", r"$b>0$, $c<0$",
                    {"a": 2.0, "b": 1.5, "c": -0.05, "d": 1.4})],
    "double_gompertz": [("collapse", r"\ln(-\ln(-b))/c", "a/e",
                         r"$-1<b<0$; positive iff $b>-1/e$",
                         {"a": 3.0, "b": -0.02, "c": 0.3})],
    "lognormal_peak": [("maximum", r"e^{\mu}", "a", "",
                        {"a": 2.0, "mu": 1.5, "sigma": 0.6})],
    "electrolyte": [("maximum", r"(2a/(3b))^{2}", r"4a^{3}/(27b^{2})",
                     r"$a,b>0$", {"a4": 2.0, "b4": 0.3}),
                    ("zero", r"(a/b)^{2}", "0", r"$a,b>0$",
                     {"a4": 2.0, "b4": 0.3})],
    "electrolyte2": [("stationary", r"(s^{*})^{2}",
                      r"a N^{*} - b (N^{*})^{3/2} - c (N^{*})^{2}",
                      r"$c\neq0$, $9b^{2}+32ac\ge0$; maximum if $b,c>0$",
                      {"a5": 2.0, "b5": 0.3, "c5": 0.02}, {r"s^{*}": EL2_S})],
    "quad_peak": [("maximum", "-b/(2c)", r"a - b^{2}/(4c)", r"$c<0$",
                   {"a": 1.0, "b": 2.0, "c": -0.1})],
}
NO_POINTS = {
    "linear": "none: straight line through the origin",
    "power_law": r"none: monotone on $x>0$",
    "gunther": None, "hamel": None,
    "broken_power": r"maximum $A$ at $x_0$ for $p,q>0$ (a kink, no zero derivative)",
    "hill_survival": r"one maximum where $b/(1+s)=d\,t$; no closed form",
    "weibull_survival": r"one maximum where $b\,s/(e^{s}-1)=d\,t$; no closed form",
}
KIND_LABEL = {"maximum": "maximum", "stationary": "stationary point",
              "inflection": "inflection", "half": "half-ceiling",
              "zero": "first zero", "edge": "domain edge",
              "collapse": "collapse point ($f=a/e$)"}

# Example parameters for the formula check of functions without points.
EXAMPLE = {"linear": {"lam": 1.3}, "power_law": {"a": 2.0, "b": 0.7},
           "broken_power": {"A": 2.0, "x0": 6.0, "p": 0.9, "q": 1.2},
           "hill_survival": {"C": 2.0, "b": 2.5, "K": 3.0, "d": 3.0, "L": 8.0},
           "weibull_survival": {"C": 2.0, "b": 2.5, "K": 3.0, "d": 3.0, "L": 8.0}}

# Exact special cases: (complex, simple) -> LaTeX statement.  Must cover
# nesting.NESTED_PAIRS exactly (asserted).
NESTS = {
    ("hamann", "power_law"): r"$c=0$",
    ("hamann", "f"): r"$b=1$, $c=-b_f$",
    ("hamann", "gamma_peak"): r"$c\to-c$",
    ("gamma_peak", "f"): r"$b=1$",
    ("gamma_peak", "hamann"): r"$c\to-c$ (hamann with $c<0$ only)",
    ("gen_hamann", "power_law"): r"$c=0$",
    ("gen_hamann", "f"): r"$b=d=1$, $c=-b_f$",
    ("gen_hamann", "gamma_peak"): r"$d=1$, $c\to-c$",
    ("gen_hamann", "hamann"): r"$d=1$ (hamann with $c\le0$ only)",
    ("gunther", "amdahl"): r"$b_1=0$, $a_1=\alpha$, $c_1=\sigma$",
    ("hill", "mm"): r"$n=1$",
    ("double_power", "mm"): r"$b=c=1$, $K=b_{mm}$, $a=a_{mm}/b_{mm}$",
    ("double_power", "hayes"):
        r"$b=1$, $c=2$, $K=\sqrt{a_h/b_h}$, $a=1/a_h$",
    ("broken_power", "power_law"): r"$q=-p$, $a=A\,x_0^{-p}$",
    ("floor_double_power", "double_power"): r"$y_0=0$",
    ("richards", "logistic"): r"$\nu=1$",
    ("weibull", "neg_exp"): r"$c=1$, $b=1/b_{ne}$",
    ("electrolyte2", "electrolyte"): r"$c=0$",
    ("quad_peak", "linear"): r"$a=c=0$, $b=\lambda$",
    ("g", "linear"): r"$a=c=0$, $b=\lambda$",
    ("gen_lamb_oseen", "hamel"):
        r"$b=1$, $d=2$, $K=a_h^{-1/2}$, $a=a_h/b_h$",
    ("gen_lamb_oseen", "weibull"):
        r"$b=d=c_w$, $K=b_w$, $a=a_w/b_w^{c_w}$",
    ("gen_planck", "planck"): r"$d=1$, $b=b_p-1$, $K=1/c_p$, $a=a_p/c_p$",
}

# Extra notes that neither the registry nor asymptotics.py carries.
NOTES = {
    "amdahl": r"The closed box also admits $\alpha=1$ (constant $\sigma$), "
              r"which mm reaches only as $b\to0$.",
    "mm": r"Equal to amdahl on the interior (see there).",
    "hamann": r"Same formula as gamma\_peak under $c\to-c$; hamann leaves $b$ "
              r"and the sign of $c$ free.",
    "gamma_peak": r"Generalises f ($b=1$); same formula as hamann under "
                  r"$c\to-c$, restricted to $0<b\le20$, $c>0$.",
    "gunther": r"Pole at the positive root of $1+a_1(x-1)+b_1x(x-1)$ when "
               r"$b_1<0$; for $b_1=0$ it is Amdahl's law with ceiling "
               r"$c_1/a_1$.",
    "hamel": r"Lamb--Oseen azimuthal velocity profile with $r=x$; "
             r"$u^{*}\approx1.2564$ solves $e^{u}=1+2u$, so "
             r"$f(N^{*})\approx0.6382\sqrt{a}/b$.",
    "planck": r"$u^{*}$ solves $b(1-e^{-u})=u$ (Wien's displacement law for "
              r"$b=3$: $u^{*}\approx2.821$). For $b\le1$ there is no interior "
              r"maximum.",
    "double_power": r"The threshold form $c\to\infty$ is approached but not "
                    r"nested: $c$ is capped at 20 by the bounds.",
    "broken_power": r"For $p=q=1$ it is $\min(ax,b/x)$ with $a=A/x_0$ and "
                    r"$b=Ax_0$. Chosen after the corpus had been seen.",
    "floor_double_power": r"The start and, for $c>b$, the limit are the same "
                          r"constant $y_0$. Chosen after the corpus had been seen.",
    "double_gompertz": r"Monotone decreasing for $a>0$, $b<0$, $c>0$; the "
                       r"tail is faster than any exponential.",
    "lognormal_peak": r"No $1/x$ factor, so the peak sits at $e^{\mu}$, not at "
                      r"the lognormal-density mode $e^{\mu-\sigma^{2}}$.",
    "sqrt_affine": r"$s^{*}=\sqrt{b+cN^{*}}$ is the non-negative root of "
                   r"$3s^{2}+2as+(cd-b)=0$.",
    "gen_lamb_oseen": r"Arithmetic mean of $e^{-zu}$, $u=(x/K)^{d}$, over "
                      r"$z$ uniform on $[0,1]$. $u^{*}$ solves "
                      r"$u/(e^{u}-1)=1-b/d$; no interior maximum for $b\ge d$.",
    "gen_planck": r"Harmonic mean of $e^{-zu}$ over $z$ uniform on $[0,1]$. "
                  r"$u^{*}$ solves $u/(1-e^{-u})=1+b/d$; one maximum for all "
                  r"$b,d>0$.",
    "electrolyte2": r"$s^{*}=\sqrt{N^{*}}$ is the positive root of "
                    r"$2cs^{2}+\tfrac32 bs-a=0$.",
}


# ===========================================================================
# LaTeX -> sympy (restricted grammar: the constructs this library uses)
# ===========================================================================
_SKIP = ("\\left", "\\right", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr",
         "\\big", "\\Big")
_SPACE = ("\\,", "\\;", "\\!", "\\:", "\\quad", "~")
_TOKEN = re.compile(r"§[ESLW]|\*\*|\\[A-Za-z]+|[A-Za-z](?:_[A-Za-z0-9]+)?"
                    r"|\d+\.?\d*|\S")
_TRANSFORMS = standard_transformations + (implicit_multiplication,)


def _group(s: str, i: int):
    """Return (content, next index) of the {group} or single token at s[i]."""
    while s[i] == " ":
        i += 1
    if s[i] == "{":
        depth, j = 1, i + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        return s[i + 1:j - 1], j
    if s[i] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _paren(s: str, i: int):
    """s[i] == '(' -> (inner, index after the matching ')')."""
    depth, j = 1, i + 1
    while depth:
        depth += {"(": 1, ")": -1}.get(s[j], 0)
        j += 1
    return s[i + 1:j - 1], j


def _conv(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        rest = s[i:]
        if rest.startswith(_SPACE):
            sp_ = next(t for t in _SPACE if rest.startswith(t))
            out.append(" ")
            i += len(sp_)
        elif rest.startswith(_SKIP):
            i += len(next(t for t in _SKIP if rest.startswith(t)))
        elif re.match(r"\\[td]?frac\b", rest):
            i += len(re.match(r"\\[td]?frac", rest).group(0))
            num, i = _group(s, i)
            den, i = _group(s, i)
            out.append(f"(({_conv(num)})/({_conv(den)}))")
        elif rest.startswith("\\sqrt"):
            arg, i = _group(s, i + 5)
            out.append(f"§S({_conv(arg)})")
        elif rest.startswith("\\exp"):
            out.append("§E")
            i += 4
        elif rest.startswith("\\ln"):
            i += 3
            while s[i] == " ":
                i += 1
            if s[i] == "(":
                out.append("§L")
            else:                                   # \ln x, \ln\nu, \ln 2
                m = re.match(r"\\[A-Za-z]+|[A-Za-z](?:_[A-Za-z0-9])?|\d+", s[i:])
                out.append(f"§L({m.group(0)})")
                i += len(m.group(0))
        elif rest.startswith("\\cdot"):
            out.append("*")
            i += 5
        elif re.match(r"W_(\{-1\}|\{0\}|0)\(", rest):
            m = re.match(r"W_(\{-1\}|\{0\}|0)", rest)
            branch = m.group(1).strip("{}")
            inner, i = _paren(s, i + len(m.group(0)))
            out.append(f"§W({_conv(inner)}, {branch})")
        elif (s[i] == "e" and rest.startswith("e^")
              and (i == 0 or not (s[i - 1].isalpha() or s[i - 1] == "\\"))):
            arg, i = _group(s, i + 2)
            out.append(f"§E({_conv(arg)})")
        elif s[i] == "^":
            arg, i = _group(s, i + 1)
            out.append(f"**({_conv(arg)})")
        elif s[i] == "_":
            arg, i = _group(s, i + 1)
            out.append("_" + arg.replace(" ", ""))
        elif s[i] == "{":
            arg, i = _group(s, i)
            out.append(f"({_conv(arg)})")
        elif s[i] == "\\":
            m = re.match(r"\\[A-Za-z]+", rest)
            out.append(" " + m.group(0) + " ")
            i += len(m.group(0))
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def tex_to_sympy(tex: str, symmap: dict, where: dict | None = None):
    """Translate a library LaTeX expression into sympy.

    symmap maps LaTeX symbols (e.g. 'a_1', '\\sigma') to code parameter names;
    x and N both denote the scale variable; a bare e is Euler's number.
    `where` maps auxiliary LaTeX symbols to LaTeX definitions.
    """
    for _ in range(4):                     # definitions may refer to each other
        for sym, defn in (where or {}).items():
            tex = tex.replace(sym, "{(" + defn + ")}")
    py = _conv(tex)
    names = {"§E": "exp", "§S": "sqrt", "§L": "log", "§W": "LambertW"}
    toks = []
    for t in _TOKEN.findall(py):
        if t in names:
            toks.append(names[t])
        elif t in symmap:
            toks.append(symmap[t])
        elif t in ("x", "N"):
            toks.append("x")
        elif t == "e":
            toks.append("E")
        elif re.match(r"[A-Za-z\\]", t):
            raise ValueError(f"unknown symbol {t!r} in {tex!r}")
        else:
            toks.append(t)
    local = {v: sp.Symbol(v, real=True) for v in symmap.values()}
    local["x"] = sp.Symbol("x", positive=True)
    local["E"] = sp.E
    local["LambertW"] = sp.LambertW
    return parse_expr(" ".join(toks), local_dict=local,
                      transformations=_TRANSFORMS)


def symmap_of(name: str) -> dict:
    return {tex: code for code, tex, _ in PARAMS[name]}


# ===========================================================================
# Checks
# ===========================================================================
def _subs(params: dict) -> dict:
    return {sp.Symbol(k, real=True): v for k, v in params.items()}


# Piecewise formulas: (break parameter, branch below it, branch from it on).
# Both branches must occur in the typeset formula.
PIECES = {"broken_power": ("x0", r"A (x/x_0)^{p}", r"A (x/x_0)^{-q}")}


def formula_expr(name: str):
    """The typeset formula as a sympy expression (Piecewise where needed)."""
    tex = AS.ASYMPTOTICS[name].formula_tex
    if name not in PIECES:
        return tex_to_sympy(tex, symmap_of(name))
    brk, lo, hi = PIECES[name]
    assert lo in tex and hi in tex, f"{name}: branch missing in {tex}"
    x, b = sp.Symbol("x", positive=True), sp.Symbol(brk, real=True)
    sm = symmap_of(name)
    return sp.Piecewise((tex_to_sympy(lo, sm), x < b), (tex_to_sympy(hi, sm), True))


def check_formula(name: str, rng) -> list:
    """Typeset formula == Python callable at random admissible parameters."""
    fn = FUNCTION_MAP[name]
    expr = formula_expr(name)
    x = sp.Symbol("x", positive=True)
    ex = EXAMPLE.get(name) or POINTS[name][0][4]
    syms = [sp.Symbol(p, real=True) for p in fn.param_names]
    lam = sp.lambdify([x] + syms, expr, "numpy")
    xs = np.linspace(0.3, 25.0, 60)
    errs, n_ok = [], 0
    for _ in range(20):
        p = [ex[k] * rng.uniform(0.8, 1.2) for k in fn.param_names]
        with np.errstate(all="ignore"):
            want = np.asarray(fn.func(xs, *p), dtype=float)
            got = np.real_if_close(np.asarray(lam(xs, *p), dtype=complex))
        ok = np.isfinite(want) & np.isfinite(got) & (np.imag(got) == 0)
        n_ok += int(ok.sum())
        got = np.real(got)
        scale = np.max(np.abs(want[ok])) if ok.any() else 1.0
        bad = np.abs(got[ok] - want[ok]) > 1e-9 * np.abs(want[ok]) + 1e-12 * scale
        if bad.any():
            errs.append(f"{name}: typeset formula differs from functions.py "
                        f"at p={np.round(p, 4).tolist()}")
            break
    if n_ok < 0.5 * 20 * xs.size:
        errs.append(f"{name}: formula check evaluated on too few points ({n_ok})")
    return errs


def check_points(name: str) -> list:
    """Every stated characteristic point is what it claims to be."""
    errs = []
    fn = FUNCTION_MAP[name]
    sm = symmap_of(name)
    x = sp.Symbol("x", positive=True)
    expr = formula_expr(name)
    for pt in POINTS.get(name, []):
        kind, loc_tex, val_tex, _, ex = pt[:5]
        where = dict(pt[5]) if len(pt) > 5 else {}
        sub = _subs(ex)
        loc = float(sp.N(tex_to_sympy(loc_tex, sm, where).subs(sub), 30))
        where["N^{*}"] = loc_tex
        val = float(sp.N(tex_to_sympy(val_tex, sm, where).subs(sub), 30))
        f_py = float(fn.func(np.array([loc]), *[ex[k] for k in fn.param_names])[0])
        scale = max(abs(f_py), 1e-300)
        tag = f"{name} {kind} at x={loc:.6g}"
        if not np.isfinite(loc) or loc <= 0:
            errs.append(f"{tag}: location not positive at the example")
            continue
        if abs(val - f_py) > 1e-9 * scale + 1e-12:
            errs.append(f"{tag}: stated value {val:.10g} != f = {f_py:.10g}")
        e = expr.subs(sub)

        def deriv(order):                  # scaled to be dimensionless
            return (float(sp.N(sp.diff(e, x, order).subs(x, loc), 30))
                    * loc ** order / scale)
        if kind in ("maximum", "stationary") and abs(deriv(1)) > 1e-8:
            errs.append(f"{tag}: f' != 0 (scaled {deriv(1):.3g})")
        if kind == "maximum" and not deriv(2) < 0:
            errs.append(f"{tag}: f'' >= 0, not a maximum")
        if kind == "inflection" and abs(deriv(2)) > 1e-8:
            errs.append(f"{tag}: f'' != 0 (scaled {deriv(2):.3g})")
    return errs


def check_all() -> list:
    errs = []
    names = [f.name for f in FUNCTION_REGISTRY]
    ordered = [n for c in ORDER for n in ORDER[c]]
    if sorted(ordered) != sorted(names):
        errs.append("ORDER does not cover FUNCTION_REGISTRY exactly")
    for c, ns in ORDER.items():
        for n in ns:
            if AS.CLASS_OF.get(n) != c:
                errs.append(f"{n}: listed under {c}, asymptotics says "
                            f"{AS.CLASS_OF.get(n)}")
    for table, label in ((PARAMS, "PARAMS"), (ORIGIN, "ORIGIN")):
        if sorted(table) != sorted(names):
            errs.append(f"{label} does not cover FUNCTION_REGISTRY exactly")
    for n in names:
        if n in PARAMS and [c for c, _, _ in PARAMS[n]] != FUNCTION_MAP[n].param_names:
            errs.append(f"{n}: PARAMS order differs from the registry signature")
        if n not in POINTS and n not in EXAMPLE:
            errs.append(f"{n}: no example parameters for the formula check")
    if sorted(NESTS) != sorted(NESTED_PAIRS):
        errs.append("NESTS out of sync with nesting.NESTED_PAIRS")
    rng = np.random.default_rng(20261030)
    for n in names:
        try:
            errs += check_formula(n, rng)
            errs += check_points(n)
        except Exception as exc:                          # noqa: BLE001
            errs.append(f"{n}: check raised {type(exc).__name__}: {exc}")
    return errs


# ===========================================================================
# Rendering
# ===========================================================================
def tex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("\u00d7", r"$\times$")


def fmt_num(v) -> str:
    v = float(v)
    if np.isinf(v):
        return r"\infty" if v > 0 else r"-\infty"
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0 ** e
    if abs(e) >= 4:
        if np.isclose(abs(m), 1.0):
            return ("-" if v < 0 else "") + f"10^{{{e}}}"
        return f"{m:.4g}\\times10^{{{e}}}"
    return f"{v:.6g}"


def interval(lo, hi) -> str:
    left = "(" if np.isinf(lo) else "["
    right = ")" if np.isinf(hi) else "]"
    return f"${left}{fmt_num(lo)},\\,{fmt_num(hi)}{right}$"


BASIS_TEX = {"_b_x": "x", "_b_ones": "1", "_b_sqrt": r"\sqrt{x}",
             "_b_neg_x32": "-x^{3/2}", "_b_neg_x2": "-x^{2}",
             "_b_logx": r"\ln x", "_b_x2": "x^{2}"}

ROLE_TEX = {"rate": r"$\times 1/x_{\min}$", "rate2": r"$\times 1/x_{\min}^{2}$",
            "scale": r"$\times x_{\max}$"}


def py_source(fn) -> str:
    """Source of the registered callable with its docstring removed."""
    src = textwrap.dedent(inspect.getsource(fn.func))
    tree = ast.parse(src)
    node = tree.body[0]
    lines = src.splitlines()
    if (node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)):
        d = node.body[0]
        lines = lines[:d.lineno - 1] + lines[d.end_lineno:]
    out = "\n".join(lines).rstrip()
    if not out.isascii():
        raise ValueError(f"{fn.name}: non-ASCII characters in the function body")
    return out


def forced_label(name: str) -> str:
    return ("forced by the bounds" if name in AS.FORCED_CLASS
            else "decided by the fitted parameters")


def entry(name: str) -> str:
    fn = FUNCTION_MAP[name]
    a = AS.ASYMPTOTICS[name]
    L = []
    title = tex_esc(name)
    L.append(f"\\subsubsection{{\\texorpdfstring{{\\texttt{{{title}}} "
             f"--- {tex_esc(fn.display_name)}}}{{{title}}}}}\\label{{fn:{name}}}")
    L.append(f"\\[ f(x) = {a.formula_tex} \\]")
    fam = canonical_func_name(name)
    fam_txt = (f"; family \\texttt{{{tex_esc(fam)}}} (merged pair)"
               if fam != name or name in MERGED_ALIASES.values() else "")
    L.append(f"\\noindent $k={fn.n_params}$ \\quad class {a.cls} "
             f"({AS.CLASS_NAMES[a.cls]}; {forced_label(name)})"
             f" \\quad origin: {ORIGIN[name]}{fam_txt}.\n")

    # parameter table
    lin = fn.linear_bases is not None
    roles = DE_PARAM_ROLE.get(name, {})
    L.append("\\begin{center}\\small")
    L.append("\\begin{tabular}{@{}l l L{5.0cm} l l l@{}}")
    L.append("\\toprule code & sym. & meaning & fit bounds & DE box & $p_0$ \\\\ "
             "\\midrule")
    b = PARAM_BOUNDS.get(name)
    de = DE_BOUNDS.get(name)
    for j, (code, sym, meaning) in enumerate(PARAMS[name]):
        if lin:
            trf = "exact LSQ"
        elif b is None:
            trf = "free (LM)"
        else:
            trf = interval(b[0][j], b[1][j])
        dbox = interval(*de[j]) if de and not lin else "---"
        if code in roles and not lin:
            dbox += " " + ROLE_TEX[roles[code]]
        p0 = "---" if lin else f"${fmt_num(DEFAULT_P0[name][j])}$"
        L.append(f"\\texttt{{{tex_esc(code)}}} & ${sym}$ & {meaning} & {trf} "
                 f"& {dbox} & {p0} \\\\")
    L.append("\\bottomrule\\end{tabular}\\end{center}")

    # estimation and domain
    est = []
    if lin:
        bases = ", ".join(BASIS_TEX[g.__name__] for g in fn.linear_bases)
        est.append("linear in its parameters, solved exactly by least squares "
                   f"on the basis ${bases}$; no bounds, start or DE search")
    elif b is None:
        est.append("nonlinear least squares, unconstrained (Levenberg--Marquardt)")
    else:
        est.append("nonlinear least squares in a box "
                   "(trust-region reflective)")
    if fn.requires_positive_x:
        est.append("points with $x\\le0$ are dropped before fitting")
    L.append(f"\\noindent\\textit{{Estimation.}} {'; '.join(est)}.\n")

    # characteristic points
    pts = POINTS.get(name, [])
    if pts:
        L.append("\\noindent\\textit{Characteristic points.}")
        L.append("\\begin{itemize}[leftmargin=1.5em,itemsep=1pt,topsep=2pt]")
        for pt in pts:
            kind, loc, val, cond = pt[:4]
            where = pt[5] if len(pt) > 5 else {}
            w = "".join(f", \\quad ${k} = {v}$" for k, v in where.items())
            c = f" \\quad ({cond})" if cond else ""
            L.append(f"\\item {KIND_LABEL[kind]}: $N^{{*}} = {loc}$, "
                     f"$f(N^{{*}}) = {val}${w}{c}")
        L.append("\\end{itemize}")
    else:
        L.append(f"\\noindent\\textit{{Characteristic points.}} "
                 f"{NO_POINTS.get(name) or 'none'}.\n")

    # large-N behaviour
    cond = AS.conditions_text(name)
    cond = cond[0].upper() + cond[1:]
    L.append(f"\\noindent\\textit{{Large $N$.}} ${a.limit_tex}$. "
             f"{cond}. Tail controlled by "
             f"{a.tail_params}; {AS.warning_text(name)}.\n")

    # relations
    rel = []
    for (cx, sx), cond in NESTS.items():
        if cx == name:
            rel.append(f"contains \\texttt{{{tex_esc(sx)}}} at {cond}")
        elif sx == name:
            rel.append(f"special case of \\texttt{{{tex_esc(cx)}}} at {cond} "
                       f"(in {tex_esc(cx)}'s parameters)")
    if rel or name in NOTES:
        txt = "; ".join(rel)
        txt = (txt[0].upper() + txt[1:] + ". ") if rel else ""
        L.append(f"{{\\sloppy\\noindent\\textit{{Relations.}} {txt}"
                 f"{NOTES.get(name, '')}\\par}}\n")

    # python
    L.append(f"\\noindent\\textit{{Python}} (\\texttt{{functions."
             f"{tex_esc(fn.func.__name__)}}}):")
    L.append("\\begin{lstlisting}[style=catalogue]")
    L.append(py_source(fn))
    L.append("\\end{lstlisting}\n")
    return "\n".join(L)


HEADER = "% GENERATED by paper/build_catalogue.py from the registry -- do not edit.\n"


def chip(hex_color: str) -> str:
    """Colored square in a figure color (figstyle); needs only xcolor.

    The squares tie the table to Fig. 1: class hue on the block heading,
    the form's own shade on its row (15 Nov 2026).
    """
    h = hex_color.lstrip("#").upper()
    assert re.fullmatch(r"[0-9A-F]{6}", h), hex_color
    return f"\\textcolor[HTML]{{{h}}}{{\\rule[-0.05em]{{0.7em}}{{0.7em}}}}"


def family_brace(lines_above: int) -> str:
    """Right brace next to two rows of the table that are one family.

    Zero-width and smashed, so it changes neither the column width nor the
    row height.  Lengths are in em and \\baselineskip, so the brace follows
    the font size of the table it is read into.
    """
    # The brace spans from the top of the first row's first line to just
    # below the second row's baseline.  A delimiter is centered on the math
    # axis (about 0.23 baselineskip above the baseline), so the brace is
    # built symmetric and then raised to the middle of that span.
    span = lines_above + 0.85
    lift = (lines_above + 0.55) / 2 - 0.23
    return ("\\makebox[0pt][l]{\\hspace*{9.6em}\\smash{"
            f"\\raisebox{{{lift:.3f}\\baselineskip}}{{$\\left.\\vcenter{{\\hbox{{"
            f"\\rule{{0pt}}{{{span:.2f}\\baselineskip}}}}}}\\right\\}}$}}}}}}")


def render_table() -> str:
    L = [HEADER.rstrip(),
         "% Class key: A persistent growth, B nonzero ceiling, C algebraic "
         "decline,", "% D exponential-family decline, E lognormal decline, "
         "F local polynomial."]
    for i, (c, ns) in enumerate(ORDER.items()):
        if i:
            L.append("\\addlinespace[2pt]")
        # A zero-width box, so the heading runs over the empty cells without
        # wrapping.  No \multicolumn: as the first row of an \input file it
        # gives "Misplaced \omit".
        L.append(f"\\makebox[0pt][l]{{{chip(figstyle.CLASS_HUE[c])}~"
                 f"\\textbf{{{c} --- {AS.CLASS_NAMES[c]}}}}} & & & & \\\\*[1pt]")
        for j, n in enumerate(ns):
            # display names, as in the master table (tab_master.tex), so a
            # reader can match the two tables (15 Nov 2026)
            lab = tex_esc(FUNCTION_MAP[n].display_name)
            # "Interference (= Gamma Peak)": the remark goes on a second
            # line, indented by the width of the color square
            lab, _, remark = lab.partition(" (= ")
            n_lines = 2 if remark else 1
            if remark:          # outside the link: no line break in a link
                remark = f"\\newline\\hspace*{{1em}}(= {remark}"
            # A family of two forms (hamann/gamma_peak, amdahl/mm): a brace
            # joins the two rows.  It is drawn from the second row and
            # reaches up over the first, whose line count sets its height.
            brace = ""
            if j and canonical_func_name(ns[j - 1]) == canonical_func_name(n):
                brace = family_brace(prev_lines)
            prev_lines = n_lines
            # no page break between the two rows of a family: the brace is
            # drawn from the second row and would reach into the table head
            keep = "*" if (j + 1 < len(ns) and canonical_func_name(ns[j + 1])
                           == canonical_func_name(n)) else ""
            L.append(f"{brace}{chip(figstyle.FUNC_COLOR[n])}~\\hyperref[fn:{n}]{{{lab}}}{remark} "
                     f"& ${AS.ASYMPTOTICS[n].formula_tex}$ "
                     f"& {FUNCTION_MAP[n].n_params} & {c} & {ORIGIN[n]} \\\\{keep}")
    return "\n".join(L) + "\n"


def render_body() -> str:
    L = [HEADER,
         "\\lstdefinestyle{catalogue}{language=Python,basicstyle=\\ttfamily"
         "\\footnotesize,columns=fullflexible,keepspaces=true,frame=leftline,"
         "framerule=0.6pt,xleftmargin=1em,showstringspaces=false,"
         "aboveskip=2pt,belowskip=4pt}",
         "",
         f"This catalogue lists all {N_REGISTERED} registered forms "
         f"({N_FAMILIES} families) with everything the fitting pipeline uses. "
         "Here $x$ is the scaled feature (the $N$ of the main text) and "
         "$x>0$ is the common support. For each form it gives the formula, "
         "the parameter count $k$ (the AICc penalty counts $K=k+1$, the noise "
         "variance included), the nominal large-$N$ class and whether the "
         "registry bounds force it, and the origin. A parameter table follows "
         "with the symbol, meaning, the box of the local fit (trust-region "
         "reflective; ``free (LM)'' is unconstrained Levenberg--Marquardt), "
         "the differential-evolution search box and the default start $p_0$. "
         "A DE entry marked $\\times1/x_{\\min}$, $\\times1/x_{\\min}^2$ or "
         "$\\times x_{\\max}$ is widened per dataset by that factor "
         "(config.scaled\\_de\\_bounds); dataset-specific starts in "
         "config.DATASET\\_P0\\_OVERRIDES are not listed. Each entry then "
         "gives the characteristic points in closed form ($W_0$, $W_{-1}$ "
         "are the branches of the Lambert $W$ function), the large-$N$ "
         "behaviour with its parameter conditions (counts refer to the corpus "
         "fits), the exact special-case relations, and the Python source "
         "that is fitted. Functions return NaN, never raise, outside their "
         "domain.",
         "",
         "Every formula, point location and point value printed here is "
         "translated back to a symbolic expression and checked numerically: "
         "the formula against the Python callable, a maximum by $f'=0$, "
         "$f''<0$, an inflection by $f''=0$, and each value against the "
         "callable (paper/build\\_catalogue.py, run by verify\\_consistency.py).",
         ""]
    for c, ns in ORDER.items():
        L.append(f"\\subsection{{Class {c} --- {AS.CLASS_NAMES[c]}}}")
        L.append("")
        for n in ns:
            L.append(entry(n))
    return "\n".join(L)


def render_doc() -> str:
    return HEADER + r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb}
\usepackage{array,booktabs,longtable}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{listings}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black]{hyperref}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}

\title{Function catalogue of the scalability-fitting library}
\author{Generated from \texttt{functions.py} by \texttt{paper/build\_catalogue.py}}
\date{\today}

\begin{document}
\maketitle
\tableofcontents

\section{Overview}
""" + (
        "{\\small\n\\begin{longtable}{L{2.6cm} L{5.2cm} c c L{4.6cm}}\n"
        f"\\caption{{The {N_REGISTERED}-function library by nominal large-$N$ "
        "class: formula, parameter count $k$, class and origin. hamann and "
        "gamma\\_peak (one formula under $c\\to-c$) and amdahl and mm (one "
        "formula on their interiors) count as one family each, so the "
        f"library is {N_FAMILIES} families. Names link to the entries.}}"
        "\\\\\n\\toprule\nfunction & $f(x)$ & $k$ & class & origin \\\\\n"
        "\\midrule\n\\endfirsthead\n\\toprule\nfunction & $f(x)$ & $k$ & class "
        "& origin \\\\\n\\midrule\n\\endhead\n"
        "\\input{../paper/tables/tab_formulas.tex}\n\\bottomrule\n"
        "\\end{longtable}}\n\n"
        "\\section{Catalogue}\n\\input{../paper/tables/supp_function_catalogue.tex}\n\n"
        "\\bibliographystyle{unsrtnat}\n\\bibliography{../paper/refs}\n"
        "\\end{document}\n")


def render_json() -> str:
    def num(v):
        v = float(v)
        return str(v) if np.isinf(v) else v

    out = []
    for c, ns in ORDER.items():
        for n in ns:
            fn = FUNCTION_MAP[n]
            a = AS.ASYMPTOTICS[n]
            sm = symmap_of(n)
            b = PARAM_BOUNDS.get(n)
            de = DE_BOUNDS.get(n)
            params = []
            for j, (code, sym, meaning) in enumerate(PARAMS[n]):
                params.append({
                    "code": code, "tex": sym, "meaning": meaning,
                    "p0": num(DEFAULT_P0[n][j]),
                    "fit_bounds": None if b is None else [num(b[0][j]), num(b[1][j])],
                    "de_box": None if de is None else [num(de[j][0]), num(de[j][1])],
                    "de_scaling": DE_PARAM_ROLE.get(n, {}).get(code)})
            points = []
            for pt in POINTS.get(n, []):
                where = dict(pt[5]) if len(pt) > 5 else {}
                loc = tex_to_sympy(pt[1], sm, where)
                where["N^{*}"] = pt[1]
                points.append({"kind": pt[0], "location_tex": pt[1],
                               "value_tex": pt[2], "condition_tex": pt[3],
                               "where_tex": pt[5] if len(pt) > 5 else {},
                               "location_sympy": str(loc),
                               "value_sympy": str(tex_to_sympy(pt[2], sm, where))})
            out.append({
                "name": n, "display_name": fn.display_name,
                "python_callable": f"functions.{fn.func.__name__}",
                "k": fn.n_params, "class": c, "class_name": AS.CLASS_NAMES[c],
                "class_forced_by_bounds": n in AS.FORCED_CLASS,
                "family": canonical_func_name(n),
                "formula_tex": a.formula_tex,
                "formula_sympy": str(formula_expr(n)),
                "formula_registry": fn.formula,
                "linear_in_parameters": fn.linear_bases is not None,
                "requires_positive_x": fn.requires_positive_x,
                "parameters": params, "points": points,
                "large_n_limit_tex": a.limit_tex,
                "special_cases": [{"of": cx, "condition_tex": cond}
                                  for (cx, sx), cond in NESTS.items() if sx == n],
                "origin_tex": ORIGIN[n]})
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


OUTPUTS = {OUT_TABLE: render_table, OUT_BODY: render_body,
           OUT_DOC: render_doc, OUT_JSON: render_json}


def _unrev(s: str) -> str:
    """Drop the revision marks \\rev{...} that paper/mark_revisions.py puts
    around changed cells, keeping their content (braces balanced)."""
    out, i = [], 0
    while True:
        j = s.find("\\rev{", i)
        if j < 0:
            return "".join(out) + s[i:]
        out.append(s[i:j])
        k, depth = j + 5, 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[k], 0)
            k += 1
        out.append(_unrev(s[j + 5:k - 1]))
        i = k


def stale_outputs() -> list:
    """Generated files whose content differs from a fresh render (revision
    marks ignored)."""
    stale = []
    for path, render in OUTPUTS.items():
        if not os.path.exists(path) or _unrev(open(path).read()) != render():
            stale.append(os.path.relpath(path, ROOT))
    return stale


def build_pdf() -> None:
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-quiet",
                    os.path.basename(OUT_DOC)], cwd=DOCS, check=True)
    subprocess.run(["latexmk", "-c", os.path.basename(OUT_DOC)], cwd=DOCS,
                   check=True)
    bbl = OUT_DOC[:-4] + ".bbl"            # latexmk -c keeps it
    if os.path.exists(bbl):
        os.remove(bbl)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    errs = check_all()
    for e in errs:
        print(f"  FAIL  {e}")
    if errs:
        return 1
    print(f"catalogue checks passed: {N_REGISTERED} formulas, "
          f"{sum(len(v) for v in POINTS.values())} characteristic points")
    if "--check" in argv:
        stale = stale_outputs()
        for s in stale:
            print(f"  STALE {s} (rerun paper/build_catalogue.py)")
        return 1 if stale else 0
    for path, render in OUTPUTS.items():
        with open(path, "w") as fh:
            fh.write(render())
        print(f"wrote {os.path.relpath(path, ROOT)}")
    if "--pdf" in argv:
        build_pdf()
        print(f"wrote {os.path.relpath(OUT_DOC[:-4] + '.pdf', ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
