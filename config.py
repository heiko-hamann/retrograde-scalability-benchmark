"""
config.py — All constants, dataset metadata, and initial-parameter knowledge.

This is the single file to edit when:
  - Adding a new dataset
  - Tuning fitting hyperparameters
  - Adjusting search bounds for differential_evolution
"""

import os
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
# datasets/ is split by provenance:
#   digitized/  — corpus CSVs (1.csv..33.csv) extracted from published figures
#   generated/  — data produced by our own local implementations
#                 (toy_*.csv from sims/, 22_raw.csv from benchmarks/)
DATASET_DIR   = os.path.join(BASE_DIR, "datasets", "digitized")
GENERATED_DIR = os.path.join(BASE_DIR, "datasets", "generated")
# supplied/ — exact numeric values provided by the original authors (not
# digitized, not ours). ds35-ds40 are the LMAPF-R2 Causal-PIBT curves supplied
# by the authors of Jiang et al. (arXiv:2608.05588); they carry real replicate
# sigma in a y_sd column. Withheld from the public release.
SUPPLIED_DIR  = os.path.join(BASE_DIR, "datasets", "supplied")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
N_DATASETS   = 41

# ---------------------------------------------------------------------------
# Dataset labels & y-axis labels
# ---------------------------------------------------------------------------
# Datasets 4 and 15 had y-transforms applied during curation (see datasets/):
#   ds04: y_stored = 1200 - y_raw   (inverted Lerman latency)
#   ds15: y_stored = y_raw^2 / x    (normalised coverage metric)
# No further transform is needed in the fitting script; the labels below
# ensure plot axes are correctly annotated.

DATASET_LABELS = {i: f"ds{i:02d}" for i in range(1, N_DATASETS + 1)}

DATASET_Y_LABELS = {
    1:  "throughput",
    2:  "throughput",
    3:  "performance",
    4:  "1200 − latency (ms)",
    5:  "throughput",
    6:  "performance",
    7:  "performance",
    8:  "performance",
    9:  "performance",
    10: "performance",
    11: "success rate",
    12: "throughput",
    13: "conductivity (S/cm)",
    14: "collective response",
    15: "y² / x  (coverage metric)",
    16: "tracking performance",
    17: "escape time per target τ",
    18: "pucks collected",
    19: "conductivity (mS/cm)",
    20: "performance",
    21: "T / t_s (norm. completion time)",
    22: "throughput (queries/sec)",
    23: "reward/step",
    24: "foraging success (events/min)",
    25: "throughput",
    26: "v̄/v₀ (norm. velocity)",
    27: "throughput",
    28: "collective accuracy",
    29: "mean absorption time",
    30: "attack rate",
    31: "collected items",
    32: "performance",
    33: "performance",
    34: "collaboration rate [1/min]",
    35: "throughput (goals/timestep)",
    36: "throughput (goals/timestep)",
    37: "throughput (goals/timestep)",
    38: "throughput (goals/timestep)",
    39: "throughput (goals/timestep)",
    40: "throughput (goals/timestep)",
    41: "collaboration rate [1/min]",
}

DATASET_DESCRIPTIONS = {
    1:  "Car traffic (1_carTraffic)",
    2:  "Car traffic (2_carTraffic)",
    3:  "Denebourg ant foraging",
    4:  "Lerman robot foraging (y inverted)",
    5:  "Task allocation (BruPin 2014)",
    6:  "Ma swarm performance",
    7:  "Bucket brigading (7a)",
    8:  "Lerman-Galstyan foraging (8a)",
    9:  "Rosenfeld team coordination (9a)",
    10: "Hamann ARCS 2018 network",
    11: "Taxis success rate",
    12: "Car traffic (duplicate of ds01)",
    13: "HNO₃ electrolyte conductivity, 20 °C isotherm (Haase 1965; file 13_20)",
    14: "Collective response to a localised perturbation vs number of "
        "interacting neighbours (Mateo, Kuan & Bouffanais 2017, Sci. Rep. "
        "7:10388, random topology)",
    15: "Coverage (y²/x transform)",
    16: "Heterogeneous swarm tracking (arXiv:2207.13523)",
    17: "Collective chase-escape dynamics",
    18: "Competitive multi-swarm puck collection",
    19: "LiPF6 electrolyte conductivity vs salt fraction",
    20: "Distributed odor source localization",
    21: "Cooperative excavation completion time",
    22: "MySQL scalability (sysbench OLTP RW)",
    23: "Robot swarm object manipulation reward",
    24: "Juvenile trout foraging success vs group size",
    25: "Automated warehousing multi-robot throughput",
    26: "N-bead swimmer locomotion (neuroevolution, rise-then-fall)",
    27: "Multi-robot foraging throughput (s=6, d=1)",
    28: "Collective decision accuracy vs competition",
    29: "Zero-temperature Ising dynamics on random graphs: mean absorption "
        "time vs mean degree (not an order parameter; a relaxation time)",
    30: "Sailfish group hunting attack rate",
    31: "Multi-robot foraging collected items (4 areas)",
    32: "PDE solver scalability",
    33: "LiFePO4 battery fast charge performance",
    34: "Stick pulling, real robots (Ijspeert et al. 2001, Fig. 9 left). "
        "n=5 (N=2..6) — EXCLUDED from aggregates on sample-size grounds: "
        "AICc's n-k-1 denominator is undefined at k=4 and near-degenerate "
        "at k=3, so only k<=2 functions are comparable. Its scientific "
        "value is as the truncated window whose ground truth we possess "
        "independently (ARGoS toys 107-109); see docs/RESULTS_STICK_PULLING.md "
        "and datasets/digitized/34_README.md",
    35: "LMAPF-R2 lifelong MAPF throughput, empty-32-32 map (Causal PIBT / "
        "NORL baseline; Jiang et al., arXiv:2608.05588 Fig. 5)",
    36: "LMAPF-R2 lifelong MAPF throughput, random-32-32-10 map (Causal PIBT)",
    37: "LMAPF-R2 lifelong MAPF throughput, random-32-32-20 map (Causal PIBT)",
    38: "LMAPF-R2 lifelong MAPF throughput, warehouse_small map (Causal PIBT)",
    39: "LMAPF-R2 lifelong MAPF throughput, sortation_small map (Causal PIBT)",
    40: "LMAPF-R2 lifelong MAPF throughput, Paris_1_256_small map (Causal PIBT). "
        "The published window ends BEFORE the peak (N*=384) — see "
        "docs/RESULTS_LMAPF.md B3",
    41: "Stick pulling, ARGoS regeneration (envelope: optimal total "
        "collaboration rate over gripping time, N=2..32, 120 seeds/point; "
        "superlinear onset at low N; our own generated data, "
        "datasets/generated/toy_stick_pulling_envelope.csv). "
        "Registered 30 Aug 2026, v2-only",
}

# ---------------------------------------------------------------------------
# Datasets excluded from AGGREGATE statistics (still fitted & archived)
# ---------------------------------------------------------------------------
# ds12 is byte-identical to ds01 (car traffic; see DATASET_DESCRIPTIONS[12]).
# Counting it as an independent dataset would pseudo-replicate every headline
# statistic (electrolyte2's win count, perturbation tallies, medians).
#
# ds34 (stick pulling, real robots) is excluded for a different reason: n=5.
# AICc divides by n-k-1, so k=4 functions are undefined and k=3 carries a ~+40
# penalty no fit can overcome; a "winner" there would be an artefact of the
# sample size, and the C8 ladder study measured exactly how misleading that
# window's ranking is (docs/RESULTS_STICK_PULLING.md 5.1).  It is registered
# for corpus completeness and fitted for its own plot/metrics row.
#
# Both are kept in the fit loop and archive for schema uniformity but filtered
# out of every aggregate count.  Corpus size for reporting: 32 unique datasets.
# ds35-ds40 (LMAPF-R2) are six curves from ONE system, one algorithm and one
# code base, differing only in map. Counting them as six independent datasets
# would pseudo-replicate every aggregate exactly as ds12 would (their winners
# are strongly correlated: gunther takes 3/6 published windows). They are
# registered and fitted for their own rows and for the window/extrapolation
# studies in docs/RESULTS_LMAPF.md, but held out of aggregates until a single
# representative is chosen. Flip any subset back in by editing this set.
# ds41 (stick-pulling envelope, added 30 Aug 2026) is excluded here ONLY to
# keep the FROZEN v1 aggregates untouched; it is a full member of corpus v2.
# LEGACY (v1 only).  No analysis script reads this any more — every aggregate
# the paper quotes filters on CORPUS_V2_SET below (frozen 2026-09, review C1).
EXCLUDED_DATASETS = {12, 34, 35, 36, 37, 38, 39, 40, 41}

# ---------------------------------------------------------------------------
# Corpus v2 (cleanup decided 29 Aug 2026; docs/CORPUS_V2.md has the full map)
# ---------------------------------------------------------------------------
# REVERSIBLE BY CONSTRUCTION: no file is renamed, no internal id changes, the
# archive and all results stay keyed by v1 ids forever. v2 is a VIEW: a drop
# set plus a contiguous paper-facing renumbering. To revert, stop importing
# the V2 names (or flip CORPUS_V2_ACTIVE and grep for its consumers).
#
# Drops and why:
#   12          byte-identical duplicate of ds01
#   3, 21, 34   too small (n = 5, 8, 5)
#   35-39       LMAPF maps redundant with the one kept representative:
#               ds40 (Paris_1_256_small), chosen 29 Aug — the map whose
#               published window ends before the peak. ds40 COUNTS in v2
#               aggregates (one system, one vote).
# v2 aggregates use ALL v2 ids — no exclusion asterisks. EXCLUDED_DATASETS
# above keeps its v1 semantics for legacy scripts.
CORPUS_V2_ACTIVE = True
CORPUS_V2_DROPPED = {3, 12, 21, 34, 35, 36, 37, 38, 39}
CORPUS_V2_IDS = [i for i in range(1, N_DATASETS + 1)
                 if i not in CORPUS_V2_DROPPED]          # 32 datasets (incl. ds41)
N_DATASETS_V2 = len(CORPUS_V2_IDS)
# FROZEN 2026-09 (review finding C1: the paper drifted between 31 and 32).
# The benchmarked corpus is these 32 ids and nothing else.  Every aggregate the
# paper quotes filters to CORPUS_V2_SET; all 41 ids are still fitted and
# archived.  Changing this assert is a corpus redefinition, not a tweak.
assert N_DATASETS_V2 == 32, f"corpus v2 frozen at 32, got {N_DATASETS_V2}"
CORPUS_V2_SET = frozenset(CORPUS_V2_IDS)
# Complement of the v2 corpus, for the `excluded` column of analysis outputs.
NOT_IN_CORPUS_V2 = frozenset(i for i in range(1, N_DATASETS + 1)
                             if i not in CORPUS_V2_SET)
V2_FROM_V1 = {old: new for new, old in enumerate(CORPUS_V2_IDS, start=1)}
V1_FROM_V2 = {new: old for old, new in V2_FROM_V1.items()}

# ---------------------------------------------------------------------------
# Per-dataset x-axis labels for plots (most systems are group-size N, but
# several use a different independent variable — see PROJECT_REVIEW P1.8 and
# the x-axis audit of 2026-08-29, which added ds01/02/10/13/22/28/32 here).
# ---------------------------------------------------------------------------
DEFAULT_X_LABEL = "group size N"
DATASET_X_LABELS = {
    1:  "vehicle accumulation",       # MFD, Thessaloniki network
    2:  "vehicle density (veh/km)",   # Kerner-Rehborn fundamental diagram
    6:  "control parameter",          # Ma swarm, x in [1e-4, 0.05]
    10: "sensor range r",
    # ds14 (v2 ds12) sweeps the outdegree k of the interaction network at a
    # FIXED swarm size N = 2048 (Mateo, Kuan & Bouffanais 2017); without this
    # entry it fell back to DEFAULT_X_LABEL "group size N", which is wrong.
    14: "interacting neighbours k",             # ARCS 2018 Fig. 5a, N=100 robots fixed
    13: "HNO₃ concentration (wt%)",   # Haase 1965, 20 °C isotherm
    19: "salt mole fraction",         # LiPF6 electrolyte conductivity
    22: "client threads",             # sysbench OLTP concurrency
    28: "competition strength β",     # n=25 curve of the source figure
    29: "mean degree",                # Ising on random graphs
    32: "MPI ranks",                  # PDE solver strong scaling
    33: "C-rate",                     # LiFePO4 fast-charge
    34: "number of robots",           # stick pulling
    35: "number of agents",           # LMAPF-R2 (ds35-ds40)
    36: "number of agents",
    37: "number of agents",
    38: "number of agents",
    39: "number of agents",
    40: "number of agents",
    41: "number of robots",          # stick pulling (ARGoS envelope)
}

# ---------------------------------------------------------------------------
# What the x-axis actually scales (audit 2026-08-29, verified against source
# PDFs and digitization workspaces). Four classes over the corpus:
#   count       — number of units sharing a FIXED environment (robots, animals,
#                 vehicles, MAPF agents, swimmer beads, threads, MPI ranks);
#                 because the arena/road/map/server is held fixed, every count
#                 sweep is de facto a density sweep — the interference
#                 mechanism behind the rise-then-fall shape
#   density     — intensive units-per-space variable, not a raw count
#   composition — concentration / mole fraction / physical drive rate
#   coupling    — interaction strength, range, degree, or control parameter
#                 swept at FIXED population size
# Consumers: DATASET_X_TYPE.get(ds, DEFAULT_X_TYPE).
# ---------------------------------------------------------------------------
DEFAULT_X_TYPE = "count"
DATASET_X_TYPE = {
    2:  "density",      # veh/km (Kerner-Rehborn)
    6:  "coupling",     # model control parameter (Hamann Diplomarbeit 2006)
    10: "coupling",     # sensor range r at N=100 (ARCS 2018 Fig. 5a)
    13: "composition",  # HNO3 wt%, 20 °C isotherm (Haase 1965 — electrolyte,
                        #   NOT foraging; same family as ds19)
    19: "composition",  # LiPF6 salt mole fraction
    28: "coupling",     # competition strength beta at n=25
    29: "coupling",     # mean degree of the random graph
    33: "composition",  # C-rate
}

# ---------------------------------------------------------------------------
# Default initial parameters (from gnuplot fitting.plt files)
# Order matches the function signature: func(x, *params)
# ---------------------------------------------------------------------------

DEFAULT_P0 = {
    # [a1, b1, c1]
    "gunther":          np.array([-0.032,    0.0013,    19.0]),
    # [a2, b2, c2]
    "hamann":           np.array([37.6328,   1.01157,  -0.0330139]),
    # [a3, b3]
    "hamel":            np.array([0.001,     0.001]),
    # [a4, b4]
    "electrolyte":      np.array([1.0,       0.1]),
    # [a5, b5, c5]
    "electrolyte2":     np.array([1.0,       0.1,       0.001]),
    # [a6, b6]
    "hayes":            np.array([0.007,     1e-5]),
    # [a7, b7]
    "f":                np.array([165.445,   0.034431]),
    # [a8, b8, c8]   — linear model, lstsq ignores these
    "g":                np.array([1.0,       1.0,       0.0]),
    # [beta, mu, c9]
    "gumbel":           np.array([32.0889,   35.3533,   37241.4]),

    # --- New candidates ---
    # [lam]  — linear model, lstsq ignores
    "linear":           np.array([1.0]),
    # [a, b]
    "power_law":        np.array([1.0,       1.0]),
    # [sigma, alpha]
    "amdahl":           np.array([1.0,       0.1]),
    # [a, b]  (Vmax, Km)
    "mm":               np.array([1.0,       1.0]),
    # [a, b]
    "neg_exp":          np.array([1.0,       0.1]),
    # [a, b]  — linear model, lstsq ignores
    "log_linear":       np.array([1.0,       0.0]),
    # [a, b, n]  (Vmax, K, Hill coeff)
    "hill":             np.array([1.0,       1.0,       2.0]),
    # [L, k, x0]
    "logistic":         np.array([1.0,       0.1,       10.0]),
    # [a, b, c]
    "gompertz":         np.array([1.0,       5.0,       0.1]),
    # [a, b, c]
    "weibull":          np.array([1.0,       1.0,       1.5]),
    # [a, b, c]  — linear model, lstsq ignores
    "quad_peak":        np.array([0.0,       1.0,      -0.01]),
    # [a, b, K, c]
    "double_power":     np.array([1.0,       1.0,       10.0,   2.0]),
    # [a, b, c, d]
    "gen_hamann":       np.array([1.0,       1.0,      -0.1,    1.0]),
    # [a, b, c]
    "planck":           np.array([1.0,       2.0,       0.1]),

    # --- Result 3 candidates ---
    # [L, k, x0, nu]
    "richards":         np.array([1.0,       0.1,       10.0,   1.0]),
    # [a, mu, sigma]
    "lognormal_peak":   np.array([1.0,       1.0,       0.5]),
    # [a, b, c]
    "gamma_peak":       np.array([1.0,       1.5,       0.1]),

    # --- SR-discovered candidates (Phase 4.3, docs/RESULTS_SR.md) ---
    # [a, b, c, d]
    "sqrt_affine":      np.array([0.0,       1.0,       1.0,    0.0]),
    # [a, b, c]
    "double_gompertz":  np.array([1.0,      -0.02,      0.03]),
}

# Dataset-specific p0 overrides (supersede defaults for that dataset only)
DATASET_P0_OVERRIDES = {
    2:  {
        "gumbel":     np.array([13.7, 21.2, 70608.0]),
        # ds02: near-optimal seed in small-d basin (d≈0.062) found by Nelder-Mead grid
        "gen_hamann": np.array([8.2e66, 11.26, -149.95, 0.062]),
    },
    3:  {
        "gumbel":     np.array([13.7, 21.2, 70608.0]),
        # ds03: near-optimal seed (small d≈0.16) found by Nelder-Mead grid refinement
        "gen_hamann": np.array([5.8e54, 24.58, -123.6, 0.162]),
    },
    4:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    5:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    6:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    7:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    8:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    9:  {"gumbel": np.array([13.7, 21.2, 70608.0])},
    13: {
        "hamann": np.array([0.0175642, 1.64466, -0.0573713]),
        "gumbel": np.array([13.7, 21.2, 70608.0]),
    },
    14: {
        "hamel":  np.array([0.5, 0.5]),
        "gumbel": np.array([13.7, 21.2, 70608.0]),
        # gen_hamann found R²=0.998 at a≈0.043, b≈0.70, c≈0; warm-start hamann here
        "hamann": np.array([0.043, 0.70, -0.001]),
    },
    # ds21: pure decline from x=2; lognormal_peak best attractor is extreme params
    # (a~1e38, mu~-255, sigma~20 found by TRF maxfev=50K); start close so maxfev=10K converges
    21: {
        "lognormal_peak": np.array([3.5e38, -255.0, 19.7]),
    },
    # ds16: near-optimal seed (small d≈0.064) found by Nelder-Mead grid refinement
    16: {
        "gen_hamann": np.array([1.51e52, 9.09, -122.6, 0.064]),
    },
    # ds31: near-optimal seed (small d≈0.066) found by Nelder-Mead grid refinement
    31: {
        "gen_hamann": np.array([1.25e33, 6.49, -72.6, 0.066]),
    },
    # ds32: x∈[27K,1M] — exponential-rate params need tiny values
    32: {
        # f peak at x=x_peak≈987630: b7=1/987630, a7=y_max·b7·e
        "f":      np.array([1.14e-12, 1.01e-6]),
        # gumbel: place mode beyond x_max so data sits on rising left flank
        "gumbel": np.array([5.0e5, 2.0e6, 2.42]),
        # planck near-optimal: b=5.04, c≈5.35e-6 found by Nelder-Mead grid search
        "planck": np.array([5.09e-35, 5.04, 5.35e-6]),
        # double_power near-optimal found by constrained Nelder-Mead grid search
        "double_power": np.array([6.79e-23, 2.72, 8.059e5, 4.22]),
    },
    # ds06: x∈[1e-4, 0.05], peak at x≈0.015 — planck c must be ~134 (>> DE old upper 20)
    6: {
        "planck": np.array([1.26e4, 1.81, 133.9]),
    },
}

# ---------------------------------------------------------------------------
# Parameter bounds for curve_fit (Trust-Region-Reflective)
# None means use Levenberg-Marquardt (unconstrained)
# Format: (lower_bounds_list, upper_bounds_list)
# ---------------------------------------------------------------------------

INF = np.inf

PARAM_BOUNDS = {
    "gunther":      None,
    "hamann":       ([1e-9, -INF, -INF],       [INF, INF, INF]),
    "hamel":        ([1e-300, 1e-300],          [INF, INF]),
    "electrolyte":  None,
    "electrolyte2": None,
    "hayes":        None,
    "f":            ([1e-9, 1e-9],             [INF, INF]),
    "g":            None,
    "gumbel":       ([1e-6, -INF, 1e-9],       [INF, INF, INF]),
    # new
    "linear":       None,                       # linear model
    "power_law":    ([1e-300, -INF],            [INF, INF]),   # a > 0
    "amdahl":       ([1e-300, 0.0],             [INF, 1.0]),   # sigma>0, alpha in [0,1]
    "mm":           ([1e-9, 1e-9],             [INF, INF]),   # Vmax,Km > 0
    "neg_exp":      ([1e-9, 1e-9],             [INF, INF]),   # a,b > 0
    "log_linear":   None,                       # linear model
    "hill":         ([1e-9, 1e-9, 0.1],        [INF, INF, 20.0]),
    "logistic":     ([1e-9, 1e-9, -INF],       [INF, INF, INF]),
    "gompertz":     ([1e-9, 1e-9, 1e-9],       [INF, INF, INF]),
    "weibull":      ([1e-9, 1e-9, 0.1],        [INF, INF, 20.0]),
    "quad_peak":    None,                       # linear model
    "double_power": ([1e-300, 0.01, 1e-300, 0.1], [INF, 15.0, INF, 20.0]),
    "gen_hamann":   ([1e-9, -INF, -INF, 0.01], [INF, INF,  0.0, 5.0]),
    "planck":       ([1e-300, 0.01, 1e-9],       [INF, 15.0, 2000.0]),
    # Result 3
    "richards":     ([1e-9, -INF, -INF, 0.1],  [INF, INF, INF, 20.0]),
    "lognormal_peak": ([1e-9, -INF, 1e-9],      [INF, INF, INF]),
    "gamma_peak":   ([1e-300, 1e-9, 1e-9],       [INF, 20.0, INF]),
    # SR-discovered (Phase 4.3): sqrt_affine unconstrained (domain guard via
    # nan); double_gompertz needs a>0, b<0 (collapse), c>0 (accelerating clock)
    "sqrt_affine":  None,
    "double_gompertz": ([1e-9, -1e3, 1e-9],     [INF, -1e-12, 100.0]),
}

# ---------------------------------------------------------------------------
# Differential Evolution search bounds (fallback global optimizer)
# List of (min, max) tuples, one per parameter
# ---------------------------------------------------------------------------

DE_BOUNDS = {
    "gunther":      [(-10.0,   10.0),   (-1.0,    1.0),    (1e-6,  1e7)],
    "hamann":       [(1e-9,   1e5),    (-5.0,    10.0),   (-5.0,  5.0)],
    "hamel":        [(1e-50,  100.0),  (1e-50,  100.0)],
    "electrolyte":  [(-1e5,   1e5),    (-1e5,   1e5)],
    "electrolyte2": [(-1e5,   1e5),    (-1e5,   1e5),    (-1e4,  1e4)],
    "hayes":        [(1e-9,   1e6),    (1e-9,   1e6)],
    "f":            [(1e-9,   1e9),    (1e-9,   10.0)],
    "g":            [(-1e6,   1e6),    (-1e6,   1e6),    (-1e6,  1e6)],
    "gumbel":       [(1e-6,   500.0),  (-1e4,   1e4),    (1e-6,  1e12)],
    # new
    "linear":       [(-1e6,   1e6)],
    "power_law":    [(1e-50,  1e9),    (-5.0,    5.0)],
    "amdahl":       [(1e-50,  1e9),    (0.0,     1.0)],
    "mm":           [(1e-9,   1e9),    (1e-9,   1e9)],
    "neg_exp":      [(1e-9,   1e9),    (1e-9,   100.0)],
    "log_linear":   [(-1e6,   1e6),    (-1e6,   1e6)],
    "hill":         [(1e-9,   1e9),    (1e-9,   1e9),    (0.1,   20.0)],
    "logistic":     [(1e-9,   1e9),    (1e-9,   100.0),  (-1e6,  1e6)],
    "gompertz":     [(1e-9,   1e9),    (1e-9,   1e9),    (1e-9,  100.0)],
    "weibull":      [(1e-9,   1e9),    (1e-9,   1e9),    (0.1,   20.0)],
    "quad_peak":    [(-1e6,   1e6),    (-1e6,   1e6),    (-1e6,  1e6)],
    "double_power": [(1e-50,  1e9),    (0.01,   15.0),   (1e-50, 1e9),   (0.1,  20.0)],
    "gen_hamann":   [(1e-9,   1e50),   (-5.0,   30.0),   (-500.0, 0.0),  (0.01, 5.0)],
    "planck":       [(1e-50,  1e9),    (0.01,   15.0),   (1e-9,  2000.0)],
    # Result 3
    "richards":     [(1e-9, 1e9),  (-100.0, 100.0), (-1e6, 1e6), (0.1, 20.0)],
    "lognormal_peak": [(1e-9, 1e9), (-20.0, 20.0),  (1e-9, 20.0)],
    "gamma_peak":   [(1e-50, 1e9), (1e-9,  20.0),   (1e-9, 100.0)],
    # SR-discovered (Phase 4.3)
    "sqrt_affine":  [(-1e6, 1e6),  (-1e6, 1e6),     (-1e6, 1e6), (-1e6, 1e6)],
    "double_gompertz": [(1e-9, 1e9), (-1e3, -1e-12), (1e-9, 100.0)],
}

# ---------------------------------------------------------------------------
# Fitting hyperparameters
# ---------------------------------------------------------------------------

N_RESTARTS      = 50        # random restarts per (dataset, function) pair
RESTART_SPREAD  = 3.0       # log-space spread factor for perturbing p0
MAX_FEVAL       = 10_000    # maxfev per curve_fit call
DE_MAXITER      = 1000      # differential_evolution max iterations
DE_POPSIZE      = 15        # differential_evolution population size
DE_TOL          = 1e-7      # differential_evolution convergence tolerance
DE_TRIGGER_R2   = 0.9       # stage 2 (DE) also runs when the best local fit has R^2 below this
RANDOM_SEED     = 42

# Smallest training window any validation ladder scores (ladders S and P, the
# Fig. 3 window ladder, the LMAPF ladder).  Under AICc with K = k + 1 the
# correction is finite only for n > k + 2, so the four-parameter forms need
# n >= 7; on a shorter window only part of the library competes and the
# selection is not the benchmark's (review 8 Sep 2026; audit 2026-09-22,
# decision 2: one gate everywhere).
MIN_WINDOW_TRAIN = 7

# ---------------------------------------------------------------------------
# x-scale adaptivity of the DE search box (review B7)
# ---------------------------------------------------------------------------
# DE_BOUNDS above are absolute numbers chosen for O(1..100) x-ranges.  On the
# small-x datasets (ds06 x in [1e-4, 0.05], ds10, ds19) and the huge-x ones
# (ds32, x in [2.7e4, 1e6]) the box excludes the true optimum for any parameter
# carrying units of x or 1/x: the DE fallback then searches the wrong region.
#
# DE_PARAM_ROLE marks those parameters:
#   "rate"   parameter with units 1/x   -> the box must reach ~1/x_min
#   "rate2"  parameter with units 1/x^2 -> ~1/x_min^2
#   "scale"  parameter with units x     -> the box must reach ~x_max
# scaled_de_bounds() only ever WIDENS the box (union with the static one), so
# no optimum that was reachable before becomes unreachable.
DE_PARAM_ROLE = {
    "gunther":         {"a1": "rate", "b1": "rate2"},
    "hamann":          {"c2": "rate"},
    "hamel":           {"a3": "rate2"},
    "hayes":           {"b6": "rate2"},
    "f":               {"b7": "rate"},
    "gumbel":          {"beta": "scale", "mu": "scale"},
    "mm":              {"b": "scale"},
    "neg_exp":         {"b": "rate"},
    "hill":            {"b": "scale"},
    "logistic":        {"k": "rate", "x0": "scale"},
    "gompertz":        {"c": "rate"},
    "weibull":         {"b": "scale"},
    "double_power":    {"K": "scale"},
    "gen_hamann":      {"c": "rate"},
    "planck":          {"c": "rate"},
    "richards":        {"k": "rate", "x0": "scale"},
    "gamma_peak":      {"c": "rate"},
    "double_gompertz": {"c": "rate"},
}


def scaled_de_bounds(func_name, param_names, x):
    """DE_BOUNDS[func_name] widened to the x-range of this dataset.

    Returns a list of (lo, hi) tuples, or None when the function has no DE box.
    The returned box always CONTAINS the static one.
    """
    base = DE_BOUNDS.get(func_name)
    if base is None:
        return None
    roles = DE_PARAM_ROLE.get(func_name)
    if not roles:
        return list(base)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        return list(base)
    x_min, x_max = float(x.min()), float(x.max())
    factors = {"rate": 1.0 / x_min, "rate2": 1.0 / (x_min ** 2), "scale": x_max}
    out = []
    for j, (lo, hi) in enumerate(base):
        role = roles.get(param_names[j]) if j < len(param_names) else None
        if role is None:
            out.append((lo, hi))
            continue
        f = factors[role]
        cand = (lo * f, hi * f)
        out.append((min(lo, cand[0], cand[1]), max(hi, cand[0], cand[1])))
    return out


def n_pinned_params(func_name, param_names, values, rtol=1e-6):
    """How many fitted parameters sit ON a finite PARAM_BOUNDS wall (review B8).

    AICc charges k for every parameter; one that the data pushed onto its box
    edge is not identified by the data at all.  Counted per fit, reported as a
    per-function pinning rate in the library appendix.
    """
    b = PARAM_BOUNDS.get(func_name)
    if b is None or values is None:
        return 0
    lo_list, hi_list = b
    n = 0
    for j, v in enumerate(values):
        if v is None or not np.isfinite(v):
            continue
        for wall in (lo_list[j], hi_list[j]):
            if not np.isfinite(wall):
                continue
            scale = max(abs(wall), 1e-300)
            if abs(float(v) - wall) <= rtol * scale:
                n += 1
                break
    return n


# ---------------------------------------------------------------------------
# Digitisation noise floor — what was actually measured (review 2026-09-05 9c)
# ---------------------------------------------------------------------------
# ONE figure (Ijspeert et al. 2001 Fig. 9 left, ds34) was traced twice, by
# the sibling repo's automated pass and by an independent operator pass; on
# the 12 points both traces share, the RMS DIFFERENCE is 1.24% of the y-range
# (0.04% on thin asterisk markers, 1.42% on bold diamonds).  A difference of
# two traces with equal independent errors has sqrt(2) times the per-trace
# SD, so the per-trace figure under that assumption is 0.88%.  This is a
# single-figure calibration, not a corpus-wide one, and it measures
# extraction repeatability, not the source experiments' own uncertainty.
# datasets/digitized/34_README.md carries the table.
DIGITISATION_FLOOR = {
    "rms_diff_pct": 1.24, "per_trace_pct": 0.88, "n_shared_points": 12,
    "n_figures": 1, "marker_min_pct": 0.04, "marker_max_pct": 1.42,
    "source": "datasets/digitized/34_README.md",
}

# Jitter half-width used by the noise tests, as a fraction of the y-range
# (audit 2026-09-22, decision 1).  Uniform noise of half-width h has RMS
# h / sqrt(3); the measured PER-TRACE digitisation RMS (0.88 %; the 1.24 % is
# the difference of two traces, i.e. sqrt(2) times one trace) therefore gives
# h = 0.88 % * sqrt(3) = 1.52 %.  Only y is jittered: the calibration figure
# has a nominal integer x (no x error was measured), and additive x jitter
# pushed points to x <= 0 on 8 corpus curves, where they were then dropped
# for the positive-x forms only, so one trial compared AICc across point sets.
JITTER_LEVEL = DIGITISATION_FLOOR["per_trace_pct"] / 100.0 * 3 ** 0.5

# ---------------------------------------------------------------------------
# Objective direction and perspective (review 2026-09-05, item 11)
# ---------------------------------------------------------------------------
# The decision-regret analysis needs y to be a PERFORMANCE measure with a
# declared direction.  Until 5 Sep 2026 that was inferred from "finite y with
# a positive maximum", which establishes neither.  This table states it per
# dataset, from the source publication, and analysis_regret._orientation_ok
# asserts it.  Fields:
#   direction   "max" (larger is better) or "min" (smaller is better, on the
#               RAW scale; the stored y may already be inverted — see
#               DATASET_Y_TRANSFORM)
#   performance False for curves that are physical observables with no
#               "better" direction; they stay in the curve-fitting benchmark
#               (shape analogues) but are EXCLUDED from decision regret
#   perspective whose performance it is / what the decision variable is
DEFAULT_OBJECTIVE = {"direction": "max", "performance": True,
                     "perspective": "system-level performance of the collective;"
                                    " decision = how many units to deploy"}
DATASET_OBJECTIVE = {
    1:  {"perspective": "network throughput (MFD); decision = vehicle accumulation"},
    2:  {"perspective": "traffic flow; decision = operating density"},
    4:  {"direction": "min", "raw": "latency (ms)", "stored": "1200 - latency",
         "perspective": "foraging latency, smaller is better; regret is scored on"
                        " the RAW latency scale (performance = 1/latency)"},
    6:  {"perspective": "swarm performance vs model control parameter; decision ="
                        " parameter setting"},
    10: {"perspective": "swarm performance vs sensor range at fixed N; decision ="
                        " range setting"},
    13: {"perspective": "electrolyte conductivity; decision = concentration"},
    14: {"perspective": "collective response of the swarm; decision = number of"
                        " interacting neighbours"},
    15: {"perspective": "coverage efficiency per robot (derived metric y^2/x);"
                        " decision = number of robots"},
    17: {"perspective": "escape time per target, larger = the escaping group"
                        " survives longer (the escapees' perspective); decision"
                        " = initial number of targets"},
    19: {"perspective": "electrolyte conductivity; decision = salt fraction"},
    21: {"direction": "min", "raw": "normalised completion time",
         "perspective": "cooperative excavation time, smaller is better (v1 only,"
                        " n<=8: not in the v2 benchmark)"},
    24: {"perspective": "foraging success of the group (per-fish events/min)"},
    26: {"perspective": "swimmer locomotion speed; decision = number of beads"},
    28: {"perspective": "decision accuracy of the collective vs competition"
                        " strength; decision = beta"},
    29: {"performance": False,
         "perspective": "mean absorption time of zero-temperature Ising dynamics:"
                        " a relaxation time, NOT a performance; shape analogue"
                        " only, excluded from decision regret"},
    30: {"perspective": "attack rate of the hunting group (predators'"
                        " perspective); decision = group size"},
    32: {"perspective": "PDE-solver strong-scaling performance; decision = MPI"
                        " ranks"},
    33: {"perspective": "fast-charge performance; decision = C-rate"},
}


def dataset_objective(ds_id: int) -> dict:
    """Merged objective metadata for one dataset (defaults + overrides)."""
    return {**DEFAULT_OBJECTIVE, **DATASET_OBJECTIVE.get(ds_id, {})}


# ---------------------------------------------------------------------------
# y-transforms applied during curation (review C3)
# ---------------------------------------------------------------------------
# Two corpus curves are not the measured quantity.  ds15 in particular is the
# only "retrograde" curve in the corpus whose peak is MANUFACTURED by the
# transform: the raw coverage in data/15/data.csv rises monotonically from 39 to
# ~90 over x = 10..100, and y = coverage^2/x peaks at x = 20.  Fitting a
# retrograde law there is legitimate (efficiency per robot really does peak) but
# it is a law of a derived metric, so the master table must say so and it must
# not be counted as an observed retrograde system.  ds04 is a monotone
# relabelling (reward = 1200 - latency) and carries no such caveat.
DATASET_Y_TRANSFORM = {
    4:  "1200 - t",
    15: "y^2/x  (raw coverage monotone)",
}
# LaTeX rendering of the same, for the master tables (the plain strings above
# contain ^ and are not safe in text mode).
DATASET_Y_TRANSFORM_TEX = {
    4:  r"$1200-t$",
    15: r"$y^2\!/x$",
}
