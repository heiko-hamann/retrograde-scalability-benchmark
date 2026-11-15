"""
run_sr.py — Phase B of docs/PLAN_SYMBOLIC_REGRESSION.md: the SR search.

For each target dataset, loads the CLEAN (x, y) through the same loaders the
library uses (fit_all.load_dataset / fit_toys.load_toy — never the raw CSV),
runs PySR with a fixed operator set {+ − × ÷ ^ exp log sqrt} and a ~20-node
complexity budget, and persists the FULL Pareto front (complexity, SR loss,
expression) per seed to sr/results/<tag>_pareto.csv.

SR is stochastic: each dataset is run with 3 seeds and the union of fronts is
kept (mirrors sensitivity_seeds.py for the library).  PySR is run in
deterministic serial mode so a recorded (dataset, seed) pair regenerates its
front exactly.

Usage:
    python3.11 sr/run_sr.py --targets controls          # the two toys first
    python3.11 sr/run_sr.py --targets real              # ds02 05 08 24 32
    python3.11 sr/run_sr.py --targets all
    python3.11 sr/run_sr.py --targets ds05 --seeds 0 --niterations 20  # smoke
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import sympy as sp

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

RESULTS_DIR = os.path.join(_REPO, "sr", "results")
PYSR_OUT    = os.path.join(RESULTS_DIR, "pysr_runs")

# The worker MUST run on a native arm64 interpreter (sr/.venv): under the
# project's Rosetta python3.11, the Julia scheduler wedges mid-search and
# silently truncates every run to a ~15 s fragment.
WORKER_PYTHON = os.path.join(_REPO, "sr", ".venv", "bin", "python3")

# tag -> loader spec; loaders return the identical clean point set the
# library was fitted on (guardrail: same clean point set, always).
TARGETS = {
    "toy_sharp_onset":              ("toy",  "toy_sharp_onset",              101),
    "toy_distributed_interference": ("toy",  "toy_distributed_interference", 102),
    "ds02": ("real", 2,  2),
    "ds05": ("real", 5,  5),
    "ds08": ("real", 8,  8),
    "ds24": ("real", 24, 24),
    "ds32": ("real", 32, 32),
}
CONTROLS = ["toy_sharp_onset", "toy_distributed_interference"]
REAL     = ["ds02", "ds05", "ds08", "ds24", "ds32"]

SEEDS      = [0, 1, 2]
MAXSIZE    = 20          # complexity budget (nodes), plan §B.1
NITER      = 400         # PySR iterations per run (80 was too few: the
                         # controls failed to recover known forms — the
                         # search only used ~15 s of CPU per run)


def load_target(tag: str) -> tuple[np.ndarray, np.ndarray]:
    kind, key, _ = TARGETS[tag]
    if kind == "toy":
        from fit_toys import load_toy
        return load_toy(key)
    from fit_all import load_dataset
    return load_dataset(key)


def _julia_to_sympy_str(eq: str) -> str:
    """Julia-syntax hall-of-fame equation -> sympy-parsable string."""
    s = eq.replace("^", "**")
    s = re.sub(r"\bx0\b", "x", s)
    return s


def parse_hall_of_fame(run_tag: str) -> pd.DataFrame:
    """Parse the on-disk Pareto front of one PySR run; verifies each
    expression sympifies (unparseable rows are dropped with a note)."""
    from sr.sr_to_fitfunction import X
    hof_path = os.path.join(PYSR_OUT, run_tag, "hall_of_fame.csv")
    if not os.path.exists(hof_path):
        return pd.DataFrame(columns=["complexity", "sr_loss", "expr"])
    hof = pd.read_csv(hof_path)
    rows = []
    for _, r in hof.iterrows():
        expr_str = _julia_to_sympy_str(str(r["Equation"]).strip('"'))
        try:
            expr = sp.sympify(expr_str, locals={"x": X})
            rows.append({
                "complexity": int(r["Complexity"]),
                "sr_loss":    float(r["Loss"]),
                "expr":       sp.sstr(expr),
            })
        except Exception as e:
            print(f"    [drop unparseable] {expr_str!r}: {e}")
    return pd.DataFrame(rows)


def run_pysr(seed: int, niterations: int, run_tag: str, tag: str,
             stall_s: float = 90.0, startup_s: float = 240.0,
             timeout_s: float = 1800.0) -> pd.DataFrame:
    """
    One deterministic serial PySR run, supervised as a subprocess.

    The Rosetta-emulated Julia backend completes the search and streams the
    front to hall_of_fame.csv, but model.fit() can hang on return to Python
    (Julia scheduler parked in ijl_task_get_next) — and occasionally hangs
    silently at startup before writing anything.  So: launch
    sr/pysr_worker.py and wait until it exits, OR its hall_of_fame.csv has
    been quiet (and the worker CPU-idle) for `stall_s`, OR no front has
    appeared within `startup_s`.  Then kill it and parse whatever front is
    on disk.  Same seed -> same search -> same front, so determinism is
    unaffected.  Returns an EMPTY frame if the run produced no front —
    caller decides whether to retry.
    """
    run_dir = os.path.join(PYSR_OUT, run_tag)
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)                    # stale state from a prior run

    if not os.path.exists(WORKER_PYTHON):
        raise RuntimeError(
            f"native arm64 worker venv missing: {WORKER_PYTHON}\n"
            "create it with:  /opt/homebrew/bin/python3.12 -m venv sr/.venv "
            "&& sr/.venv/bin/pip install pysr")

    # Hand the worker the exact clean point set as a file — the worker is
    # standalone (own interpreter, no repo imports).
    x, y = load_target(tag)
    data_csv = os.path.join(PYSR_OUT, f"{run_tag}_data.csv")
    os.makedirs(PYSR_OUT, exist_ok=True)
    pd.DataFrame({"x": x, "y": y}).to_csv(data_csv, index=False)

    log_path = os.path.join(PYSR_OUT, f"{run_tag}.log")
    hof_path = os.path.join(run_dir, "hall_of_fame.csv")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [WORKER_PYTHON, "-u",
             os.path.join(_REPO, "sr", "pysr_worker.py"),
             data_csv, str(seed), str(niterations), str(MAXSIZE),
             PYSR_OUT, run_tag],
            cwd=_REPO, stdout=log, stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        killed_on = None
        last_active = t0
        while proc.poll() is None:
            time.sleep(5)
            now = time.time()
            # "active" = front recently updated, or the worker is still
            # burning CPU (search writes are periodic)
            try:
                cpu = float(subprocess.check_output(
                    ["ps", "-o", "%cpu=", "-p", str(proc.pid)]).strip() or 0)
            except Exception:
                cpu = 0.0
            hof_exists = os.path.exists(hof_path)
            hof_fresh = hof_exists and now - os.path.getmtime(hof_path) < 10
            if hof_fresh or cpu >= 5.0:
                last_active = now
            if not hof_exists and now - t0 > startup_s:
                killed_on = "startup-hang"        # silent juliacall deadlock
            elif hof_exists and now - last_active > stall_s:
                killed_on = "stall"
            elif now - t0 > timeout_s:
                killed_on = "timeout"
            if killed_on:
                proc.kill()
                proc.wait()
                break
    if killed_on:
        print(f"    (worker killed on {killed_on})")
    return parse_hall_of_fame(run_tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["controls"],
                    help="'controls', 'real', 'all', or explicit tags")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--niterations", type=int, default=NITER)
    args = ap.parse_args()

    tags = []
    for t in args.targets:
        if t == "controls":
            tags += CONTROLS
        elif t == "real":
            tags += REAL
        elif t == "all":
            tags += CONTROLS + REAL
        else:
            if t not in TARGETS:
                sys.exit(f"unknown target {t!r}; known: {list(TARGETS)}")
            tags.append(t)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PYSR_OUT, exist_ok=True)

    for tag in tags:
        x, y = load_target(tag)
        print(f"\n=== {tag}  n={len(x)}  x=[{x.min():.4g},{x.max():.4g}]"
              f"  y=[{y.min():.4g},{y.max():.4g}]  seeds={args.seeds}")
        fronts, missed = [], []
        for seed in args.seeds:
            front = pd.DataFrame()
            for attempt in (1, 2):
                t0 = time.time()
                try:
                    front = run_pysr(seed, args.niterations,
                                     run_tag=f"{tag}_seed{seed}", tag=tag)
                except Exception as e:
                    print(f"  seed {seed} attempt {attempt} ERROR: {e}")
                    front = pd.DataFrame()
                if len(front):
                    break
                print(f"  seed {seed} attempt {attempt}: no front"
                      + ("; retrying" if attempt == 1 else "; GIVING UP"))
            if not len(front):
                missed.append(seed)
                continue
            front.insert(0, "seed", seed)
            front.insert(0, "dataset", tag)
            fronts.append(front)
            best = front.loc[front.sr_loss.idxmin()]
            print(f"  seed {seed}: {len(front)} front entries in "
                  f"{time.time()-t0:.0f}s; best loss {best.sr_loss:.4g} "
                  f"(complexity {best.complexity})")

        if missed:
            # no silent caps: a dropped seed weakens the union-of-fronts claim
            print(f"  WARNING {tag}: no front from seed(s) {missed}")
        if not fronts:
            print(f"  WARNING {tag}: NO fronts at all — skipping CSV")
            continue
        out = pd.concat(fronts, ignore_index=True)
        out_path = os.path.join(RESULTS_DIR, f"{tag}_pareto.csv")
        out.to_csv(out_path, index=False)
        print(f"  wrote {out_path}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
