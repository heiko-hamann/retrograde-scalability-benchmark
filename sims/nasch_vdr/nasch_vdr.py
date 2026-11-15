#!/usr/bin/env python3
"""
nasch_vdr.py — VDR (Velocity-Dependent Randomization / slow-to-start) traffic CA.

Extension of the Nagel-Schreckenberg model by Barlovic et al. (1998).  Uses
two randomization probabilities:

    p0  (high, e.g. 0.5)  — applied to vehicles with v = 0 *before* the
                             randomization step (slow-to-start rule)
    p   (low,  e.g. 0.01) — applied to moving vehicles (v > 0)

Key differences from plain NaSch:
  • metastable free-flow branch at intermediate densities
  • sharp capacity drop at the onset of congestion
  • phase separation between free-flow and dense jam regions
  • peak flow distinctly above the trivial NaSch curve

Update rules (the randomization probability p_i is determined FIRST, from the
velocity at the start of the step — that is what makes it slow-to-start):
    0. p_i           : p0 if v == 0 else p
    1. Acceleration  : v  ← min(v + 1, v_max)
    2. Braking       : v  ← min(v, gap)          gap = distance to next vehicle - 1
    3. Randomization : v  ← v - 1   with probability p_i (if v > 0)
    4. Movement      : x  ← x + v   (mod L)

History: before 2026-07-11 step 0 was applied AFTER braking, where it could
never fire (dead code) — the data generated then is plain NaSch with p = 0.01
and is preserved as datasets/generated/toy_nasch_p001.csv (see docs/PLAN_NASCH_REVISIT.md).

Usage:
    python3 nasch_vdr.py [--road-length L] [--vmax V]
                         [--p0 P0] [--p P]
                         [--replicates R] [--warmup W] [--measure M]
                         [--output DIR]

Outputs (written to DIR, default = script directory):
    nasch_vdr_raw.csv      — one row per (N, rep, init_cond)
    nasch_vdr_summary.csv  — mean, sample std (ddof=1), sem per N
    nasch_vdr.csv          — toy dataset (x=N, y=mean flow, y_sd=sample std)

Seeds: each replicate uses default_rng(SeedSequence([MODEL_ID, N, rep])) —
independent across models, sweep points, and replicates
(docs/PLAN_NASCH_REVISIT.md B7). The two init conditions share a stream at
equal (N, rep): common random numbers, so jam-vs-random branch comparisons
are paired.
"""

import argparse
import csv
import math
import os
import shutil

import numpy as np

# Toy id of this model in the fitting suite (fit_toys.py); first entry of
# every replicate's SeedSequence (see docstring).
MODEL_ID = 104


# =========================================================================
# VDR simulation core
# =========================================================================

def vdr_step(positions, velocities, road_length, v_max, p0, p, rng):
    """Execute one VDR update step.  Returns total cells moved (flow proxy)."""
    n = len(positions)
    if n == 0:
        return 0

    order = np.argsort(positions)
    pos = positions[order]
    vel = velocities[order]

    # 0. VDR: the randomization probability is determined by the velocity at
    #    the START of the timestep, BEFORE acceleration (Barlovic et al. 1998).
    #    A car standing at v=0 keeps p0 for this whole step, so after
    #    accelerating to v=1 it is knocked back to 0 with probability p0 —
    #    that delay is the slow-to-start effect.
    brake_prob = np.where(vel == 0, p0, p)

    # 1. Acceleration
    vel = np.minimum(vel + 1, v_max)

    # 2. Braking
    gaps = np.empty(n, dtype=np.int32)
    gaps[:-1] = pos[1:] - pos[:-1] - 1
    gaps[-1]  = (pos[0] + road_length) - pos[-1] - 1
    vel = np.minimum(vel, gaps)

    # 3. Randomization with the pre-step probabilities
    slow_mask = (rng.random(n) < brake_prob) & (vel > 0)
    vel[slow_mask] -= 1

    # 4. Movement
    flow = int(np.sum(vel))
    pos  = (pos + vel) % road_length

    inv_order = np.argsort(order)
    positions[:] = pos[inv_order]
    velocities[:] = vel[inv_order]

    return flow


def run_one(n_vehicles, road_length, v_max, p0, p, warmup, measure, rep,
            init="random"):
    """
    Run one VDR replicate.

    init : "random"   — random positions & velocities (free-flow initial cond.)
           "jam"      — dense jam initial condition (all v=0, equally spaced)

    Returns mean flow per timestep.
    """
    rng = np.random.default_rng(np.random.SeedSequence([MODEL_ID, n_vehicles, rep]))

    if init == "jam":
        # Pack vehicles as densely as possible, all stopped
        step = max(1, road_length // n_vehicles)
        positions  = np.arange(n_vehicles, dtype=np.int32) * step % road_length
        positions  = np.unique(positions)[:n_vehicles]
        velocities = np.zeros(n_vehicles, dtype=np.int32)
    else:
        positions  = rng.choice(road_length, size=n_vehicles, replace=False).astype(np.int32)
        velocities = rng.integers(0, v_max + 1, size=n_vehicles, dtype=np.int32)

    for _ in range(warmup):
        vdr_step(positions, velocities, road_length, v_max, p0, p, rng)

    total_flow = 0
    for _ in range(measure):
        total_flow += vdr_step(positions, velocities, road_length, v_max, p0, p, rng)

    return total_flow / measure


# =========================================================================
# Sweep
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="VDR (slow-to-start) traffic CA sweep")
    parser.add_argument("--road-length", "-L", type=int, default=1000,
                        help="Road length in cells (default: 1000)")
    parser.add_argument("--vmax",  type=int,   default=5,
                        help="Maximum velocity (default: 5)")
    parser.add_argument("--p0",    type=float, default=0.5,
                        help="Randomization prob for stopped vehicles (default: 0.5)")
    parser.add_argument("--p",     type=float, default=0.01,
                        help="Randomization prob for moving vehicles (default: 0.01)")
    parser.add_argument("--replicates", "-r", type=int, default=30,
                        help="Replicates per N (default: 30)")
    parser.add_argument("--warmup",  type=int, default=5000,
                        help="Warmup timesteps (default: 5000 — jam coarsening "
                             "near the transition relaxes slowly)")
    parser.add_argument("--measure", type=int, default=3000,
                        help="Measurement timesteps (default: 3000)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output directory (default: script directory)")
    parser.add_argument("--both-inits", action="store_true",
                        help="Also run the jam initial condition. NOTE: the "
                             "summary/toy files then AVERAGE the two branches, "
                             "which mixes two phases in the hysteretic window — "
                             "fit the branches separately from the raw CSV instead")
    parser.add_argument("--jobs", "-j", type=int, default=1,
                        help="Parallel worker processes for replicates (default: 1)")
    args = parser.parse_args()

    out_dir = args.output or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    L     = args.road_length
    n_max = L // 2
    step  = max(1, n_max // 100)
    n_values = list(range(5, n_max + 1, step))
    if n_values[-1] != n_max:
        n_values.append(n_max)

    inits = ["random", "jam"] if args.both_inits else ["random"]

    raw_path     = os.path.join(out_dir, "nasch_vdr_raw.csv")
    summary_path = os.path.join(out_dir, "nasch_vdr_summary.csv")
    toy_path     = os.path.join(out_dir, "nasch_vdr.csv")

    results = {}
    total_runs = len(n_values) * args.replicates * len(inits)
    run_count  = 0

    print(f"VDR model  p0={args.p0}  p={args.p}  v_max={args.v_max if hasattr(args,'v_max') else args.vmax}  L={L}")
    print(f"Inits: {inits}   replicates: {args.replicates}   total runs: {total_runs}")

    pool = None
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs)

    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "rep", "init", "flow"])

        for n in n_values:
            vals = []
            for init in inits:
                tasks = [(n, L, args.vmax, args.p0, args.p,
                          args.warmup, args.measure, rep, init)
                         for rep in range(args.replicates)]
                if pool is not None:
                    flows = pool.starmap(run_one, tasks)
                else:
                    flows = [run_one(*t) for t in tasks]
                for task, flow in zip(tasks, flows):
                    writer.writerow([n, task[7], init, f"{flow:.6f}"])
                vals.extend(flows)
                run_count += len(flows)

            results[n] = vals

            if run_count % (args.replicates * len(inits) * 10) == 0 or n == n_values[-1]:
                mean = sum(vals) / len(vals)
                pct  = 100.0 * run_count / total_runs
                print(f"  [{pct:5.1f}%] N={n:4d}  flow={mean:.1f}  ({run_count}/{total_runs})",
                      flush=True)

    if pool is not None:
        pool.close()
        pool.join()

    # Summary
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "mean", "std", "sem", "n_reps"])
        for n in n_values:
            vals = results[n]
            mean = sum(vals) / len(vals)
            std  = math.sqrt(sum((v - mean)**2 for v in vals) / (len(vals) - 1))
            sem  = std / math.sqrt(len(vals))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}", f"{sem:.6f}", len(vals)])

    # Toy dataset (mean flow per N, replicate sample std as y_sd)
    with open(toy_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "y_sd"])
        for n in n_values:
            vals = results[n]
            mean = sum(vals) / len(vals)
            std  = math.sqrt(sum((v - mean)**2 for v in vals) / (len(vals) - 1))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}"])

    # Copy to datasets/generated/ if present
    datasets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "datasets", "generated")
    if os.path.isdir(datasets_dir):
        dst = os.path.join(datasets_dir, "toy_nasch_vdr.csv")
        shutil.copy2(toy_path, dst)
        print(f"  Copied to {dst}")

    print(f"\nDone. {run_count} runs.")
    print(f"  Raw:     {raw_path}")
    print(f"  Summary: {summary_path}")
    print(f"  Toy:     {toy_path}")


if __name__ == "__main__":
    main()
