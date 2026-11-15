#!/usr/bin/env python3
"""
nasch_traffic.py — Nagel-Schreckenberg cellular automaton traffic model.

Sweeps vehicle count N on a periodic single-lane road and measures total
flow (cells moved per timestep).  Produces a peaked fundamental-diagram
curve suitable for scalability function fitting.

Usage:
    python3 nasch_traffic.py [--road-length L] [--vmax V] [--p-slow P]
                             [--replicates R] [--jobs J] [--output DIR]

Outputs:
    nasch_raw.csv      — one row per (N, rep) replicate
    nasch_summary.csv  — mean, sample std (ddof=1), sem per N
    nasch_traffic.csv  — toy dataset (x=N, y=mean flow, y_sd=sample std)

Seeds: each replicate uses default_rng(SeedSequence([MODEL_ID, N, rep])), so
draws are independent across models, sweep points, and replicates
(docs/PLAN_NASCH_REVISIT.md B7); before 2026-07-11 the same 30 seeds were
reused at every N, correlating the noise along the curve.
"""

import argparse
import csv
import math
import os
import shutil

import numpy as np

# Toy id of this model in the fitting suite (fit_toys.py); also the first
# entry of every replicate's SeedSequence, so the three traffic sims draw
# independent streams even at identical (N, rep).
MODEL_ID = 103

# =========================================================================
# NaSch simulation core
# =========================================================================

def nasch_step(positions, velocities, road_length, v_max, p_slow, rng):
    """Execute one NaSch update step.  Returns total cells moved (flow)."""
    n = len(positions)
    if n == 0:
        return 0

    # Sort vehicles by position for gap computation
    order = np.argsort(positions)
    pos = positions[order]
    vel = velocities[order]

    # 1. Acceleration
    vel = np.minimum(vel + 1, v_max)

    # 2. Braking: gap to next vehicle (periodic)
    gaps = np.empty(n, dtype=np.int32)
    gaps[:-1] = pos[1:] - pos[:-1] - 1
    gaps[-1] = (pos[0] + road_length) - pos[-1] - 1
    vel = np.minimum(vel, gaps)

    # 3. Randomization
    slow_mask = (rng.random(n) < p_slow) & (vel > 0)
    vel[slow_mask] -= 1

    # 4. Movement
    flow = int(np.sum(vel))
    pos = (pos + vel) % road_length

    # Write back in original order
    inv_order = np.argsort(order)
    positions[:] = pos[inv_order]
    velocities[:] = vel[inv_order]

    return flow


def run_one(n_vehicles, road_length, v_max, p_slow, warmup, measure, rep):
    """Run a single NaSch replicate.  Returns mean flow per timestep."""
    rng = np.random.default_rng(np.random.SeedSequence([MODEL_ID, n_vehicles, rep]))

    # Place vehicles at random non-overlapping positions
    positions = rng.choice(road_length, size=n_vehicles, replace=False).astype(np.int32)
    velocities = rng.integers(0, v_max + 1, size=n_vehicles, dtype=np.int32)

    # Warmup
    for _ in range(warmup):
        nasch_step(positions, velocities, road_length, v_max, p_slow, rng)

    # Measurement
    total_flow = 0
    for _ in range(measure):
        total_flow += nasch_step(positions, velocities, road_length, v_max, p_slow, rng)

    return total_flow / measure


# =========================================================================
# Sweep
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="NaSch traffic model sweep")
    parser.add_argument("--road-length", "-L", type=int, default=1000,
                        help="Road length in cells (default: 1000)")
    parser.add_argument("--vmax", type=int, default=5,
                        help="Maximum velocity (default: 5)")
    parser.add_argument("--p-slow", type=float, default=0.3,
                        help="Randomization probability (default: 0.3)")
    parser.add_argument("--replicates", "-r", type=int, default=30,
                        help="Replicates per N (default: 30)")
    parser.add_argument("--warmup", type=int, default=2000,
                        help="Warmup timesteps (default: 2000 — audited in "
                             "sims/warmup_check_report.txt)")
    parser.add_argument("--measure", type=int, default=2000,
                        help="Measurement timesteps (default: 2000)")
    parser.add_argument("--jobs", "-j", type=int, default=1,
                        help="Parallel worker processes for replicates (default: 1)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output directory (default: script directory)")
    args = parser.parse_args()

    out_dir = args.output or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    L = args.road_length
    # Sweep N from 5 to L/2 in steps that give ~100 data points
    n_max = L // 2
    step = max(1, n_max // 100)
    n_values = list(range(5, n_max + 1, step))
    if n_values[-1] != n_max:
        n_values.append(n_max)

    raw_path = os.path.join(out_dir, "nasch_raw.csv")
    summary_path = os.path.join(out_dir, "nasch_summary.csv")
    toy_path = os.path.join(out_dir, "nasch_traffic.csv")

    results = {}
    total_runs = len(n_values) * args.replicates
    run_count = 0

    pool = None
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs)

    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "rep", "flow"])

        for n in n_values:
            tasks = [(n, L, args.vmax, args.p_slow,
                      args.warmup, args.measure, rep)
                     for rep in range(args.replicates)]
            if pool is not None:
                vals = pool.starmap(run_one, tasks)
            else:
                vals = [run_one(*t) for t in tasks]
            for rep, flow in enumerate(vals):
                writer.writerow([n, rep, f"{flow:.6f}"])
            run_count += len(vals)

            results[n] = vals

            if run_count % 300 == 0 or n == n_values[-1]:
                pct = 100.0 * run_count / total_runs
                print(f"  [{pct:5.1f}%] N={n:4d}  flow={sum(vals)/len(vals):.1f}  "
                      f"({run_count}/{total_runs})", flush=True)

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
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
            sem = std / math.sqrt(len(vals))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}", f"{sem:.6f}", len(vals)])

    # Toy dataset (mean flow per N, replicate sample std as y_sd)
    with open(toy_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "y_sd"])
        for n in n_values:
            vals = results[n]
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}"])

    # Copy to datasets/generated/
    datasets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "datasets", "generated")
    if os.path.isdir(datasets_dir):
        dst = os.path.join(datasets_dir, "toy_nasch_traffic.csv")
        shutil.copy2(toy_path, dst)
        print(f"  Copied to {dst}")

    print(f"\nDone. {run_count} runs total.")
    print(f"  Raw data:    {raw_path}")
    print(f"  Summary:     {summary_path}")
    print(f"  Toy dataset: {toy_path}")


if __name__ == "__main__":
    main()
