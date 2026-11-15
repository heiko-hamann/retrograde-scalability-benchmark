#!/usr/bin/env python3
"""
nasch_krauss.py — Krauss stochastic continuous-velocity traffic CA.

Krauss (1998) replaces NaSch's integer velocity snap with a continuous safe
velocity derived from a smooth deceleration constraint:

    v_safe = -b*tau + sqrt(b²*tau² + v_lead² + 2*b*gap)

Then adds bounded Gaussian-like noise:

    v_new = max(0, min(v+a, v_safe, v_max) - epsilon * U(0,1))

Because velocities are real-valued the fundamental diagram has a smooth,
rounded peak with no hard kink — closer to empirical freeway data.

Parameters (defaults match Krauss 1998 original):
    a       acceleration   1.0  cells/step²
    b       deceleration   1.0  cells/step²
    tau     reaction time  1.0  steps
    epsilon noise          0.3
    v_max   max speed      5.0  cells/step

Usage:
    python3 nasch_krauss.py [--road-length L] [--vmax V]
                            [--a A] [--b B] [--tau TAU] [--epsilon E]
                            [--replicates R] [--warmup W] [--measure M]
                            [--jobs J] [--output DIR]

Outputs (in DIR):
    nasch_krauss_raw.csv      — one row per (N, rep)
    nasch_krauss_summary.csv  — mean, sample std (ddof=1), sem per N
    nasch_krauss.csv          — toy dataset (x=N, y=mean flow, y_sd=sample std)

Seeds: each replicate uses default_rng(SeedSequence([MODEL_ID, N, rep])) —
independent across models, sweep points, and replicates
(docs/PLAN_NASCH_REVISIT.md B7).
"""

import argparse
import csv
import math
import os
import shutil

import numpy as np

# Toy id of this model in the fitting suite (fit_toys.py); first entry of
# every replicate's SeedSequence (see docstring).
MODEL_ID = 105


# =========================================================================
# Krauss simulation core
# =========================================================================

def krauss_step(positions, velocities, road_length, v_max, a, b, tau, epsilon, rng):
    """One Krauss update step.  Positions and velocities are float arrays."""
    n = len(positions)
    if n == 0:
        return 0.0

    order = np.argsort(positions)
    pos = positions[order].copy()
    vel = velocities[order].copy()

    # Gap to next vehicle (periodic); gap is continuous (front bumper to rear)
    gap = np.empty(n)
    gap[:-1] = pos[1:] - pos[:-1] - 1.0
    gap[-1]  = (pos[0] + road_length) - pos[-1] - 1.0
    gap = np.maximum(gap, 0.0)

    # Lead vehicle velocities (shifted)
    vel_lead = np.empty(n)
    vel_lead[:-1] = vel[1:]
    vel_lead[-1]  = vel[0]

    # Safe velocity: largest v such that car can always stop before hitting leader
    #   derived from: gap = v_safe*tau + v_safe²/(2b) - v_lead²/(2b)
    #   → v_safe = -b*tau + sqrt(b²*tau² + v_lead² + 2*b*gap)
    v_safe = -b * tau + np.sqrt(np.maximum(0.0, (b * tau)**2 + vel_lead**2 + 2.0 * b * gap))
    v_safe = np.minimum(v_safe, v_max)

    # Desired velocity
    v_des = np.minimum(vel + a, v_max)
    v_des = np.minimum(v_des, v_safe)

    # Krauss noise: subtract epsilon * U(0,1), stay non-negative
    noise = epsilon * rng.random(n)
    vel_new = np.maximum(0.0, v_des - noise)

    # Movement
    pos_new = (pos + vel_new) % road_length
    flow = float(np.sum(vel_new))

    inv_order = np.argsort(order)
    positions[:] = pos_new[inv_order]
    velocities[:] = vel_new[inv_order]

    return flow


def run_one(n_vehicles, road_length, v_max, a, b, tau, epsilon,
            warmup, measure, rep):
    rng = np.random.default_rng(np.random.SeedSequence([MODEL_ID, n_vehicles, rep]))

    # Random initial positions (continuous), random velocities
    positions  = rng.uniform(0, road_length, n_vehicles)
    # Avoid exact overlaps
    positions  = np.sort(positions)
    for i in range(1, n_vehicles):
        if positions[i] <= positions[i-1] + 1.0:
            positions[i] = positions[i-1] + 1.0
    positions %= road_length
    velocities = rng.uniform(0, v_max, n_vehicles)

    for _ in range(warmup):
        krauss_step(positions, velocities, road_length, v_max, a, b, tau, epsilon, rng)

    total_flow = 0.0
    for _ in range(measure):
        total_flow += krauss_step(positions, velocities, road_length, v_max,
                                  a, b, tau, epsilon, rng)

    return total_flow / measure


# =========================================================================
# Sweep
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Krauss continuous-velocity traffic CA")
    parser.add_argument("--road-length", "-L", type=int,   default=1000)
    parser.add_argument("--vmax",              type=float, default=5.0)
    parser.add_argument("--a",                 type=float, default=1.0,
                        help="Acceleration (default: 1.0)")
    parser.add_argument("--b",                 type=float, default=1.0,
                        help="Deceleration (default: 1.0)")
    parser.add_argument("--tau",               type=float, default=1.0,
                        help="Reaction time in steps (default: 1.0)")
    parser.add_argument("--epsilon",           type=float, default=0.3,
                        help="Noise amplitude (default: 0.3)")
    parser.add_argument("--replicates", "-r",  type=int,   default=30)
    parser.add_argument("--warmup",            type=int,   default=1000)
    parser.add_argument("--measure",           type=int,   default=3000)
    parser.add_argument("--jobs", "-j",        type=int,   default=1,
                        help="Parallel worker processes for replicates (default: 1)")
    parser.add_argument("--output", "-o",      type=str,   default=None)
    args = parser.parse_args()

    out_dir = args.output or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    L     = args.road_length
    n_max = L // 2
    step  = max(1, n_max // 100)
    n_values = list(range(5, n_max + 1, step))
    if n_values[-1] != n_max:
        n_values.append(n_max)

    raw_path     = os.path.join(out_dir, "nasch_krauss_raw.csv")
    summary_path = os.path.join(out_dir, "nasch_krauss_summary.csv")
    toy_path     = os.path.join(out_dir, "nasch_krauss.csv")

    results   = {}
    total_runs = len(n_values) * args.replicates
    run_count  = 0

    print(f"Krauss model  epsilon={args.epsilon}  a={args.a}  b={args.b}  "
          f"tau={args.tau}  v_max={args.vmax}  L={L}")

    pool = None
    if args.jobs > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(args.jobs)

    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "rep", "flow"])

        for n in n_values:
            tasks = [(n, L, args.vmax, args.a, args.b, args.tau,
                      args.epsilon, args.warmup, args.measure, rep)
                     for rep in range(args.replicates)]
            if pool is not None:
                vals = pool.starmap(run_one, tasks)
            else:
                vals = [run_one(*t) for t in tasks]
            for rep, flow in enumerate(vals):
                writer.writerow([n, rep, f"{flow:.6f}"])
            run_count += len(vals)

            results[n] = vals

            if run_count % (args.replicates * 10) == 0 or n == n_values[-1]:
                mean = sum(vals) / len(vals)
                pct  = 100.0 * run_count / total_runs
                print(f"  [{pct:5.1f}%] N={n:4d}  flow={mean:.1f}  "
                      f"({run_count}/{total_runs})", flush=True)

    if pool is not None:
        pool.close()
        pool.join()

    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "mean", "std", "sem", "n_reps"])
        for n in n_values:
            vals = results[n]
            mean = sum(vals) / len(vals)
            std  = math.sqrt(sum((v - mean)**2 for v in vals) / (len(vals) - 1))
            sem  = std / math.sqrt(len(vals))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}", f"{sem:.6f}", len(vals)])

    with open(toy_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "y_sd"])
        for n in n_values:
            vals = results[n]
            mean = sum(vals) / len(vals)
            std  = math.sqrt(sum((v - mean)**2 for v in vals) / (len(vals) - 1))
            writer.writerow([n, f"{mean:.6f}", f"{std:.6f}"])

    datasets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "datasets", "generated")
    if os.path.isdir(datasets_dir):
        dst = os.path.join(datasets_dir, "toy_nasch_krauss.csv")
        shutil.copy2(toy_path, dst)
        print(f"  Copied to {dst}")

    print(f"\nDone. {run_count} runs.")
    print(f"  Raw:     {raw_path}")
    print(f"  Summary: {summary_path}")
    print(f"  Toy:     {toy_path}")


if __name__ == "__main__":
    main()
