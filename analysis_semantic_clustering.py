"""
analysis_semantic_clustering.py — Do semantically related datasets share an
AICc winner more often than chance? And does curve shape do better?

Two permutation tests over the corpus-v2 datasets (winner families with
hamann ≡ gamma_peak merged):

  1. domain test: coarse hand-assigned domain labels; share-winner rate over
     same-domain pairs vs 20,000 permutations of the winner labels.
  2. shape test: crude four-way shape classes computed from the data
     (monotone rise / peak with heavy tail / peak with decline / peak with
     collapse, via smoothed argmax position and tail-to-peak ratio);
     same statistic.

Writes results/analysis/semantic_clustering.txt.
First run 29 Aug 2026: domain 0.103 vs baseline 0.101, p = 0.50;
shape 0.132, p = 0.11.

Run with:  python3.11 analysis_semantic_clustering.py
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from fit_all import load_dataset

N_PERM = 20_000
SEED = 0

# Coarse domain labels (hand-assigned from DATASET_DESCRIPTIONS)
DOMAIN = {
    1: "traffic", 2: "traffic",
    3: "animal", 24: "animal", 30: "animal",
    4: "swarm_forage", 7: "swarm_forage", 8: "swarm_forage",
    27: "swarm_forage", 31: "swarm_forage",
    5: "swarm_task", 6: "swarm_task", 15: "swarm_task", 16: "swarm_task",
    17: "swarm_task", 18: "swarm_task", 21: "swarm_task", 23: "swarm_task",
    25: "swarm_task",
    11: "swarm_search", 20: "swarm_search",
    14: "swarm_decision", 28: "swarm_decision",
    10: "network",                      # ARCS 2018 sensor range at N=100 (config.py)
    40: "warehouse_logistics",          # LMAPF-R2 Paris_1_256_small
    41: "swarm_task",                   # stick pulling (ARGoS envelope)
    22: "computing", 32: "computing",
    13: "electrochem", 19: "electrochem", 33: "electrochem",
    26: "active_matter", 29: "stat_phys", 9: "teams",
}


def shape_class(ds_id: int) -> str:
    x, y = load_dataset(ds_id)
    o = np.argsort(x)
    x, y = np.asarray(x, float)[o], np.asarray(y, float)[o]
    k = max(1, len(y) // 15)
    ys = pd.Series(y).rolling(k, center=True, min_periods=1).mean().values
    ip = int(np.argmax(ys))
    peak_pos = (x[ip] - x[0]) / (x[-1] - x[0])
    tail = ys[-1] / ys[ip] if ys[ip] > 0 else 1.0
    if peak_pos > 0.85:
        return "monotone_rise"
    if tail > 0.55:
        return "peak_heavy_tail"
    if tail > 0.15:
        return "peak_decline"
    return "peak_collapse"


def permutation_test(ids, fam, groups, rng):
    pairs = [(i, j) for i, j in itertools.combinations(ids, 2)
             if groups[i] == groups[j]]
    all_pairs = list(itertools.combinations(ids, 2))

    def rate(fmap, plist):
        return float(np.mean([fmap[i] == fmap[j] for i, j in plist]))

    obs = rate(fam, pairs)
    base = rate(fam, all_pairs)
    vals = [fam[i] for i in ids]
    null = np.empty(N_PERM)
    for n in range(N_PERM):
        fm = dict(zip(ids, rng.permutation(vals)))
        null[n] = rate(fm, pairs)
    # one-sided Monte-Carlo p with the observed statistic counted among the
    # draws, (b+1)/(B+1) (Phipson & Smyth 2010): never exactly zero
    p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return obs, base, float(null.mean()), p, len(pairs)


def main():
    a = pd.read_csv(os.path.join(RESULTS_DIR, "analysis", "aicc_winners.csv"))
    a = a[~a.excluded]
    fam = {int(d): ("hamann_family" if w in ("hamann", "gamma_peak") else w)
           for d, w in zip(a.dataset_id, a.best_aicc_func)}
    ids = sorted(fam)
    missing = set(ids) - set(DOMAIN)
    assert not missing, f"no DOMAIN label for {sorted(missing)}"

    shapes = {i: shape_class(i) for i in ids}
    rng = np.random.default_rng(SEED)

    lines = [f"Semantic-clustering permutation tests ({N_PERM} permutations, "
             f"seed {SEED}, {len(ids)} datasets)", ""]
    for name, groups in [("domain", DOMAIN), ("shape", shapes)]:
        obs, base, nmean, p, npairs = permutation_test(ids, fam, groups, rng)
        lines.append(
            f"{name:6s}: same-group pairs {npairs:3d}  "
            f"share-winner rate {obs:.3f}  all-pairs baseline {base:.3f}  "
            f"null mean {nmean:.3f}  p(perm>=obs) {p:.4f}")
    lines.append("")
    for name, groups in [("domain", DOMAIN), ("shape", shapes)]:
        lines.append(f"--- {name} groups ---")
        for g in sorted(set(groups.values())):
            members = [f"ds{i:02d}:{fam[i]}" for i in ids if groups[i] == g]
            lines.append(f"{g:16s} " + ", ".join(members))
        lines.append("")

    out = os.path.join(RESULTS_DIR, "analysis", "semantic_clustering.txt")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # Machine-readable copy so report_numbers.py can cite the rates and p-values
    # instead of the prose re-typing them (review D6).
    import csv as _csv
    csv_path = os.path.join(RESULTS_DIR, "analysis", "semantic_clustering.csv")
    with open(csv_path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["test", "n_datasets", "n_same_group_pairs", "share_winner",
                    "all_pairs_baseline", "null_mean", "p_perm", "n_perm"])
        for name, groups in [("domain", DOMAIN), ("shape", shapes)]:
            rng2 = np.random.default_rng(SEED)
            obs, base, nmean, p, npairs = permutation_test(ids, fam, groups, rng2)
            w.writerow([name, len(ids), npairs, round(obs, 4), round(base, 4),
                        round(nmean, 4), round(p, 4), N_PERM])
    print("\n".join(lines))
    print(f"Wrote {out}\nWrote {csv_path}")


if __name__ == "__main__":
    main()
