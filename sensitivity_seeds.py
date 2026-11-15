"""
sensitivity_seeds.py — Seed-dependence audit (PROJECT_REVIEW P1.6).

Six datasets carry hand-tuned near-optimal seeds (config.DATASET_P0_OVERRIDES),
concentrated on gen_hamann / planck / double_power — the functions that win.
Those seeds also warm-start the archive's best-ever fits.  This script refits
every (dataset, function) with the overrides DISABLED, using the identical
fit_one machinery (same restart budget), and reports which AICc winners change.
Winners that flip when the manual seeds are removed are the conclusions that
depend on manual seeding.

The "with seeds" winner is taken from best_fits.csv (the archive best-ever,
which reflects the seeds + Nelder-Mead injections).

Output: results/analysis/sensitivity_seeds.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import fit_all
from fit_all import load_dataset, prepare_xy, fit_one, scale_p0
from functions import FUNCTION_REGISTRY, canonical_func_name
from config import (RESULTS_DIR, N_DATASETS, DATASET_LABELS,
                    DATASET_P0_OVERRIDES, DEFAULT_P0, CORPUS_V2_SET, RANDOM_SEED)

BEST_FITS_CSV = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")
OUT = os.path.join(RESULTS_DIR, "analysis", "sensitivity_seeds.csv")


def main():
    # Disable dataset-specific seeds for this run (get_p0 reads this name).
    fit_all.DATASET_P0_OVERRIDES = {}

    df_best = pd.read_csv(BEST_FITS_CSV)
    seeded_ds = sorted(DATASET_P0_OVERRIDES.keys())
    print(f"Datasets with manual seeds: {seeded_ds}")

    rows = []
    for ds_id in range(1, N_DATASETS + 1):
        ds_label = DATASET_LABELS.get(ds_id, f"ds{ds_id:02d}")
        rng = np.random.default_rng(RANDOM_SEED)   # match fit_all's seeding
        x_raw, y_raw = load_dataset(ds_id)

        best_f, best_aicc = None, np.inf
        for func in FUNCTION_REGISTRY:
            xf, yf = prepare_xy(x_raw, y_raw, func, ds_id)
            if len(xf) <= func.n_params:
                continue
            r = fit_one(ds_id, func, xf, yf, rng)
            if r.converged and r.aicc is not None and np.isfinite(r.aicc) \
               and r.aicc < best_aicc:
                best_aicc, best_f = r.aicc, func.name

        with_seeds = None
        rb = df_best[df_best["dataset_id"] == ds_id]
        if not rb.empty:
            with_seeds = rb.iloc[0].get("best_aicc_func")

        # A hand seed matters only if it survives scale_p0 (audit A7), and
        # a change of winner is a change of FAMILY (hamann <-> gamma_peak,
        # amdahl <-> mm are one model)
        eff = [n for n, p in DATASET_P0_OVERRIDES.get(ds_id, {}).items()
               if not np.allclose(scale_p0(np.asarray(p, float).copy(), n, x_raw, y_raw),
                                  scale_p0(DEFAULT_P0[n].copy(), n, x_raw, y_raw),
                                  rtol=1e-12, atol=0.0, equal_nan=True)]
        changed = (with_seeds is not None and best_f is not None
                   and canonical_func_name(with_seeds) != canonical_func_name(best_f))
        rows.append({
            "dataset_id":       ds_id,
            "dataset_label":    ds_label,
            "has_manual_seed":  bool(eff),
            "winner_with_seeds": with_seeds,
            "winner_no_seeds":  best_f,
            "aicc_no_seeds":    best_aicc if np.isfinite(best_aicc) else None,
            "changed":          changed,
            "excluded":         ds_id not in CORPUS_V2_SET,
        })
        flag = "  <-- CHANGED" if changed else ""
        print(f"  {ds_label}: with_seeds={with_seeds}  no_seeds={best_f}{flag}")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False, float_format="%.4f")

    inc = out[~out["excluded"]]
    changed = inc[inc["changed"]]
    print(f"\nWinners changed when seeds disabled: {len(changed)}/{len(inc)}")
    for _, r in changed.iterrows():
        print(f"    {r['dataset_label']}: {r['winner_with_seeds']} -> {r['winner_no_seeds']}"
              f"  (seeded={r['has_manual_seed']})")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
