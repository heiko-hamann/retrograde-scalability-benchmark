"""
corpus_shape.py — empirical shape of every corpus curve (review C2, C3).

The paper used to say "we deliberately restrict our attention to retrograde
performance scalability".  That is not true of the corpus: measured on the data
itself, the v2 corpus holds retrograde curves, mildly declining ones, and
monotone/saturating controls.  The saturating ones are what make the class-B
story testable, so the honest statement is "curves in which the load variable is
swept far enough that retrograde behaviour is observed or plausible, plus
saturating controls" — with these counts.

Shape rule (review C2):
    decline = (y_max - mean of the last three y) / (y_max - y_min)
    retrograde   decline > 0.25          letter R
    mild         0.05 <= decline <= 0.25 letter m
    saturating   decline < 0.05          letter S

Also carries the y-transform flag (review C3, config.DATASET_Y_TRANSFORM).

Output: results/analysis/corpus_shape.csv
Run with:  python3.11 corpus_shape.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, N_DATASETS, DATASET_LABELS, CORPUS_V2_SET,
                    DATASET_Y_TRANSFORM, DATASET_X_LABELS, DEFAULT_X_LABEL,
                    DATASET_X_TYPE, DEFAULT_X_TYPE)
from fit_all import load_dataset

OUT = os.path.join(RESULTS_DIR, "analysis", "corpus_shape.csv")

RETROGRADE_CUT = 0.25
MILD_CUT       = 0.05
N_TAIL         = 3          # points averaged at the right edge


def decline_fraction(x, y):
    """(y_max - mean of last N_TAIL y) / (y_max - y_min), sorted by x."""
    o = np.argsort(x)
    y = np.asarray(y, float)[o]
    rng = float(np.max(y) - np.min(y))
    if rng <= 0:
        return 0.0
    tail = float(np.mean(y[-N_TAIL:])) if len(y) >= N_TAIL else float(y[-1])
    return (float(np.max(y)) - tail) / rng


def shape_letter(decline):
    if decline > RETROGRADE_CUT:
        return "R"
    if decline >= MILD_CUT:
        return "m"
    return "S"


SHAPE_NAME = {"R": "retrograde", "m": "mild decline", "S": "monotone / saturating",
              "R*": "retrograde in a derived metric only (raw curve monotone)"}
TRANSFORM_INDUCED_PEAK = {15}


def build() -> pd.DataFrame:
    rows = []
    for ds in range(1, N_DATASETS + 1):
        try:
            x, y = load_dataset(ds)
        except Exception as e:
            print(f"  SKIP ds{ds:02d}: {e}")
            continue
        d = decline_fraction(x, y)
        letter = shape_letter(d)
        # ds15's peak exists only in the derived metric y = coverage^2/x; the
        # measured coverage rises monotonically.  It is labelled R* — a
        # retrograde law of the derived metric — and is NOT counted among the
        # observed retrograde systems (review 2026-09-05 item 11b; Methods).
        if ds in TRANSFORM_INDUCED_PEAK and letter == "R":
            letter = "R*"
        rows.append({
            "dataset_id": ds,
            "label": DATASET_LABELS[ds],
            "n": len(x),
            "decline": round(d, 4),
            "curve_shape": letter,
            "shape_name": SHAPE_NAME[letter],
            "transform": DATASET_Y_TRANSFORM.get(ds, "—"),
            "x_variable": DATASET_X_LABELS.get(ds, DEFAULT_X_LABEL),
            "x_type": DATASET_X_TYPE.get(ds, DEFAULT_X_TYPE),
            "in_corpus_v2": ds in CORPUS_V2_SET,
        })
    return pd.DataFrame(rows)


def main():
    df = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    v2 = df[df.in_corpus_v2]
    counts = v2.curve_shape.value_counts().to_dict()
    print("=" * 68)
    print(f"Empirical curve shape, corpus v2 ({len(v2)} datasets)")
    print("=" * 68)
    for k in ("R", "R*", "m", "S"):
        ids = sorted(v2.loc[v2.curve_shape == k, "label"])
        print(f"  {k}  {SHAPE_NAME[k]:24s} {counts.get(k, 0):3d}   "
              + ", ".join(ids))
    tr = v2[v2["transform"] != "—"]
    print("\n  y-transformed curves (review C3):")
    for _, r in tr.iterrows():
        print(f"    {r.label}  {r['transform']}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
