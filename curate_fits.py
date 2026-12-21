"""
curate_fits.py — Best-ever fit archive manager.

Maintains a persistent archive of the best (lowest SSE) converged fit
ever seen for each (dataset, function) pair.  Every time a fitting script
runs, it calls update_archive() to merge new results.  If a new run finds
a worse local minimum the archive keeps the previous better result.

Archive location: results/archive/
  best_ever.csv         — one row per (dataset_id, func_name), same columns as
                          all_metrics.csv plus run_id / run_timestamp / source_script
  best_ever_params.json — drop-in replacement for fitted_params.json (same
                          structure) plus a "provenance" sub-key per entry
  run_log.jsonl         — append-only log of every curation event

Usage:
    python3 curate_fits.py                               # merge all_metrics.csv
    python3 curate_fits.py --source PATH --script NAME   # explicit source
    python3 curate_fits.py --report                      # print archive status
    python3 curate_fits.py --compare                     # dry-run diff, no writes
    python3 curate_fits.py --purge-datasets 16,31        # drop rows of corrected curves
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ARCHIVE_DIR = os.path.join(RESULTS_DIR, "archive")

BEST_EVER_CSV  = os.path.join(ARCHIVE_DIR, "best_ever.csv")
BEST_EVER_JSON = os.path.join(ARCHIVE_DIR, "best_ever_params.json")
RUN_LOG_JSONL  = os.path.join(ARCHIVE_DIR, "run_log.jsonl")
DEFAULT_SOURCE = os.path.join(RESULTS_DIR, "metrics", "all_metrics.csv")
BEST_FITS_CSV  = os.path.join(RESULTS_DIR, "metrics", "best_fits.csv")

PROVENANCE_COLS = ["run_id", "run_timestamp", "source_script"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _is_finite_float(val) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_float_or_none(val) -> Optional[float]:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _is_converged(row: dict) -> bool:
    return str(row.get("converged", "")).strip().lower() in ("true", "1", "yes")


def _sse(row: dict) -> Optional[float]:
    return _to_float_or_none(row.get("sse", ""))


def _pct(delta: float, base: float) -> str:
    if base and math.isfinite(base) and base != 0:
        return f"{100.0 * delta / abs(base):+.2f}%"
    return "N/A"


# ---------------------------------------------------------------------------
# Load / write archive CSV
# ---------------------------------------------------------------------------

def _load_archive(archive_fieldnames: list[str]) -> dict:
    """
    Return archive dict keyed by (dataset_id_int, func_name).
    If best_ever.csv does not exist, return {}.
    Missing columns (schema evolved) are filled with "".
    """
    if not os.path.exists(BEST_EVER_CSV):
        return {}
    archive: dict = {}
    with open(BEST_EVER_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # Fill any columns that are in archive_fieldnames but not in this row
            for col in archive_fieldnames:
                if col not in row:
                    row[col] = ""
            key = (int(row["dataset_id"]), row["func_name"])
            archive[key] = dict(row)
    return archive


def _write_archive_csv(archive: dict, fieldnames: list[str]):
    """Atomic write of best_ever.csv via a .tmp file."""
    tmp = BEST_EVER_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(archive.values(),
                          key=lambda r: (int(r["dataset_id"]), r["func_name"])):
            writer.writerow(row)
    os.replace(tmp, BEST_EVER_CSV)


# ---------------------------------------------------------------------------
# Rebuild best_ever_params.json from archive rows
# ---------------------------------------------------------------------------

def _sync_all_metrics_csv(archive: dict, archive_fieldnames: list[str]):
    """
    Write all_metrics.csv from the current archive, dropping provenance columns.
    Ensures all_metrics.csv always reflects best-ever results.
    """
    from config import n_pinned_params                       # noqa: PLC0415
    from functions import FUNCTION_MAP                        # noqa: PLC0415

    metrics_path = DEFAULT_SOURCE
    out_fieldnames = [c for c in archive_fieldnames if c not in PROVENANCE_COLS]
    # Derived column (review B8): how many fitted parameters sit ON a finite
    # PARAM_BOUNDS wall.  AICc charges k for every parameter, including ones the
    # data never identified (richards nu at 0.1 or 20, hill n at 20,
    # double_power c at 20, amdahl alpha at 1 = the linear limit).  Derived here
    # rather than stored, so it can never disagree with the archived params.
    if "n_pinned" not in out_fieldnames:
        out_fieldnames.append("n_pinned")

    def _pinned(row):
        fn = row.get("func_name", "")
        f = FUNCTION_MAP.get(fn)
        if f is None:
            return ""
        vals = []
        for q in f.param_names:
            v = _to_float_or_none(row.get(f"p_{q}", ""))
            if v is None:
                return ""
            vals.append(v)
        return n_pinned_params(fn, f.param_names, vals)

    tmp = metrics_path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(archive.values(),
                          key=lambda r: (int(r["dataset_id"]), r["func_name"])):
            row = _with_recomputed_ic(row)
            writer.writerow({**row, "n_pinned": _pinned(row)})
    os.replace(tmp, metrics_path)


def _fmt(v: Optional[float]) -> str:
    return "" if v is None else f"{v:.17g}"


def _with_recomputed_ic(row: dict) -> dict:
    """Return a copy of an archive row whose aic/aicc/bic come from the
    project's single information-criteria implementation.

    The archive stores SSE, n and k; the criteria are DERIVED from them at
    sync time so that a change of convention (K = k + 1 since 5 Sep 2026,
    review item 2) can never leave stale columns behind, and so that a row
    injected by an older script cannot carry a differently-computed AICc.
    """
    from metrics import information_criteria                   # noqa: PLC0415
    out = dict(row)
    sse = _to_float_or_none(row.get("sse", ""))
    try:
        n = int(float(row.get("n_points", "") or "nan"))
        k = int(float(row.get("n_params", "") or "nan"))
    except (TypeError, ValueError):
        return out
    if sse is None or not _is_converged(row):
        return out
    ic = information_criteria(sse, n, k)
    for key in ("aic", "aicc", "bic"):
        v = ic[key]
        out[key] = "" if (v is None or (isinstance(v, float) and v != v)) else f"{v:.17g}"
    return out


def _sync_best_fits_csv(archive: dict):
    """
    Regenerate best_fits.csv from the archive (P0.1 fix).

    best_fits.csv holds one row per dataset: the argmax-R2, argmin-AIC and
    argmin-AICc function over that dataset's converged rows with finite metrics.
    Previously only all_metrics.csv was synced from the archive, so best_fits.csv
    silently went stale and fed wrong AICc winners into generate_report.py and
    analysis_predictive.py.  Mirrors metrics.summarize_dataset on the CSV rows.
    """
    by_ds: dict = {}
    for (ds_id, _func_name), row in archive.items():
        by_ds.setdefault(ds_id, []).append(_with_recomputed_ic(row))

    def _pick(rows, col, want_max):
        best_row, best_val = None, None
        # deterministic tie-break: exact ties (hamann/gamma_peak on a window
        # where both sit on the same optimum) resolve alphabetically, never by
        # the order rows happen to be stored in
        for r in sorted(rows, key=lambda r: r["func_name"]):
            if not _is_converged(r):
                continue
            v = _to_float_or_none(r.get(col, ""))
            if v is None:
                continue
            if best_val is None or (v > best_val if want_max else v < best_val):
                best_val, best_row = v, r
        return (best_row["func_name"] if best_row else ""), best_val

    fieldnames = ["best_r2_func", "best_r2_value", "best_aic_func",
                  "best_aic_value", "best_aicc_func", "best_aicc_value",
                  "dataset_id"]
    tmp = BEST_FITS_CSV + ".tmp"
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ds_id in sorted(by_ds):
            rows = by_ds[ds_id]
            r2_f, r2_v     = _pick(rows, "r2",   want_max=True)
            aic_f, aic_v   = _pick(rows, "aic",  want_max=False)
            aicc_f, aicc_v = _pick(rows, "aicc", want_max=False)
            writer.writerow({
                "best_r2_func":    r2_f,   "best_r2_value":   _fmt(r2_v),
                "best_aic_func":   aic_f,  "best_aic_value":  _fmt(aic_v),
                "best_aicc_func":  aicc_f, "best_aicc_value": _fmt(aicc_v),
                "dataset_id":      ds_id,
            })
    os.replace(tmp, BEST_FITS_CSV)


def _rebuild_params_json(archive: dict):
    try:
        from functions import FUNCTION_MAP
    except ImportError:
        print("  WARNING: cannot import FUNCTION_MAP — best_ever_params.json not written")
        return

    out: dict = {}
    for (ds_id, func_name), row in archive.items():
        row = _with_recomputed_ic(row)
        ds_key = f"ds{ds_id:02d}"
        if ds_key not in out:
            out[ds_key] = {}

        func = FUNCTION_MAP.get(func_name)
        if func is None:
            print(f"  WARNING: func_name={func_name!r} not in FUNCTION_MAP — skipping JSON entry")
            continue

        params_d: dict = {}
        stderr_d: dict = {}
        for pname in func.param_names:
            params_d[pname] = _to_float_or_none(row.get(f"p_{pname}", ""))
            stderr_d[pname] = _to_float_or_none(row.get(f"se_{pname}", ""))

        metrics_d = {
            "sse":          _to_float_or_none(row.get("sse",          "")),
            "rmse":         _to_float_or_none(row.get("rmse",         "")),
            "r2":           _to_float_or_none(row.get("r2",           "")),
            "aic":          _to_float_or_none(row.get("aic",          "")),
            "aicc":         _to_float_or_none(row.get("aicc",         "")),
            "bic":          _to_float_or_none(row.get("bic",          "")),
            "reduced_chi2": _to_float_or_none(row.get("reduced_chi2", "")),
        }

        out[ds_key][func_name] = {
            "converged":     _is_converged(row),
            "fallback_used": str(row.get("fallback_used", "")).lower() in ("true", "1"),
            "n_points":      int(row["n_points"]) if row.get("n_points") else None,
            "params":        params_d,
            "stderr":        stderr_d,
            "metrics":       metrics_d,
            "provenance": {
                "run_id":        row.get("run_id",        ""),
                "run_timestamp": row.get("run_timestamp", ""),
                "source_script": row.get("source_script", ""),
            },
        }

    tmp = BEST_EVER_JSON + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp, BEST_EVER_JSON)


# ---------------------------------------------------------------------------
# Core update logic
# ---------------------------------------------------------------------------

def _compare_rows(new_row: dict, archive_row: Optional[dict]) -> str:
    """
    Return the outcome string for this (dataset, function) pair.

    Outcomes:
      "new"            — first time we see this pair
      "improved"       — new SSE is better (lower) than archive
      "degraded"       — new SSE is worse; archive kept
      "skipped_failed" — new run failed (not converged or NaN SSE),
                         archive has a converged result
      "unchanged"      — no meaningful change
    """
    new_conv = _is_converged(new_row)
    new_sse  = _sse(new_row)

    if archive_row is None:
        return "new"

    old_conv = _is_converged(archive_row)
    old_sse  = _sse(archive_row)

    # New run failed
    if not new_conv or new_sse is None:
        return "skipped_failed" if old_conv else "unchanged"

    # New run converged; archive did not (or no finite SSE)
    if not old_conv or old_sse is None:
        return "improved"

    # Both converged with finite SSE
    if new_sse < old_sse:
        return "improved"
    if new_sse > old_sse:
        return "degraded"
    return "unchanged"


def update_archive(
    new_csv_path: str = DEFAULT_SOURCE,
    source_script: str = "unknown",
    dry_run: bool = False,
) -> dict:
    """
    Merge new_csv_path into the best-ever archive.

    Parameters
    ----------
    new_csv_path   : Path to a metrics CSV (same schema as all_metrics.csv).
    source_script  : Name of the script that produced the CSV (for provenance).
    dry_run        : If True, compute outcomes but do not write any files.

    Returns
    -------
    dict with keys: run_id, n_new, n_improved, n_degraded,
                    n_skipped_failed, n_unchanged
    """
    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    if not os.path.exists(new_csv_path):
        print(f"  WARNING: source CSV not found: {new_csv_path}")
        return {}

    # Read new CSV
    with open(new_csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        new_fieldnames = list(reader.fieldnames or [])
        new_rows = list(reader)

    if not new_rows:
        print("  WARNING: source CSV is empty — nothing to archive")
        return {}

    # Union the *existing* archive header with the new CSV's columns.  A partial
    # input CSV (e.g. an injection covering only a few functions, all named
    # p_a/p_b/p_c) must NOT drop other functions' parameter columns from the
    # archive — that bug truncated the archive to p_a/p_b/p_c and lost e.g.
    # electrolyte2's p_a5/p_b5/p_c5, richards' p_L/p_k/p_x0/p_nu, double_power's p_K.
    existing_header = []
    if os.path.exists(BEST_EVER_CSV):
        with open(BEST_EVER_CSV, newline="") as fh:
            existing_header = next(csv.reader(fh), [])
    archive_fieldnames = list(existing_header)
    for c in new_fieldnames + PROVENANCE_COLS:
        if c not in archive_fieldnames:
            archive_fieldnames.append(c)

    # Load existing archive
    archive = _load_archive(archive_fieldnames)

    run_id        = uuid.uuid4().hex[:8]
    run_timestamp = datetime.now(timezone.utc).isoformat()

    counters = dict(n_new=0, n_improved=0, n_degraded=0,
                    n_skipped_failed=0, n_unchanged=0)
    details: list[dict] = []

    for row in new_rows:
        try:
            key = (int(row["dataset_id"]), row["func_name"])
        except (KeyError, ValueError):
            continue

        outcome = _compare_rows(row, archive.get(key))
        counters[f"n_{outcome}"] += 1

        detail: dict = {
            "dataset_id": key[0],
            "func_name":  key[1],
            "outcome":    outcome,
        }

        if outcome == "new":
            if not dry_run:
                archive[key] = {**row,
                                "run_id":        run_id,
                                "run_timestamp": run_timestamp,
                                "source_script": source_script}
            detail["new_sse"] = _sse(row)
            details.append(detail)

        elif outcome == "improved":
            old = archive.get(key)
            detail["old_sse"] = _sse(old) if old else None
            detail["new_sse"] = _sse(row)
            detail["old_run_id"]        = old.get("run_id", "")        if old else ""
            detail["old_run_timestamp"] = old.get("run_timestamp", "") if old else ""
            details.append(detail)
            if not dry_run:
                archive[key] = {**row,
                                "run_id":        run_id,
                                "run_timestamp": run_timestamp,
                                "source_script": source_script}

        elif outcome == "degraded":
            old = archive.get(key)
            detail["old_sse"] = _sse(old) if old else None
            detail["new_sse"] = _sse(row)
            details.append(detail)
            # archive unchanged

        elif outcome == "skipped_failed":
            detail["new_converged"] = _is_converged(row)
            details.append(detail)

        # "unchanged" — not added to details

    summary = {"run_id": run_id, **counters}

    if not dry_run:
        _write_archive_csv(archive, archive_fieldnames)
        _sync_all_metrics_csv(archive, archive_fieldnames)
        _sync_best_fits_csv(archive)
        _rebuild_params_json(archive)
        _append_run_log(run_id, run_timestamp, source_script,
                        new_csv_path, len(new_rows), counters, details)

    _print_update_report(summary, details, source_script, dry_run)
    return summary


def _append_run_log(run_id, run_timestamp, source_script,
                    new_csv_path, n_rows, counters, details):
    event = {
        "run_id":           run_id,
        "run_timestamp":    run_timestamp,
        "source_script":    source_script,
        "new_csv_path":     new_csv_path,
        "n_rows_in_new_csv": n_rows,
        **counters,
        "details": details,
    }
    with open(RUN_LOG_JSONL, "a") as fh:
        fh.write(json.dumps(event) + "\n")


def _print_update_report(summary: dict, details: list, source: str, dry_run: bool):
    prefix = "[DRY RUN] " if dry_run else ""
    print(f"\n{'='*60}")
    print(f"{prefix}curate_fits: archive update complete")
    print(f"{'='*60}")
    print(f"  run_id  : {summary['run_id']}   source: {source}")
    print(f"  NEW: {summary['n_new']}   "
          f"IMPROVED: {summary['n_improved']}   "
          f"DEGRADED: {summary['n_degraded']} (old kept)   "
          f"SKIPPED FAILED: {summary['n_skipped_failed']}   "
          f"UNCHANGED: {summary['n_unchanged']}")

    improved = [d for d in details if d["outcome"] == "improved"]
    degraded = [d for d in details if d["outcome"] == "degraded"]

    if improved:
        print(f"\n  IMPROVED ({len(improved)}):")
        for d in improved:
            old = d.get("old_sse")
            new = d.get("new_sse")
            delta = (new - old) if (old is not None and new is not None) else None
            pct   = _pct(delta, old) if delta is not None else "N/A"
            old_s = f"{old:.6g}" if old is not None else "—"
            new_s = f"{new:.6g}" if new is not None else "—"
            print(f"    ds{d['dataset_id']:02d}  {d['func_name']:<18s}"
                  f"  SSE {old_s:>14s} → {new_s:>14s}  ({pct})")

    if degraded:
        print(f"\n  DEGRADED — archive kept ({len(degraded)}):")
        for d in degraded:
            old = d.get("old_sse")
            new = d.get("new_sse")
            delta = (new - old) if (old is not None and new is not None) else None
            pct   = _pct(delta, old) if delta is not None else "N/A"
            old_s = f"{old:.6g}" if old is not None else "—"
            new_s = f"{new:.6g}" if new is not None else "—"
            print(f"    ds{d['dataset_id']:02d}  {d['func_name']:<18s}"
                  f"  archive SSE {old_s:>14s}  vs new {new_s:>14s}  ({pct} worse)")

    if not dry_run:
        print(f"\n  Archive: {BEST_EVER_CSV}")
        print(f"  JSON   : {BEST_EVER_JSON}")
        print(f"  Log    : {RUN_LOG_JSONL}")
    print()


# ---------------------------------------------------------------------------
# --report
# ---------------------------------------------------------------------------

def report_archive():
    if not os.path.exists(BEST_EVER_CSV):
        print(f"No archive found at {BEST_EVER_CSV}")
        print("Run  python3 curate_fits.py  to create it.")
        return

    rows = []
    with open(BEST_EVER_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    n_total     = len(rows)
    n_converged = sum(1 for r in rows if _is_converged(r))

    funcs    = sorted({r["func_name"]   for r in rows})
    datasets = sorted({int(r["dataset_id"]) for r in rows})

    # Latest provenance
    latest_ts   = ""
    latest_rid  = ""
    latest_src  = ""
    for r in rows:
        ts = r.get("run_timestamp", "")
        if ts > latest_ts:
            latest_ts  = ts
            latest_rid = r.get("run_id", "")
            latest_src = r.get("source_script", "")

    print(f"\n{'='*60}")
    print(f"Archive status: {BEST_EVER_CSV}")
    print(f"{'='*60}")
    print(f"  Total entries     : {n_total}")
    print(f"  Converged entries : {n_converged}")
    print(f"  Functions covered : {len(funcs)}")
    print(f"  Datasets  covered : {len(datasets)}")
    print(f"  Last updated      : {latest_ts[:19]}  run_id={latest_rid}  source={latest_src}")

    print(f"\n  Per-function summary (converged fits | median SSE):")
    for fn in funcs:
        fn_rows = [r for r in rows if r["func_name"] == fn and _is_converged(r)]
        sses    = [s for r in fn_rows if (s := _sse(r)) is not None]
        med_sse = sorted(sses)[len(sses)//2] if sses else None
        med_s   = f"{med_sse:.6g}" if med_sse is not None else "—"
        print(f"    {fn:<22s}  {len(fn_rows):3d} datasets  median SSE = {med_s}")
    print()


# ---------------------------------------------------------------------------
# --compare (dry run)
# ---------------------------------------------------------------------------

def compare_to_archive(new_csv_path: str = DEFAULT_SOURCE):
    print(f"Comparing {new_csv_path}  vs  archive …")
    update_archive(new_csv_path=new_csv_path,
                   source_script=os.path.basename(new_csv_path),
                   dry_run=True)


def purge_failed_rows(dry_run: bool = False) -> int:
    """Blank the metric columns of every non-converged archive row (review B6).

    The DE fallback used to mask non-finite predictions and score the surviving
    points, so a sqrt_affine fit that is NaN at 63 of 66 x-values could land in
    the archive with converged=False and SSE ~ 1e-26.  Such a row never selects
    (winners are picked over converged rows only) but it sits in the
    source-of-truth archive with a fake number, and — worse — its tiny SSE makes
    _compare_rows treat any honest later fit as a "degradation" for any code
    that compares SSE without checking `converged`.

    A failed fit has no SSE.  This writes that.
    """
    if not os.path.exists(BEST_EVER_CSV):
        print(f"No archive at {BEST_EVER_CSV}")
        return 0
    with open(BEST_EVER_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    metric_cols = ["sse", "rmse", "r2", "aic", "aicc", "bic", "reduced_chi2"]
    n = 0
    for r in rows:
        if _is_converged(r):
            continue
        if not any(str(r.get(c, "")).strip() for c in metric_cols):
            continue
        print(f"  purging ds{int(r['dataset_id']):02d} {r['func_name']}: "
              f"sse={r.get('sse')!r} -> ''")
        for c in metric_cols:
            if c in r:
                r[c] = ""
        n += 1
    if n and not dry_run:
        archive = {(int(r["dataset_id"]), r["func_name"]): r for r in rows}
        _write_archive_csv(archive, fieldnames)
        _sync_all_metrics_csv(archive, fieldnames)
        _sync_best_fits_csv(archive)
        _rebuild_params_json(archive)
    print(f"purge_failed_rows: {n} row(s) purged"
          + (" (dry run)" if dry_run else ""))
    return n


def purge_datasets(ds_ids: list[int], dry_run: bool = False) -> int:
    """Remove every archive row of the given datasets (revision 2026-12).

    The archive keeps the lowest-SSE fit ever seen per (dataset, function).
    After a curve's stored data are corrected, an old row's SSE refers to the
    old data, so it would beat any honest refit of the new data.  Purge the
    rows of a corrected curve before refitting it with fit_all.py --datasets.
    """
    if not os.path.exists(BEST_EVER_CSV):
        print(f"No archive at {BEST_EVER_CSV}")
        return 0
    with open(BEST_EVER_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    drop = set(int(d) for d in ds_ids)
    keep = [r for r in rows if int(r["dataset_id"]) not in drop]
    n = len(rows) - len(keep)
    print(f"purge_datasets {sorted(drop)}: {n} row(s) removed"
          + (" (dry run)" if dry_run else ""))
    if n and not dry_run:
        archive = {(int(r["dataset_id"]), r["func_name"]): r for r in keep}
        _write_archive_csv(archive, fieldnames)
        _sync_all_metrics_csv(archive, fieldnames)
        _sync_best_fits_csv(archive)
        _rebuild_params_json(archive)
    return n


def resync_from_archive():
    """
    Regenerate all_metrics.csv, best_fits.csv and best_ever_params.json from the
    current archive WITHOUT merging any new results.  Use after editing nothing
    but wanting to rebuild derived files, or as the first step of rebuild_all.py.
    """
    if not os.path.exists(BEST_EVER_CSV):
        print(f"No archive at {BEST_EVER_CSV} — nothing to resync.")
        return
    with open(BEST_EVER_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    archive = {(int(r["dataset_id"]), r["func_name"]): dict(r) for r in rows}
    _sync_all_metrics_csv(archive, fieldnames)
    _sync_best_fits_csv(archive)
    _rebuild_params_json(archive)
    print(f"Resynced all_metrics.csv + best_fits.csv + best_ever_params.json "
          f"from {len(rows)} archive rows.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Curate best-ever fit archive.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source", default=DEFAULT_SOURCE,
        help="Path to metrics CSV to merge (default: results/metrics/all_metrics.csv)",
    )
    parser.add_argument(
        "--script", default=None,
        help="Name of the script that produced --source (provenance label)",
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Print archive status and exit",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Dry-run: show what would change without writing",
    )
    parser.add_argument(
        "--resync", action="store_true",
        help="Regenerate all_metrics.csv + best_fits.csv from the archive (no merge)",
    )
    parser.add_argument(
        "--purge-failed", action="store_true",
        help="Blank the metric columns of non-converged archive rows (review B6)",
    )
    parser.add_argument(
        "--purge-datasets", default=None,
        help="comma-separated dataset ids whose archive rows are removed "
             "(after their data were corrected; refit them next)",
    )
    args = parser.parse_args()

    if args.purge_datasets:
        purge_datasets([int(v) for v in args.purge_datasets.split(",")])
        return

    if args.purge_failed:
        purge_failed_rows()
        return

    if args.report:
        report_archive()
        return

    if args.compare:
        compare_to_archive(args.source)
        return

    if args.resync:
        resync_from_archive()
        return

    source_script = args.script or os.path.basename(args.source)
    update_archive(new_csv_path=args.source, source_script=source_script)


if __name__ == "__main__":
    main()
