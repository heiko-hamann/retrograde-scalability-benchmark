"""
reproduce.py — regenerate every number, table and figure of the paper
"Descriptive Universality in Retrograde Scalability" from the stored results of this release.

    python reproduce.py              # paper outputs from the stored results
    python reproduce.py --analyses   # first rerun the analyses (needs the
                                     # withheld LMAPF curves, see README)

Outputs (all regenerated, none of them shipped):
    paper/nums.tex, paper/tables/tab_master.tex, paper/tables/tab_axes.tex
                                     corpus_v2.py
    paper/tables/tab_formulas.tex, docs/function_catalogue.{json,tex}
                                     paper/build_catalogue.py
    paper/nums_local.tex, paper/tables/tab_chi2_automata.tex
                                     paper/build_local_nums.py
    paper/figures/fig1_gallery.pdf   paper/fig1_gallery.py        (Fig. 1)
    paper/figures/fig_wins_by_family.pdf
                                     paper/fig_wins_by_family.py  (Fig. 2)
    paper/figures/fig_susceptibility.pdf, paper/nums_susceptibility.tex
                                     paper/fig_susceptibility.py  (Fig. 3)
    paper/figures/fig_window_ladder.pdf
                                     paper/fig_window_ladder.py   (Fig. 4)

After the run, every number macro the paper uses is compared with
reference/paper_numbers.csv; the script exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

PAPER = [
    ["corpus_v2.py"],
    ["paper/build_catalogue.py"],
    ["paper/build_local_nums.py"],
    ["paper/fig1_gallery.py"],
    ["paper/fig_wins_by_family.py"],
    ["paper/fig_susceptibility.py"],
    ["paper/fig_window_ladder.py"],
]
# the analyses whose outputs the paper producers read, in dependency order
# (the refit campaigns that produce their inputs are listed in the README)
ANALYSES = [
    ["analysis_aicc.py"], ["sensitivity_aicc_convention.py"], ["corpus_shape.py"],
    ["curve_descriptors.py"], ["asymptotics.py"], ["fit_diagnostics.py"],
    ["analysis_semantic_clustering.py"],
    ["sensitivity_extrap_warmstart.py", "--reuse"], ["analysis_regret.py"],
    ["analysis_regret_matched.py"], ["analysis_regret_replicates.py"],
    ["plot_window_ladder_per_dataset.py"], ["analysis_coverage.py"],
    ["analysis_window_robustness.py"], ["generate_report.py"],
]
# files the analyses read that this release does not contain
WITHHELD = [f"datasets/supplied/{i}.csv" for i in range(35, 41)] + [
    "sims/lmapf/truncation_ladder_fits.csv", "sims/lmapf/lmapf_dense.csv",
    "sims/lmapf/lmapf_window_raw.csv", "sims/lmapf/lmapf_eval_raw.csv"]


def run(cmd):
    t0 = time.time()
    print(f">>> {' '.join(cmd)}", flush=True)
    rc = subprocess.run([PY, *cmd], cwd=ROOT).returncode
    print(f"    exit {rc}, {time.time() - t0:.0f} s", flush=True)
    if rc:
        raise SystemExit(f"reproduce.py: {cmd[0]} failed (exit {rc})")


def macros(path):
    text = open(os.path.join(ROOT, path)).read()
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}(?:\s*%.*)?$", text, re.M))


def compare():
    got = {**macros("paper/nums.tex"), **macros("paper/nums_local.tex"),
           **macros("paper/nums_susceptibility.tex")}
    diff = 0
    with open(os.path.join(ROOT, "reference", "paper_numbers.csv")) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        v = got.get(r["macro"])
        if v != r["value"]:
            diff += 1
            print(f"  DIFF \\{r['macro']}: paper {r['value']!r}, regenerated {v!r}")
    print(f"{len(rows) - diff} of {len(rows)} numbers of the paper reproduced")
    return diff == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--analyses", action="store_true",
                    help="rerun the analyses before the paper outputs")
    a = ap.parse_args()
    for d in ("paper/tables", "paper/figures", "docs"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    if a.analyses:
        missing = [f for f in WITHHELD if not os.path.exists(os.path.join(ROOT, f))]
        if missing:
            raise SystemExit(
                "reproduce.py --analyses: the analyses read the LMAPF curves and "
                "sweeps, which are withheld from this release (README, 'Withheld "
                "data').  Missing:\n  " + "\n  ".join(missing) +
                "\nThe stored outputs of the analyses are included; run "
                "'python reproduce.py' to rebuild the paper from them.")
        for cmd in ANALYSES:
            run(cmd)
    t0 = time.time()
    for cmd in PAPER:
        run(cmd)
    ok = compare()
    print(f"reproduce.py: done in {time.time() - t0:.0f} s"
          f"{'' if ok else ' WITH DIFFERENCES'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
