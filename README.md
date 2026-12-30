# Retrograde Scalability Benchmark

[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](requirements.txt)

Data and code for the paper **Common Scalability Laws Across
Ten Fields and the Limits of Locating the Optimum** (Heiko Hamann, manuscript in preparation for submission).

Many systems perform best at an intermediate size: robot swarms, road traffic,
animal groups, electrolytes, databases. Adding members (robots, cars, threads) first helps, then hurts.
Scalability laws are fitted to such curves to predict the best size, often from
measurements that stop before the optimum. This benchmark asks how many laws are
needed to describe such curves, and how well a fitted law predicts beyond the
measured sizes.

![Twelve of the 32 curves, from road traffic, robot swarms, databases, electrolytes, fish schools and spin systems, each with the law that fits it best.](assets/readme_banner.png)

## At a glance

- **32 curves** of performance versus system size: 30 traced from published
  figures, one supplied by the authors of its study, one from our own
  simulation, each with its source (`datasets/SOURCES.csv`).
- **34 candidate laws** in 32 families, from Amdahl and Gunther's universal
  scalability law to peaked and saturating forms, each fitted to every curve.
  Four of them are derived from a model in which parallel tasks lose output to
  interference, and two were suggested by a symbolic-regression search on the
  curves (EqFind).
- **Three traffic cellular automata** (Nagel-Schreckenberg and two variants)
  with all raw runs, as controls whose mechanism is known.
- **Window and extrapolation analyses**: laws fitted to the first part of a
  curve, scored by how much performance their recommended size loses.
- **One command** regenerates every number, table and figure of the paper and
  checks the numbers against the published values.

## The function library

Each curve is fitted with 34 candidate laws. They differ most in what they
predict beyond the data, so the paper groups them into six classes by their
behavior at large size: persistent growth, a nonzero ceiling, algebraic decline,
exponential-family decline, lognormal decline, or a local polynomial that
eventually turns or diverges. Supplementary Table S2 of the paper gives the
formulas, parameters and origins; `functions.py` implements them.

![The 34 laws in six classes, each drawn with typical parameters, with its formula.](assets/function_library.png)

## Quick start

Python 3.11 is required (the pinned NumPy 1.24 has no wheels for 3.13 or later).

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python reproduce.py
```

`reproduce.py` takes up to ten minutes, nearly all of it for the refits shown in
Fig. 4. It writes the paper's numbers, tables
and figures under `paper/` and ends with

```
221 of 221 numbers of the paper reproduced
```

or lists every number that differs (exit status 1).

## Repository layout

| Path | Content |
|---|---|
| `datasets/digitized/<id>.csv` | curves traced from published figures (columns `x`, `y`) |
| `datasets/generated/41.csv` | curve 32: our ARGoS reproduction of the stick-pulling experiment |
| `datasets/generated/toy_nasch_*.csv` | mean curves of the traffic automata (four parameter settings) |
| `datasets/SOURCES.csv` | one row per curve: paper id, file, system, axes, source and DOI |
| `sims/nasch*/` | the three traffic automata and their raw runs (`*_raw.csv`, one row per replicate) |
| `sims/studies/` | full-density sweep (study C5) and weighted fits (study C6) of the automata |
| `results/archive/` | the fit archive: best parameters of every law on every curve |
| `results/metrics/` | fit statistics (SSE, R², AIC, AICc, BIC) of every fit |
| `results/analysis/` | model selection, windows, extrapolation, regret and robustness results |
| `report_figures/report_numbers.json` | aggregate numbers that `corpus_v2.py` turns into the paper's macros |
| `reference/paper_numbers.csv` | every number the paper prints, with its producer |
| `*.py` | function library (`functions.py`), fitting pipeline (`fit_all.py`), analyses |
| `paper/*.py` | producers of the paper's numbers, tables and figures |
| `reproduce.py` | runs the producers and checks the numbers |
| `MANIFEST.txt` | SHA-256 of every file, the source commit, and what was removed for this release |

## Reproducing the paper

`reproduce.py` runs the producers below on the stored results. Their outputs
are not part of the repository.

| Paper item | Output | Producer |
|---|---|---|
| Numbers in the text, Table 1 | `paper/nums.tex` | `corpus_v2.py` |
| Further numbers (Methods, automata) | `paper/nums_local.tex` | `paper/build_local_nums.py` |
| Fig. 1, the corpus | `paper/figures/fig1_gallery.pdf` | `paper/fig1_gallery.py` |
| Fig. 2, wins by family | `paper/figures/fig_wins_by_family.pdf` | `paper/fig_wins_by_family.py` |
| Fig. 3, interference laws and susceptibility; numbers in its text | `paper/figures/fig_susceptibility.pdf`, `paper/nums_susceptibility.tex` | `paper/fig_susceptibility.py` |
| Fig. 4, the window ladder | `paper/figures/fig_window_ladder.pdf` | `paper/fig_window_ladder.py` |
| Supplementary Table S1, the corpus, and the axis table | `paper/tables/tab_master.tex`, `tab_axes.tex` | `corpus_v2.py` |
| Supplementary Table S2, the function library | `paper/tables/tab_formulas.tex` | `paper/build_catalogue.py` |
| Supplementary Table S3, the automata | `paper/tables/tab_chi2_automata.tex` | `paper/build_local_nums.py` |

The figures in the paper were cropped to their content with `pdfcrop`.

The stored results come from the following analyses of the full corpus, in
dependency order.

1. **Fits** of every law to every curve: `fit_all.py`, `curate_fits.py`
   (writes `results/archive/` and `results/metrics/`); toys: `fit_toys.py`.
2. **Refit campaigns**, several hours on one core: `analysis_predictive.py`,
   `analysis_perturbation.py` (also `--level 0.01`), `analysis_extrapolation.py`
   (also `--suffix _seed3001 --seed-offset 3001`), `analysis_extrapolation_peak.py`,
   `sensitivity_seeds.py`, `sensitivity_logspace.py`, `bootstrap_winners.py`,
   `analysis_model_averaging.py`, `analysis_digitization_noise.py`.
3. **Analyses of the stored fits**, minutes: `analysis_aicc.py`,
   `sensitivity_aicc_convention.py`, `corpus_shape.py`, `curve_descriptors.py`,
   `asymptotics.py`, `fit_diagnostics.py`, `analysis_semantic_clustering.py`,
   `sensitivity_extrap_warmstart.py`, `analysis_regret.py`,
   `analysis_regret_matched.py`, `analysis_regret_replicates.py`,
   `plot_window_ladder_per_dataset.py` (refits the windows, about 15 minutes),
   `analysis_coverage.py`, `analysis_window_robustness.py`, `generate_report.py`.

`reproduce.py --analyses` runs step 3 first. These analyses read the withheld
LMAPF data (see below), so in this release the option stops with a list of the
missing files.

The traffic automata are run by `sims/nasch/nasch_traffic.py`,
`sims/nasch_vdr/nasch_vdr.py` and `sims/nasch_krauss/nasch_krauss.py`; the
studies by `sims/studies/c5_full_density.py` and `c6_weighted_fits.py`. Each
script's header gives its parameters and command line. The header image is drawn
by `paper/fig_readme.py`, the function-library image by `paper/fig_readme_laws.py`.

## Data

### Curve numbering

The paper numbers the curves 1 to 32. The code and the result files use the
ids of the working corpus (`dataset_id`, `v1_id`, `ds01` … `ds41`).
`datasets/SOURCES.csv` maps one to the other (`paper_id`, `old_id`), as does
`results/analysis/aicc_winners_v2.csv` (`v2_id`, `v1_id`).

Four digitized curves are outside the corpus but stay in the release because
some analyses of the whole archive read them: old ids 3, 21 and 34 have too
few points (5, 8 and 5), and old id 12 duplicates old id 1. Old ids 35 to 39
are further maps of the LMAPF system of curve 31; they are withheld, and their
rows have been removed from the result files.

### Withheld data

Curve 31 (old id 40) is the throughput of lifelong multi-agent path finding on
the Paris map. Its values were supplied by the authors of the source (Jiang et
al., arXiv 2026; see `datasets/SOURCES.csv`) and are not published. Until they
permit redistribution, this release leaves out:

- the curve itself;
- its fitted parameters, their standard errors and its absolute y-values in
  every result file (the cells are empty);
- our reruns of their simulator and all results derived from them.

The scalar statistics of curve 31 (AICc, R², winners, regrets, classes) stay,
so every number of the paper is reproduced. Fig. 1 shows curve 31 as an empty
panel. `MANIFEST.txt` lists, per file, how many rows were removed or emptied.

### Sources

The curves in `datasets/digitized/` are our measurements of figures in the
publications listed in `datasets/SOURCES.csv`. When you use a curve, please
cite its source as well as this benchmark.

## Versions

- **v1.1.0** (30 December 2026): 34 laws. Adds the broken power law and the
  double power law with a constant, both chosen after seeing the curves; all
  analyses rerun with them. New paper title.
- **v1.0.0** (December 2026): 32 laws. Adds four laws of the interference model
  (generalized Lamb-Oseen, generalized Planck, Hill and Weibull activation ×
  survival), all analyses rerun with them, Fig. 3, and an exploratory selection
  among the laws that can peak.
- Commits of November 2026 (untagged): 28 laws, under the paper's earlier title
  "Can Scalability Laws Extrapolate?".

## License

- Code (`*.py`): [MIT](LICENSE).
- Data and results (`datasets/`, `results/`, `report_figures/`, `reference/`,
  `assets/`, the CSV files under `sims/`): [CC BY 4.0](LICENSE-DATA).

## Citation

If you use the benchmark, please cite the paper and this repository
(`CITATION.cff`; GitHub's "Cite this repository" button reads it):

```bibtex
@unpublished{hamann2026scalability,
  author = {Hamann, Heiko},
  title  = {Common Scalability Laws Across Ten Fields and the Limits of
            Locating the Optimum},
  year   = {2026},
  note   = {Manuscript in preparation. Data and code:
            https://github.com/heiko-hamann/retrograde-scalability-benchmark}
}
```
