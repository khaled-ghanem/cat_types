# Machine-learning classification of mastitis status from host and management variables

Reproducible analysis of three binary contrasts (normal vs subclinical, subclinical vs clinical,
normal vs clinical mastitis) in 547 cows and buffaloes. The pipeline applies **Framework 2
(hyperparameter tuning → feature selection)** from our earlier study
([Int J Legal Med 2026, doi:10.1007/s00414-026-03951-6](https://doi.org/10.1007/s00414-026-03951-6)),
adapted to these data. It uses six classifiers, five feature-selection (FS) methods and
Optuna tuning, all inside **nested cross-validation**.

## Key results

Outer (out-of-fold) performance with 95% bootstrap CIs. "CV-best" = the combination with the
highest inner-CV AUC (the final model). "Nested" = model choice repeated inside every outer fold.

| Sheet | n (pos.) | CV-best combination | ROC-AUC | Balanced acc. | MCC | Nested-procedure AUC |
|---|---|---|---|---|---|---|
| 1 Normal vs Subclinical | 489 (196) | LightGBM + Backward | 0.705 (0.654–0.758) | 0.688 (0.648–0.732) | 0.381 | 0.717 (0.668–0.765) |
| 2 Clinical vs Subclinical | 254 (58) | CatBoost + Backward | 0.692 (0.608–0.767) | 0.633 (0.561–0.703) | 0.235 | 0.715 (0.630–0.791) |
| 3 Normal vs Clinical | 351 (58) | CatBoost + Backward | 0.704 (0.612–0.788) | 0.701 (0.633–0.767) | 0.326 | 0.661 (0.578–0.736) |
| 2 + pathogen cultures (sensitivity) | 254 (58) | XGBoost + Backward | 0.809 (0.738–0.870) | 0.733 (0.661–0.791) | 0.415 | 0.800 (0.728–0.861) |

* Discrimination is moderate and does not depend on the choice of model or FS method. The
  selected models are not significantly better than the runners-up or than all-features
  logistic regression (DeLong, Holm p ≥ 0.14).
* Most test animals (83–89%) share their exact profile with training animals, probably the same
  herd and visit. When identical profiles are kept out of training, AUC falls to 0.60 / 0.62 / 0.70
  (`results/sensitivity_grouped_cv.xlsx`, Fig. S2).
* Host and management variables barely separate clinical from subclinical cases. Pathogen culture
  results add +0.12 AUC (DeLong p = 0.013).
* Robust predictors are winter season, bad hygiene, Cattle.farm < 300 (backyard/small-herd block),
  breed and age 5–9 y.

Full narrative and draft Methods/Results paragraphs: [`reports/results_summary.md`](reports/results_summary.md).

## Important data notes

* The predictors are **categorical** (breed, age band, season, hygiene, …), not morphometric.
* The raw workbook encodes the class in **letter case** (`cow` vs `Cow`, …). All text is
  harmonised before encoding. See [`reports/00_data_audit.md`](reports/00_data_audit.md).
* The three sheets are pairwise contrasts of **one** cohort and share animals, so they are compared
  descriptively only.
* There is no herd identifier, and the management variables are near-collinear.

## Export the encoded data

The analysis cleans text and encodes 10 categorical variables as 18 binary features
using the [codebook](src/data.py#L42). It creates no ratios, interaction terms or other
derived measurements. [Feature selection](src/fs.py) happens later inside cross-validation.

The raw workbook and the row-level export stay local. Place `Data.xlsx` next to
`analysis.ipynb` and install the dependencies below. To create
`results/encoded_features.xlsx` without training the models, run

```bash
python -m src.export_features
```

Each worksheet contains the model inputs before feature selection and a final
target column `y`. Exclude `y` from predictors. The sheets share animals and should
be analysed separately. T2P adds eight pathogen indicators for the sensitivity analysis.

| Sheet | Rows | Features | y = 0 | y = 1 |
|---|---:|---:|---|---|
| T1 | 489 | 18 | Normal | Subclinical |
| T2 | 254 | 18 | Subclinical | Clinical |
| T3 | 351 | 18 | Normal | Clinical |
| T2P | 254 | 26 | Subclinical | Clinical |

## Repository structure

```
cat_types/
├── analysis.ipynb          # end-to-end pipeline; runs top-to-bottom
├── Data.xlsx               # local input, supplied separately (sheets 1–3)
├── src/
│   ├── config.py           # seed, tasks, CV/tuning budget
│   ├── data.py             # cleaning, codebook (18 binary features)
│   ├── export_features.py  # local Excel export of model inputs and targets
│   ├── audit.py            # Table 1, Cramér's V, nMDS, PERMANOVA
│   ├── models.py           # 6 classifiers + Optuna search spaces
│   ├── fs.py               # Backward, Forward, RFE, SelectKBest, LASSO
│   ├── nested.py           # nested-CV runner (+ grouped-CV sensitivity), per-job cache
│   ├── results.py          # leaderboards, selection, frequencies
│   ├── metrics.py          # metrics, bootstrap CIs, DeLong, calibration
│   ├── interpret.py        # final refit + SHAP
│   └── plotting.py         # publication figures (PNG 600 dpi / PDF / TIFF-LZW)
├── results/                # Excel + JSON outputs (see below), with a local CV cache
├── figures/                # Figures 1–10, S1–S2 in three formats
├── reports/
│   ├── 00_data_audit.md
│   ├── 01_methods_log.md   # every design decision + deviations from the reference pipeline
│   ├── figure_captions.md
│   └── results_summary.md
└── requirements.txt
```

### Results files

| File | Content |
|---|---|
| `table1.xlsx` | n (%) per class, χ²/Fisher p, FDR q, Cramér's V, OR (95% CI), per sheet |
| `cramers_v_master.xlsx` | association matrix of the 12 variables (n = 547) |
| `leaderboards.xlsx` | all 36 rows per sheet (30 model × FS + 6 no-FS references): inner-CV AUC, 10 outer metrics with CIs, selected features |
| `final_metrics_with_CI.xlsx` | CV-best and nested-procedure metrics with 95% CIs |
| `delong_tests.xlsx` | DeLong comparisons (Holm-adjusted) |
| `calibration.xlsx` | calibration intercept/slope, Brier vs null |
| `selected_features_and_hyperparameters.xlsx` | full-data selections, tuned hyperparameters, per-fold selections |
| `tuned_hyperparameters.json` | tuned hyperparameters (full data) |
| `selection_frequency.xlsx` | feature-selection frequency (overall and per FS method) |
| `shap_mean_abs.xlsx` | mean \|SHAP\| of the final models |
| `sensitivity_grouped_cv.xlsx` | standard vs profile-grouped nested CV |
| `key_numbers.json` | machine-readable headline numbers |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb --ExecutePreprocessor.timeout=-1
```

* With `results/cache/` present, the notebook reuses the fitted cross-validation results and runs
  in about 10 minutes.
* `CAT_RECOMPUTE=1 jupyter nbconvert …` recomputes everything from scratch. This takes about
  2.5 h on 15 cores, dominated by random-forest feature selection.
* Each finished CV job is cached individually, so an interrupted run resumes where it stopped.

## Reproducibility

* `SEED = 42` for every splitter, Optuna sampler, model and bootstrap.
* Every model fit is single-threaded. Parallelism is across independent jobs, so results do
  not depend on the number of cores or on scheduling.
* Exact package versions are pinned in `requirements.txt` (Python 3.12).
* Reproducibility was checked by a full re-run from a clean kernel without the cache
  (`results/run1_reference/`).
