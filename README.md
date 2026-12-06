# Forest-fire episode early warning: Sumatra and Kalimantan

**Authors:** Ahmed Mohamed Ibrahim Mohamed (ahmed.mohamed@binus.ac.id) · Nabil Ghani Sjarief (nabil.sjarief@binus.ac.id)
Binus University, Computer Science · Course COMP6784001 Fundamentals of Data Science

![Data overview](figures/fig1_data_overview.png)

**Question.** How far ahead can we warn of a fire episode in a 1°×1° cell, and do rainfall, El Niño (ONI) and the Indian Ocean Dipole (DMI) add anything beyond fire history and the calendar?

**Answer (test period 2022–2025, never used for any choice).**
- Predicting a 2-week fire episode (≥10 VIIRS hotspots in a cell) one week ahead: PR-AUC **0.75** vs 0.22 for guessing the base rate and 0.66 for "same as last two weeks" (persistence).
- Seasonal climatology is the biggest gain over fire history alone, growing with lead time (+0.03 at 1 week, +0.10 to +0.12 at 7 weeks for random forest and gradient boosting; all CIs exclude 0).
- Local rainfall adds a small gain at 1 week (+0.012 for both models; the CI excludes 0 for random forest, not for gradient boosting) and nothing reliable beyond that. ENSO+IOD depend on the model: for gradient boosting they add +0.02 at 3 and 5 weeks (CI excludes 0) but **lower skill at 7 weeks (−0.04)**; for random forest the change stays within ±0.005 and is not reliable beyond 1 week. Treat the climate-index gain as small and model-dependent.
- Grouped permutation importance (1-week lead): seasonality 0.269, fire history 0.251, rainfall/weather 0.039, ENSO+IOD 0.013.

## Data (all free)
| Source | What | Access |
|---|---|---|
| NASA FIRMS VIIRS S-NPP, country archive (Indonesia) | hotspots 2012-01-20 … 2025-12-31, nominal+high confidence, type 0 (vegetation fire) | firms.modaps.eosdis.nasa.gov/data/country/ |
| Open-Meteo historical archive | daily rain, temperature, humidity at 7 peat/farm sites (Riau, Jambi, S. Sumatra, W/C/S/E Kalimantan) | open-meteo.com (CC BY 4.0) |
| NOAA CPC ONI | El Niño index | cpc.ncep.noaa.gov |
| NOAA PSL DMI (HadISST) | Indian Ocean Dipole | psl.noaa.gov |

`data/` holds the cell-day aggregates actually used (the raw FIRMS files are ~250 MB); how they were built is in `docs/data_collection.md`.

**Attribution.** Weather data © Open-Meteo.com, CC BY 4.0 (https://open-meteo.com). Hotspot data: NASA FIRMS (we acknowledge the use of data and imagery from NASA's Fire Information for Resource Management System, part of NASA's Earth Science Data and Information System). ONI: NOAA Climate Prediction Center. DMI: NOAA Physical Sciences Laboratory.

## Method
- Panel: 133 cells (≥150 hotspots in training years only) × 700 weeks.
- Target: ≥10 hotspots in the 2 weeks starting `lead` weeks ahead; leads 1, 3, 5, 7.
- Features: fire history (lags, 1/2/4/8/26-week sums, FRP, regional activity, weeks since fire), seasonal climatology (cell-by-week mean, **training years only**), rainfall 14/30/60/90 d, dry-day streak, rain anomaly vs training climatology, temp, humidity (nearest same-island site), ONI lagged 2 months, DMI lagged 1–2 months (only released information).
- Split: train 2012–2019, validation 2020–2021, test 2022–2025, with purge gaps of 2+lead weeks. Thresholds tuned on validation F1.
- Models: logistic regression, random forest, gradient boosting; feature sets A fire → B +season → C +weather → D +ENSO/IOD. Baselines: prevalence, persistence, climatology.
- Uncertainty: month-block bootstrap (1000 resamples) for ΔPR-AUC.
- Choices fixed before running: K=10, cell filter, split dates, leads, model settings. Nothing was tuned on the test years.

## Statistical hypothesis tests (Basic Statistics)
Six hypotheses were written down in `src/hypothesis_tests.py` before the tests were run (alpha = 0.05, Holm correction over the six). Run with `python3 src/hypothesis_tests.py data results` (needs `results/model_table.csv` from the pipeline).

| | Hypothesis | Test | Result |
|---|---|---|---|
| H1 | Aug-Oct hotspots higher in El Niño years | Mann-Whitney U | p = 0.085, **not rejected** (only 3 El Niño years) |
| H2 | Lower 30-day rain anomaly before episode weeks | Mann-Whitney U + year-block bootstrap | rejected; P(episode week drier) = 0.617 [0.555, 0.661] |
| H3 | Episodes more likely after a dry spell of 30+ days | two-proportion z, odds ratio | rejected; 86.9% vs 45.7%, OR 7.85 [4.85, 13.49] |
| H4 | Sumatra and Kalimantan annual totals differ | Wilcoxon signed-rank | rejected (Holm p = 3.7e-4); Kalimantan higher in 14 of 14 years |
| H5 | ONI positively related to annual total | Spearman | rejected; rho = 0.84 [0.52, 0.96] |
| H6 | DMI positively related to annual total | Spearman | rejected, borderline (Holm p = 0.049); rho = 0.53 [0.05, 0.81] |

Descriptive statistics (mean, median, SD, skewness, Shapiro-Wilk) are in `results/descriptive_stats.csv`; the annual totals used for H1, H4-H6 are in `results/annual_aug_oct_totals.csv`; the test table is `results/hypothesis_tests.csv`. Figures: `figures/fig6_enso_tests.png`, `figures/fig7_rain_tests.png`. Caveats: 14 annual points, cell-weeks are not independent (p-values for H2-H3 are descriptive; effect intervals use a year-block bootstrap).

## Honest limitations
- Hotspots are satellite detections, not burned area; counts depend on overpass and cloud/haze (a bias that is worst in the biggest fires).
- Cells are spatially correlated, so bootstrap CIs (month blocks) still understate uncertainty somewhat.
- The test years contain one El Niño (2023) and two La Niñas; the regime breakdown (fig 4) is descriptive, with no CI.
- Training prevalence (34%) is higher than validation/test (18%/22%) because 2015 and 2019 were extreme; calibration of raw probabilities is not claimed.
- Rainfall comes from 7 reanalysis points, not gauges or satellite rainfall (CHIRPS would be the natural upgrade). No peat map or land-cover data.
- Random-forest numbers are slightly higher than gradient-boosting ones (D: 0.752 vs 0.746); the bootstrap uses gradient boosting.

## Reproduce
```
pip install -r requirements.txt
python3 src/pipeline.py data results     # ~4 min, writes metrics, bootstrap, importance
python3 src/make_figures.py data results figures
```
Re-running from a clean copy reproduces every metric exactly (fixed seed 42). `results/model_table.csv` (36 MB, the full feature table) is regenerated by the pipeline and is git-ignored.

Files: `results/metrics_test.csv`, `bootstrap_dpr_auc.csv`, `group_importance.csv`, `severe_episode_lead1.csv`, `test_predictions_lead1.csv`, `figures/fig1–fig7.png`.
