# Bike-Share Demand Planner with Explainable Forecasts

An end-to-end, leakage-free 24-hour-ahead hourly bike-sharing demand forecasting system with model-faithful explainability, chronological conformal uncertainty, automated explanation validation, and a two-workspace Streamlit application built on the UCI Bike Sharing dataset.

---

## 1. Project Overview & Problem Statement

City bike-share operations teams need next-day hourly rental forecasts to prepare fleet readiness ahead of morning and evening demand peaks. Because operations staff are not data scientists, forecasts must be paired with plain-language, model-faithful explanations, honest uncertainty warnings, and system-wide planning recommendations.

This repository delivers:
- A leakage-audited, forecast-origin-aware **rolling 24-hour forecasting pipeline** across Baselines, Feature-Based ML, and Classical Time-Series models.
- Systematic chronological **hyperparameter and feature tuning** strictly isolated from the 28-day held-out test window.
- A **model-specific explainability engine** (TreeSHAP, exact linear coefficients, baseline lookup traces, and time-series decompositions) that updates dynamically when switching models.
- Chronological **conformal prediction intervals** and forecast-time **unusual-day detection**.
- A two-page **Streamlit application** (*Operations Dashboard* + *Technical Laboratory*) backed by persisted models and 18 passing automated `pytest` checks.

---

## 2. Dataset Source & Description

- **Source:** UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011–2012).
- **Files (`data/`):**
  - `hour.csv`: 17,379 rows × 17 columns (`2011-01-01` to `2012-12-31`).
  - `day.csv`: 731 rows × 16 columns (daily aggregates; 0 mismatches against hourly sums).
  - `Readme.txt`: Original dataset documentation.
- **Missing Timestamp Integrity:** Out of `731 × 24 = 17,544` expected hourly slots, **165 slots are missing** in `hour.csv`. In the final 28-day held-out test window (`2012-12-04` to `2012-12-31`), **670 of 672** slots are observed, with two missing timestamps verified programmatically:
  - `2012-12-24 04:00:00`
  - `2012-12-25 03:00:00`
- Missing actuals are preserved on the canonical grid as `NaN` (`is_observed = False`), never zero-filled, and excluded from MAE/RMSE/WAPE/Bias calculations and matched daily totals.

---

## 3. Architecture

```text
data/ (hour.csv, day.csv, Readme.txt)
  └─▶ src/data_audit.py & src/data_preprocessing.py  (17,544-slot canonical grid)
        └─▶ src/feature_engineering.py & src/leakage_audit.py  (origin-safe features)
              ├─▶ src/baseline_models.py      (5 Category A baselines)
              ├─▶ src/ml_models.py            (5 Category B ML models)
              └─▶ src/time_series_models.py   (3 Category C classical TS models)
                    └─▶ src/validation.py & src/tuning.py  (Nov 6 – Dec 3 val only)
                          └─▶ src/model_selection.py       (frozen before test)
                                └─▶ src/rolling_forecast.py (Dec 4 – Dec 31 test: 672 slots/model)
                                      ├─▶ src/explainability.py & src/explanation_validation.py
                                      ├─▶ src/uncertainty.py & src/error_analysis.py
                                      └─▶ app/streamlit_app.py (Operations + Technical Lab)
```

---

## 4. Technology Stack

- **Language:** Python 3.12
- **Data & Modeling:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `statsmodels`, `joblib`
- **Explainability:** `shap` (`TreeExplainer`)
- **UI & Visualization:** `streamlit`, `plotly`
- **Testing & Config:** `pytest`, `PyYAML`, `nbformat`

*(Note: `lightgbm` is listed in `requirements.txt` as optional; during multi-model pipeline execution on Windows, `lightgbm 4.7.0` exhibited a C-level OpenMP access violation when co-loaded after `xgboost`, so `HistGradientBoosting` from `scikit-learn` is used as the histogram GBDT benchmark alongside `XGBoost`.)*

---

## 5. Installation & Environment Setup

```bash
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 6. How to Run

### Run individual pipeline stages or full end-to-end pipeline
```bash
python run.py --stage audit       # Dataset audit -> results/dataset_audit.json
python run.py --stage leakage     # Automated leakage checks -> results/leakage_audit.json
python run.py --stage validate    # Initial 28-day validation benchmark
python run.py --stage tune        # Systematic tuning -> results/tuning_results.csv
python run.py --stage select      # Model selection -> results/model_selection.json
python run.py --stage forecast    # Rolling 28-day test forecasts, explanations & error analysis
python run.py --stage all         # Run all stages sequentially
```

### Run automated tests
```bash
python -m pytest -v
```

### Launch the Streamlit web application
```bash
streamlit run app/streamlit_app.py
```

---

## 7. Model Comparison Results (28-Day Chronological Splits)

- **Validation Window:** `2012-11-06` to `2012-12-03` (`670 / 672` valid hourly observations)
- **Held-Out Test Window:** `2012-12-04` to `2012-12-31` (`670 / 672` valid hourly observations)

| Model | Category | Val MAE | Val RMSE | Test MAE | Test RMSE | Test WAPE | Test Bias | Test $R^2$ | Test CPU Time | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Tuned)** | Feature-Based ML | 49.90 | 78.83 | **38.79** | **63.91** | **24.14%** | +14.18 | **0.8428** | 9.80s | **SELECTED FINAL MODEL** |
| HistGradientBoosting | Feature-Based ML | 51.59 | 82.09 | 40.30 | 66.55 | 25.08% | +13.10 | 0.8296 | 49.74s | Evaluated ML Alternative |
| Extra Trees (Tuned) | Feature-Based ML | **48.57** | **78.28** | 40.64 | 68.50 | 25.30% | +16.66 | 0.8194 | 48.53s | Evaluated ML Alternative |
| Random Forest | Feature-Based ML | 51.03 | 81.65 | 42.28 | 70.55 | 26.32% | +16.68 | 0.8085 | 51.84s | Evaluated ML Alternative |
| Ridge Regression (Tuned) | Feature-Based ML | 50.81 | 80.95 | 45.48 | 77.77 | 28.31% | +17.22 | 0.7672 | 2.13s | Evaluated ML Alternative |
| SARIMAX (Calendar Exog) | Classical TS | 66.50 | 104.37 | 51.27 | 79.03 | 31.91% | +8.17 | 0.7596 | 39.75s | Evaluated Classical TS |
| Persistence Baseline | Baseline | 72.96 | 121.27 | 54.45 | 91.29 | 33.89% | +5.23 | 0.6793 | 0.19s | Baseline Reference |
| Daily Seasonal Naive | Baseline | 72.96 | 121.27 | 54.45 | 91.29 | 33.89% | +5.23 | 0.6793 | 1.84s | Baseline Reference |
| SARIMA (24h Seasonal) | Classical TS | 71.80 | 119.42 | 56.27 | 92.37 | 35.03% | +6.14 | 0.6716 | 5.25s | Evaluated Classical TS |
| Weekly Seasonal Naive | Baseline | 80.53 | 126.89 | 62.88 | 110.18 | 39.14% | +35.46 | 0.5327 | 1.89s | Benchmark Baseline |
| ETS (Holt-Winters 168h) | Classical TS | 75.44 | 121.69 | 64.05 | 107.05 | 39.87% | +43.92 | 0.5589 | 0.57s | Evaluated Classical TS |
| Moving Average (7d Same-Hour) | Baseline | 80.31 | 115.71 | 64.31 | 97.95 | 40.03% | +19.92 | 0.6308 | 0.29s | Baseline Reference |
| Seasonal Moving Average (4w) | Baseline | 62.14 | 105.95 | 67.81 | 117.64 | 42.21% | +42.50 | 0.4674 | 0.27s | Baseline Reference |

*Separate Non-Deployable Research Benchmark (uses actual future weather, excluded from selection):* `XGBoost (Oracle Weather)` achieved Validation MAE `41.82` (RMSE `68.14`) and Test MAE `32.01` (RMSE `51.84`, $R^2$ `0.8966`).

---

## 8. Final Model Selection Reasoning

`XGBoost (Tuned)` (`max_depth=5`, `learning_rate=0.05`, `n_estimators=250`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=3`, `All available history`, lags 24/48/168 + rolling summaries + numeric/cyclical calendar + rush-hour interactions) was chosen on validation because:
1. It improved validation MAE by **30.63 bikes/hr (-38.0%)** over Weekly Seasonal Naive (`80.53` → `49.90`) and by **16.60 bikes/hr** over the best classical time-series model (`SARIMAX`, `66.50`).
2. Compared with `Extra Trees (Tuned)` (`48.57` val MAE), `XGBoost (Tuned)` had lower validation bias (`+2.80` vs `+7.34`), **3.4× faster** validation rolling time (`9.86s` vs `33.82s`), fast C++ `TreeSHAP` inference, and went on to achieve the **best held-out test MAE (`38.79`), RMSE (`63.91`), WAPE (`24.14%`), and $R^2$ (`0.8428`)**.

---

## 9. Tuning Summary (Validation Only)

- **History Length:** `All available` (`49.97` MAE, `79.31` RMSE) outperformed `30d` (`54.26`), `90d` (`53.62`), and `365d` (`51.01`).
- **Lag & Rolling Features:** `Lags 24,48,168 + Rolling` cut RMSE from `83.91` (`Lag 24` alone) to `79.31` and lowered bias from `+13.81` to `+2.91`.
- **Model Depth:** `max_depth=5` (`49.64` MAE) outperformed `max_depth=3` (`50.45`) and `max_depth=7` (`50.29`).
- **Regularization & Features:** Adding `subsample=0.85`, `min_child_weight=3`, `learning_rate=0.05`, `n_estimators=250` reduced validation RMSE to `78.83`; keeping both numeric + cyclical calendar + domain rush-hour interactions outperformed every ablation (`No Domain`: `51.01`, `No Cyclical`: `50.10`).

---

## 10. Leakage Prevention, Explainability, Uncertainty & Validation

- **Leakage Audit (`results/leakage_audit.json`):** **8/8 automated checks passed**, including `forecast_origin_invariance` (corrupting target-day and future `cnt`/`temp` yields `0.000000e+00` feature change) and `vectorized_equals_origin_features` (`0.000000e+00` delta across all 672 test slots).
- **Explainability (`docs/explanation_methodology.md`):** TreeSHAP for tree models, exact standardized linear contributions for Ridge, exact historical lookup/averaging traces for baselines, and level/trend/seasonal/exogenous decompositions for classical TS models.
- **Uncertainty:** Split-conformal 90% intervals calibrated on chronological validation residuals stratified by `(workingday, hour_band)` achieved **94.78% empirical test coverage** for `XGBoost (Tuned)`, paired with forecast-time rarity/holiday warnings.
- **Explanation Validation (`results/explanation_validation.csv`):**
  - SHAP additive reconstruction error: max `0.000359` across 72 hourly XGBoost predictions (`0.0` for Ridge).
  - Counterfactual perturbations on `2012-12-05` peak hours (`lag_168h`, `lag_24h`, `same_hour_same_workingday_mean_28d`, `workingday` flip) all moved predictions in the expected direction; threshold/flat regions on two weekend/holiday steps are honestly logged as `Diverged`. Weekly Seasonal Naive shifted by `+100.0` identically when `cnt(t-168h)` increased by `+100`.

---

## 11. Measured CPU Runtime & Tests

- **Full Pipeline (`python -m src.rolling_forecast`, val calibration + 28-day test across all 13 models + SHAP validation + error analysis):** **509.72s** (8.5 min, within 600s limit).
- **Selected Model (`XGBoost (Tuned)`) 28-day test rolling time:** **9.80s**.
- **Automated Tests (`python -m pytest -v`):** **18 / 18 passed in 29.44s**.

---

## 12. Limitations

1. **No Future Weather Feed:** Unexpected rain/snow or temperature drops (e.g., Dec 24 & Dec 26, 2012) cannot be anticipated without an external weather forecast API.
2. **City-Wide Aggregation Only:** The UCI dataset has no station IDs, coordinates, or origin-destination flows, so station-level bike rebalancing cannot be inferred.
3. **Attribution $\ne$ Causation:** SHAP values reflect statistical model associations, not causal mechanisms.

---

## 13. Dataset Citation

Fanaee-T, Hadi, and João Gama. "Event labeling combining ensemble detectors and background knowledge." *Progress in Artificial Intelligence* (2013): 1–15. DOI: [https://doi.org/10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3)

## 14. Demo Video

- **Demo Script:** [docs/demo_video_script.md](docs/demo_video_script.md)
- **Demo Video Link:** *(Add link here after recording live Streamlit walkthrough using `docs/demo_video_script.md`)*
