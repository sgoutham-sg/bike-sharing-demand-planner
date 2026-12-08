# 🚲 Bike-Share Demand Planner with Explainable Forecasts

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.52-FF4B4B?logo=streamlit&logoColor=white)](https://bike-sharing-demand-planner.streamlit.app/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20(Tuned)-0284C7)](docs/model_selection.md)
[![Test MAE 38.79](https://img.shields.io/badge/Test%20MAE-38.79%20bikes%2Fhr-10B981)](results/model_comparison.csv)
[![Leakage Audit 8/8 Passed](https://img.shields.io/badge/Leakage%20Audit-8%2F8%20Passed-059669)](results/leakage_audit.json)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-2563EB)](https://bike-sharing-demand-planner.streamlit.app/)
[![Demo Video](https://img.shields.io/badge/Demo%20Video-Walkthrough-F59E0B)](https://drive.google.com/file/d/1hfFSW2RYkeEpdTc5FeF_J5P6j6q0fu-u/view?usp=sharing)

> **Live Deployed App:** [bike-sharing-demand-planner.streamlit.app](https://bike-sharing-demand-planner.streamlit.app/)  
> **Demo Video Walkthrough:** [Watch 3–5 Min Video Demo](https://drive.google.com/file/d/1hfFSW2RYkeEpdTc5FeF_J5P6j6q0fu-u/view?usp=sharing)  
> **Documentation:** [Project Write-Up PDF](docs/Bike_Share_Demand_Planner_Project_Writeup.pdf) · [Explainability Methodology](docs/explanation_methodology.md) · [Leakage Prevention](docs/leakage_prevention.md) · [Model Selection](docs/model_selection.md)

An end-to-end, leakage-free **24-hour-ahead hourly bike-sharing demand forecasting and operational planning system** built on the UCI Bike Sharing dataset (Capital Bikeshare, Washington D.C., 2011–2012). At a strict **`D - 1` 23:00 (11:00 PM)** forecast origin—using zero future weather observations—the system generates all 24 hourly predictions (`00:00–23:00`) for system-wide shift staffing and fleet readiness, backed by a **13-model multi-paradigm validation funnel**, exact **`TreeSHAP`** attributions, **stratified 90% conformal uncertainty intervals**, and a **live What-If counterfactual simulator**.

---

## End-to-End System Architecture

```mermaid
flowchart TD
    S1["1. Data Integrity & Feature Pipeline<br/>17,544-hr canonical grid (165 missing slots as NaN)<br/>Strict D-1 23:00 origin cutoff -> 30 pre-origin features"]
    S2["2. Chronological Funnel & Selection<br/>Train <= 2012-11-05 | Val: Nov 6–Dec 3 | Test: Dec 4–Dec 31<br/>13-model comparison -> XGBoost (Tuned)"]
    S3["3. Explainability, Uncertainty & Safety<br/>Exact TreeSHAP + Stratified 90% Conformal Intervals<br/>Pre-Origin Caution Detector + 8/8 Leakage Checks (0.000000e+00 delta)"]
    S4["4. 3-Tab Streamlit Operations App<br/>Daily Demand Planner | Verify Explanations (What-If) | Technical Laboratory"]

    S1 --> S2 --> S3 --> S4
```

---

## Strict 11:00 PM Operational Cutoff (Zero-Leakage Guarantee)

Every forecast for calendar date $D$ is issued at **`(D - 1, 23:00:00)`** and audited programmatically ([results/leakage_audit.json](results/leakage_audit.json), **8/8 checks passed**):

- **`chronological_split_order`:** Strictly chronological boundaries (`Train <= 2012-11-05`, `Val: 2012-11-06..2012-12-03`, `Test: 2012-12-04..2012-12-31`) with zero random shuffling or overlap.
- **`target_leakage_excluded`:** `casual`, `registered`, and `cnt` are excluded from inputs (`cnt = casual + registered`).
- **`future_weather_excluded`:** Actual future weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) is excluded from all deployment-valid models because tomorrow's realized weather is unknown at 11:00 PM.
- **`lag_multiples_of_24h`:** All lags (`[24, 48, 168, 336]` hours) and pre-origin rolling summaries end strictly on $D - 1$, ensuring hour `23:00` of day $D$ never reads hour `00:00` of day $D$.
- **`missing_timestamps_not_zero_filled`:** All `165` missing records (`2012-12-24 04:00` and `2012-12-25 03:00` in test) remain `NaN` (`is_observed = False`) and are excluded from metrics and matched daily sums (`670 / 672` valid test slots).
- **`forecast_origin_invariance` & `vectorized_equals_origin_features`:** Overwriting all `cnt` and `temp` values from date $D$ onward to `99999` / `-99` yields a **`0.000000e+00`** change across all 30 features, and vectorized matrix construction matches origin-by-origin construction identically (`0.000000e+00` delta across 672 test slots).
- **Isolated Preprocessing:** `SimpleImputer` and `StandardScaler` live inside `scikit-learn` `Pipeline`s fit exclusively on pre-origin `date < D` slices.

---

## Complete Project Structure

```text
RAP-bikeSharingDemandPlanner/
├── .streamlit/
│   └── config.toml                 # Enforced light theme & hidden auto sidebar nav
├── app/
│   ├── streamlit_app.py            # Main 3-tab Streamlit entrypoint & sidebar presets
│   ├── components/
│   │   └── charts.py               # Reusable Plotly charts (24h forecast, What-If, SHAP, errors)
│   ├── pages/
│   │   ├── operations.py           # Tab 1: Daily Demand Planner (KPIs, shifts, peaks, drivers)
│   │   ├── what_if.py              # Tab 2: Interactive Verify Explanations (What-If) simulator
│   │   └── technical_lab.py        # Tab 3: 7-tab Technical Laboratory & live audits
│   └── styles/
│       └── theme.css               # Clean light SaaS card & contrast styling
├── data/
│   ├── hour.csv                    # 17,379 hourly records (2011–2012)
│   ├── day.csv                     # 731 daily aggregate records
│   └── Readme.txt                  # Original UCI dataset documentation
├── docs/
│   ├── demo_video_script.md        # 3–5 minute walkthrough script
│   ├── explanation_methodology.md  # ~1-page explainability & uncertainty write-up
│   ├── leakage_prevention.md       # Leakage control specification
│   └── model_selection.md          # Validation-only model selection rationale
├── models/
│   ├── baseline_models/
│   │   └── forecast_traces.joblib  # Exact historical lookup traces & TS decompositions
│   └── selected_model/
│       ├── conformal_calibrators.joblib
│       ├── estimators_*.joblib     # Per-model origin-specific persisted estimators
│       └── model_config.json       # Frozen selected model configuration
├── notebooks/
│   └── exploratory_analysis.ipynb  # Reproducible EDA notebook
├── results/
│   ├── dataset_audit.json          # Dimensions, nulls, missing slots, distributions
│   ├── error_analysis*.csv         # Hourly, daily & segment post-event error tables
│   ├── evaluation_metrics.json     # Full hourly/daily metrics, coverage & runtimes
│   ├── explanation_validation.csv  # Counterfactual & perturbation checks
│   ├── failure_case_studies.json   # Structured highest-error day post-mortems
│   ├── forecasts.csv               # 672 rolling test slots x 13 deployable models
│   ├── leakage_audit.json          # Automated 8/8 leakage verification report
│   ├── model_comparison.csv        # Validation vs. test comparison across 13 models
│   ├── model_selection.json        # Selection scores & rationale
│   ├── tuned_config.json           # Final tuned hyperparameters & oracle validation
│   ├── tuning_results.csv          # All 29 systematic validation tuning runs
│   └── validation_initial_comparison.csv
├── src/
│   ├── __init__.py
│   ├── config.py                   # YAML config & path helpers
│   ├── data_audit.py               # Programmatic dataset audit
│   ├── data_preprocessing.py       # 17,544-slot canonical grid & chronological splits
│   ├── feature_engineering.py      # Origin-safe 30-feature builder & semantic labels
│   ├── leakage_audit.py            # Automated leakage check suite
│   ├── baseline_models.py          # 5 Category A baseline models
│   ├── ml_models.py                # 5 Category B ML models
│   ├── time_series_models.py       # 3 Category C classical TS models (ETS, SARIMA, SARIMAX)
│   ├── validation.py               # Initial 28-day chronological benchmark
│   ├── tuning.py                   # 5 systematic tuning experiments (validation-only)
│   ├── model_selection.py          # Multi-criteria validation model selector
│   ├── rolling_forecast.py         # Full rolling 24h evaluation & artifact persistence
│   ├── uncertainty.py              # Stratified 90% conformal intervals & rarity detector
│   ├── explainability.py           # Model-specific & semantically grouped explanations
│   ├── explanation_validation.py   # SHAP reconstruction & counterfactual test runner
│   ├── error_analysis.py           # Post-event failure & weather segment diagnostics
│   ├── recommendations.py          # System-wide operational action engine
│   └── evaluation.py               # Hourly & matched-daily metrics engine
├── tests/
│   ├── test_data.py                # Dataset dimensions, missing slots & splits
│   ├── test_features.py            # Origin invariance & feature exclusion
│   ├── test_leakage.py             # Leakage audit & target-corruption invariance
│   ├── test_forecasts.py           # 672-slot grid, intervals, runtime & UI imports
│   ├── test_metrics.py             # Missing-observation exclusion & sMAPE safety
│   └── test_explanations.py        # SHAP additivity, model switching & baseline math
├── config.yaml
├── requirements.txt
└── run.py                          # CLI pipeline runner
```

---

## Step-by-Step Setup & How to Run

### Prerequisites
- **Python 3.12**, **CPU-only** (no GPU required; full rolling pipeline runs in **~8.4 minutes**, comfortably under the 10-minute CPU constraint).

### Step 1: Clone & Create Virtual Environment
```powershell
git clone https://github.com/sgoutham-sg/bike-sharing-demand-planner.git
cd bike-sharing-demand-planner
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Launch the Streamlit App (Instant Start via Pre-Computed Artifacts)
```bash
streamlit run app/streamlit_app.py
```

### Step 4 (Optional): Re-Run the Full Pipeline from Scratch
```bash
python run.py --stage all      # Full pipeline (~506.7s on CPU, within 600s limit)
# Or run individual stages:
python run.py --stage audit    # Dataset audit -> results/dataset_audit.json
python run.py --stage leakage  # Automated leakage checks -> results/leakage_audit.json
python run.py --stage validate # Initial 28-day validation benchmark
python run.py --stage tune     # Systematic tuning -> results/tuning_results.csv
python run.py --stage select   # Model selection -> results/model_selection.json
python run.py --stage forecast # Rolling 28-day test forecasts, explanations & error analysis
```

### Step 5: Run Automated Test Suite
```bash
python -m pytest -v            # 18 passed across data, features, leakage, forecasts, metrics & explanations
```

---

## Navigating the Operations Web App

- **Sidebar Controls:**
  - **Quick Demo Dates:** One-click presets for `Normal Day (2012-12-14)`, `Christmas (2012-12-25)`, and `Post-Holiday (2012-12-26)`.
  - **Date Picker & Model Selector:** Bounded calendar (`2012-12-04`–`2012-12-31`) and live switching across `XGBoost (Tuned)`, `Weekly Seasonal Naive`, and all evaluated models, plus a `Show Expected Range (90%)` toggle and a `2×2` error card summary (`Test MAE`, `Test RMSE`, `Test WAPE`, `Selected Day MAE`).
- **Tab 1 — `Daily Demand Planner`:** Top KPI cards, 3-column operational shift breakdown (`Morning`, `Afternoon`, `Night`), full-width 24h Predicted vs. Actual chart with `Inspect Specific Hour`, `Top 3 Peak Hours` table, `Operator Action Plan`, `Plain-Language Forecast Explanation` with semantically grouped driver chart, 3 stacked `Peak-Hour Explanations` cards, and a collapsible evaluation summary.
- **Tab 2 — `Verify Explanations (What-If)`:** Interactive counterfactual simulator adjusting `Last Week's Same-Hour Demand (-50%..+50%)`, `Yesterday's Same-Hour Demand (-50%..+50%)`, and `Override Schedule` (`Keep Scheduled`, `Force Public Holiday`, `Force Regular Working Day`) with live KPIs and dual-line comparison across active models.
- **Tab 3 — `Technical Laboratory`:** 7 evidence sub-tabs covering **Model Comparison**, **Tuning Experiments**, **Feature Analysis** (Global `TreeSHAP`), **Leakage Audit** (with live target-corruption test), **Explanation Validation** (SHAP reconstruction + live counterfactual tester), **Error Analysis**, and **Methodology & Limitations**.

---

## Key Results & Engineering Findings

### Table 1 — Multi-Paradigm Model Benchmark (28-Day Rolling Splits, `670 / 672` Valid Test Hours)

| Model | Category | Val MAE | Val RMSE | Test MAE | Test RMSE | Test WAPE | Test $R^2$ | Test CPU Time | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Tuned)** | Feature-Based ML | 49.90 | 78.83 | **38.79** | **63.91** | **24.14%** | **0.8428** | 11.32s | **SELECTED FINAL MODEL** |
| HistGradientBoosting | Feature-Based ML | 51.59 | 82.09 | 40.30 | 66.55 | 25.08% | 0.8296 | 49.79s | Evaluated ML Alternative |
| Extra Trees (Tuned) | Feature-Based ML | **48.57** | **78.28** | 40.64 | 68.50 | 25.30% | 0.8194 | 46.13s | Evaluated ML Alternative |
| Random Forest | Feature-Based ML | 51.03 | 81.65 | 42.28 | 70.55 | 26.32% | 0.8085 | 50.78s | Evaluated ML Alternative |
| Ridge Regression (Tuned) | Feature-Based ML | 50.81 | 80.95 | 45.48 | 77.77 | 28.31% | 0.7672 | 1.79s | Evaluated ML Alternative |
| SARIMAX (Calendar Exog) | Classical TS | 66.50 | 104.37 | 51.27 | 79.03 | 31.91% | 0.7596 | 50.86s | Evaluated Classical TS |
| Persistence Baseline | Baseline | 72.96 | 121.27 | 54.45 | 91.29 | 33.89% | 0.6793 | 0.28s | Baseline Reference |
| Daily Seasonal Naive | Baseline | 72.96 | 121.27 | 54.45 | 91.29 | 33.89% | 0.6793 | 2.19s | Baseline Reference |
| SARIMA (24h Seasonal) | Classical TS | 71.80 | 119.42 | 56.27 | 92.37 | 35.03% | 0.6716 | 5.32s | Evaluated Classical TS |
| Weekly Seasonal Naive | Baseline | 80.53 | 126.89 | 62.88 | 110.18 | 39.14% | 0.5327 | 2.31s | Benchmark Baseline |
| ETS (Holt-Winters 168h) | Classical TS | 75.44 | 121.69 | 64.05 | 107.05 | 39.87% | 0.5589 | 0.57s | Evaluated Classical TS |
| Moving Average (7d Same-Hour) | Baseline | 80.31 | 115.71 | 64.31 | 97.95 | 40.03% | 0.6308 | 0.34s | Baseline Reference |
| Seasonal Moving Average (4w) | Baseline | 62.14 | 105.95 | 67.81 | 117.64 | 42.21% | 0.4674 | 0.30s | Baseline Reference |

> **Separate Non-Deployable Oracle Benchmark:** `XGBoost (Oracle Weather)`—which uses realized future weather unavailable at 11:00 PM—achieved `41.82` Val MAE and **`32.01` Test MAE** (`51.84` RMSE, `0.8966` $R^2$). The **`6.78` MAE** gap relative to `XGBoost (Tuned)` (`38.79`) directly quantifies the uncertainty introduced by unforecasted weather.

### Finding 2 — Pre-Test Validation Tuning & Ablations (`2012-11-06` – `2012-12-03`)
All 29 tuning runs ([results/tuning_results.csv](results/tuning_results.csv)) were frozen strictly prior to `2012-12-04`:
- **History Length:** Full `All available` (~22 months) outperformed shorter windows (`49.97` Val MAE / `79.31` RMSE vs. `54.26` for `30d`, `53.62` for `90d`, and `51.01` for `365d`).
- **Lag & Rolling Features:** `Lag 24` alone reached `49.35` Val MAE but suffered higher tail error (`83.91` RMSE) and bias (`+13.81`); adding `Lags 24,48,168 + Rolling` lowered RMSE to **`79.31`** and bias to **`+2.91`**.
- **Depth, Regularization & Features:** `max_depth=5`, `learning_rate=0.05`, `n_estimators=250`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=3` with combined `Numeric + Cyclical + Domain` rush-hour interactions (`49.90` Val MAE, `78.83` RMSE) beat `Numeric Only` (`50.10`), `Cyclical Only` (`49.95`, `+8.61` bias), and `No Domain Rush Interactions` (`51.01`). `XGBoost (Tuned)` cut test MAE by **`-38.3%`** over `Weekly Seasonal Naive` (`38.79` vs. `62.88`).

### Finding 3 — Stratified Conformal Uncertainty & Post-Event Error Diagnosis
- **90% Conformal Calibration:** Split-conformal intervals stratified by `(workingday, hour_band)` from November validation residuals achieved **`94.78%` empirical coverage** across the 670 valid December test hours.
- **Pre-Origin Rarity Detection:** Without peeking at test targets or weather, the detector flagged `Caution` on Dec 24 (after Dec 23's sharp demand drop, $z = -2.80$), Christmas Dec 25 (`holiday = 1`), and Dec 26 ($z = -2.66$ + missing lag slot).
- **Retrospective Weather Diagnosis ([results/error_analysis_segments.csv](results/error_analysis_segments.csv)):** Errors remained low on Clear (`33.57` MAE, `3.3%` outside PI) and Mist (`33.66` MAE, `4.4%` outside PI) hours, but spiked to **`83.86` MAE** (`+80.69` overprediction bias, `17.4%` outside PI) across the `69` hours of unexpected `Light Rain / Snow` (e.g., Dec 24 and Dec 26).

### Finding 4 — Explanation Faithfulness & Operational Scope
- **Exact Additivity:** `TreeSHAP` reconstruction error across 72 hourly predictions was at most **`0.000359`** (`mean = 5.19e-05`), and standardized `Ridge` coefficient reconstruction error was **`0.0`**.
- **Semantic Grouping & Operator Safety:** Raw features are summed into 6 distinct semantic groups with zero raw column names exposed in operator prose, and recommendations remain strictly at the **system-wide shift staffing level** because UCI data contains aggregated city totals without station IDs or origin-destination flows.

---

## Dataset Citation

Fanaee-T, Hadi, and João Gama. "Event labeling combining ensemble detectors and background knowledge." *Progress in Artificial Intelligence* (2013): 1–15. DOI: [https://doi.org/10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3)
