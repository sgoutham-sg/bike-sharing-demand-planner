# Data Leakage Prevention Strategy

This project enforces strict temporal and operational leakage prevention across data preparation, feature engineering, validation, tuning, calibration, and testing.

## 1. Chronological Splits (No Random Shuffling)
- **Initial Training Window:** `2011-01-01` through `2012-11-05`
- **Chronological Validation & Conformal Calibration Window:** `2012-11-06` through `2012-12-03` (28 days, 672 hourly slots, 670 observed)
- **Held-Out Test Window:** `2012-12-04` through `2012-12-31` (28 days, 672 hourly slots, 670 observed)
- All hyperparameter tuning, feature ablations, and final model selection were frozen using only validation results prior to `2012-12-04`.

## 2. Forecast-Origin Isolation
For any forecast date $D$, the forecast origin is $(D - 1\text{ day}, 23{:}00{:}00)$. All 24 hourly predictions ($00{:}00\text{--}23{:}00$ on date $D$) are generated simultaneously without reading any target observation from date $D$ or later:
- Same-hour lags (`lag_24h`, `lag_48h`, `lag_168h`, `lag_336h`) are strict multiples of 24 hours, so hour `23:00` of date $D$ never reads hour `00:00` of date $D$.
- Rolling summaries (`rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_mean_24h_prev_day`, `same_hour_same_workingday_mean_28d`) terminate strictly at $D - 1$.
- Automated test `forecast_origin_invariance` corrupts all targets and weather from $D$ onward to `99999` / `-99` and verifies `max |delta| == 0.0`.

## 3. Exclusion of Future Weather and Target Decomposition
- **Target leakage excluded:** `casual`, `registered`, and `cnt` (since `cnt = casual + registered`).
- **Future weather excluded:** `temp`, `atemp`, `hum`, `windspeed`, and `weathersit` are excluded from all deployment-valid models because actual tomorrow weather is not known at forecast origin without an external NWP weather forecast feed. (A separate non-deployable Oracle Weather benchmark is isolated strictly for research comparison.)
- **Identifiers excluded:** `instant`, `dteday`, `timestamp`, `is_observed`.

## 4. Missing Timestamp Integrity
The 165 missing hourly records across 2011–2012 (including `2012-12-24 04:00` and `2012-12-25 03:00` in test) are preserved on the canonical 17,544-hour grid as `is_observed = False` with `cnt = NaN`. They are never zero-filled and are excluded from MAE, RMSE, WAPE, Bias, and matched daily sums.

## 5. Preprocessing Isolation
Inside scikit-learn Pipelines (`Ridge Regression`, `Random Forest`, `Extra Trees`), `SimpleImputer(strategy="median")` and `StandardScaler()` are fit strictly inside each rolling pre-origin training slice (`date < D`).
