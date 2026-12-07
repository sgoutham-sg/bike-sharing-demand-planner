# Model Selection Report (Validation Evidence Only)

Model selection was frozen using strictly the 28-day chronological validation window (`2012-11-06` through `2012-12-03`, 670 observed hourly slots out of 672) prior to evaluating the held-out test set (`2012-12-04` through `2012-12-31`).

## Candidate Shortlist (Post-Tuning Validation)

| Model | Category | Val MAE | Val RMSE | Val WAPE | Val Bias | Val CPU Time | Explainability |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Tuned)** | Feature-Based ML | **49.90** | **78.83** | **23.64%** | **+2.80** | **9.86s** | Exact C++ TreeSHAP (fast interactive) |
| Extra Trees (Tuned) | Feature-Based ML | 48.57 | 78.28 | 23.01% | +7.34 | 33.82s | TreeSHAP (slower on 150 deep trees) |
| Ridge Regression (Tuned) | Feature-Based ML | 50.81 | 80.79 | 24.08% | +9.51 | 1.25s | Exact standardized linear coefficients |
| SARIMAX (Calendar Exog) | Classical TS | 66.50 | 104.37 | 31.51% | -0.24 | 39.56s | AR/seasonal + calendar exog decomposition |
| Seasonal Moving Average (4w) | Baseline | 62.14 | 105.95 | 29.44% | +36.39 | 0.26s | 4-week same-hour-weekday mean |
| Weekly Seasonal Naive | Baseline | 80.53 | 126.89 | 38.16% | +0.69 | 1.88s | Exact 7-day lag lookup |

## Decision: `XGBoost (Tuned)`

`XGBoost (Tuned)` (`max_depth=5`, `learning_rate=0.05`, `n_estimators=250`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=3`, `history_days=All`, lags 24/48/168 + rolling summaries + cyclical/numeric calendar + rush-hour domain interactions) was selected as the final operational model because:

1. **Accuracy & Calibration:** It outperformed Weekly Seasonal Naive by 30.63 MAE (-38.0%) and the strongest classical time-series model (`SARIMAX (Calendar Exog)`) by 16.60 MAE, while maintaining low validation bias (+2.80 vs +7.34 for Extra Trees and +9.51 for Ridge).
2. **Speed:** Daily rolling retraining across 28 days completed in 9.86s CPU time (3.4× faster than `Extra Trees (Tuned)` at 33.82s).
3. **Explainability:** Shallow depth-5 boosted trees allow exact, millisecond-latency `TreeSHAP` explanations inside the Streamlit Operations Dashboard without approximation.
4. **Simplicity & Safety:** Uses only pre-origin lags, rolling summaries, and known calendar variables—zero future weather or target leakage.
