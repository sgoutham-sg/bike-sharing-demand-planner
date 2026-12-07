# Demo Video Script (3–5 Minutes)

> **Recording Note:** This script guides a live screen-recording walkthrough of the actual running Streamlit application (`streamlit run app/streamlit_app.py`). No video file is pre-recorded or fabricated in the repository.

**Target Duration:** ~4 minutes

---

## Segment 1 — Normal Day Walkthrough (0:00 – 0:50)
1. Start on **Operations Dashboard** (`app/streamlit_app.py`). Point out the header banner showing **Historical Evaluation / Demo Mode (2012-12-04 to 2012-12-31)**.
2. Select **`2012-12-05`** (Wednesday, working day) and keep **`XGBoost (Tuned)`** selected.
3. Walk through the KPI cards and the **24-Hour Predicted vs. Actual Demand** chart:
   - Predicted 24h total: **6,077 rentals** (vs. actual observed **5,729**; Reliability Status: **Normal**).
   - Point to the **Top 3 Predicted Peak Hours** table: **08:00** (726 predicted vs. 759 actual), **18:00** (596 vs. 609), and **17:00** (585 vs. 605).
4. Read the **Day-Level** and **Peak-Hour** plain-language explanations derived from TreeSHAP (e.g., morning commute schedule, recent comparable working-day average at 08:00, and last week's same-hour ridership), plus the system-wide **Operator Recommendation**.

## Segment 2 — Model Switch Demonstration (0:50 – 1:40)
1. Change the **Forecasting Model** selector from **`XGBoost (Tuned)`** to **`Weekly Seasonal Naive`**.
2. Show every dependent component updating immediately:
   - The predicted curve changes (`5,260` daily total on 2012-12-05; peak order shifts to `08:00`, `17:00`, `18:00`).
   - The **Explanation Method** switches from *TreeSHAP Additive Feature Attribution* to *Exact Mathematical Baseline Formula (`weekly_seasonal_naive`)*, showing the exact prior-week lookup (`2012-11-28 08:00`: 692 bikes).
   - The **28-Day Held-Out Test Summary** at the bottom updates from `XGBoost (Tuned)` (**MAE 38.79, RMSE 63.91, WAPE 24.14%**) to `Weekly Seasonal Naive` (**MAE 62.88, RMSE 110.18, WAPE 39.14%**).

## Segment 3 — Unusual Day & Missing Timestamp Handling (1:40 – 2:30)
1. Switch back to **`XGBoost (Tuned)`** and select **`2012-12-25`** (Christmas Day, Public Holiday).
2. Point out three critical behaviors:
   - **Reliability Warning (`Caution`):** The forecast-time uncertainty detector flags that `2012-12-25` is a public holiday with limited historical examples (and notes `2012-12-24` had missing hours), reminding operators that future weather is not observed.
   - **Peak Shift:** Unlike `Weekly Seasonal Naive` (which blindly copies Dec 18's Tuesday commute peaks of 662/572/525), `XGBoost (Tuned)` lowers total volume to **1,732 rentals** and shifts top-3 peaks to midday (`16:00`, `13:00`, `12:00`).
   - **Missing Timestamp Integrity:** Point to `03:00` on the chart—it renders as an explicit gap (not zero) and the KPI card labels the actual daily total as `Incomplete: 23/24 hrs observed`.

## Segment 4 — Model Comparison & Selection Evidence (2:30 – 3:15)
1. Switch in the sidebar to **Technical Laboratory** and open **Tab 1 — Model Comparison**.
2. Walk through all 13 evaluated models across Baselines, Feature-Based ML, and Classical Time-Series (`ETS`, `SARIMA`, `SARIMAX`).
3. Highlight the selection decision made strictly on the Nov 6 – Dec 3 validation window (`XGBoost (Tuned)`: Val MAE `49.90`, Test MAE `38.79`, 9.80s CPU runtime vs. `Extra Trees (Tuned)` at 48.53s and `SARIMAX` at 39.75s). Briefly mention Tab 2 (**Tuning Experiments**) showing diminishing returns past depth 5 / `lr=0.05`.

## Segment 5 — Explanation Validation & Counterfactual Check (3:15 – 3:55)
1. Open **Tab 5 — Explanation Validation**.
2. Show the **SHAP Reconstruction Checks** (`max_reconstruction_error = 0.000359` across 72 hourly predictions for XGBoost; `0.0` for Ridge).
3. Use the **Interactive Live Counterfactual Tester** on `2012-12-05 08:00` (e.g., increasing `same_hour_same_workingday_mean_28d` by `+80` or `lag_168h` by `+100`) and show the prediction shifting in the expected direction, while noting why tree step thresholds mean counterfactual deltas need not equal averaged Shapley values.

## Segment 6 — Leakage Prevention Statement (3:55 – 4:25)
1. Open **Tab 4 — Leakage Audit** (`8/8 Checks Passed`) and summarize:
   - Strict chronological split (`Train <= 2012-11-05`, `Val 2012-11-06..2012-12-03`, `Test 2012-12-04..2012-12-31`).
   - Exclusion of actual future weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) and target decompositions (`casual`, `registered`).
   - Daily forecast origin at `D - 1 day, 23:00`: all lags are multiples of 24 hours and rolling windows end at `D - 1`.
   - Click **Run Live Target-Day Corruption Test** to verify `max feature delta = 0.000000e+00` when target-day actuals are overwritten.
