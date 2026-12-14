# Multi-Product Demand Forecasting & Inventory Optimization System

**Author:** Divyansh Sahai  
**Qualification:** Master of Arts in Economics (Specialization in Trade & Finance), 2024–26  
**Institute:** Indian Institute of Foreign Trade (IIFT)

An end-to-end demand forecasting and inventory optimization system built on the M5 Walmart retail dataset, combining Python, XGBoost, time-series feature engineering, PostgreSQL, and Google OR-Tools.

---

## 1. Business Problem & Objective

Retail businesses face a constant trade-off:
- **Order too little** → stockouts, lost sales, dissatisfied customers.
- **Order too much** → tied-up capital, warehouse costs, higher holding costs.

This project builds two connected components:
1. **Demand Forecasting Engine** — predicts daily unit demand per product-store for the next 28 days.
2. **Inventory Optimization Engine** — converts forecasts into safety stock, reorder points, and budget-constrained replenishment quantities.

**Forecast horizon:** 28 days  
**Granularity:** product-store level (500 series)  
**Primary evaluation metric:** WAPE (Weighted Absolute Percentage Error), supported by MAE and RMSE.

---

## 2. Dataset

- **Source:** M5 Forecasting dataset (Walmart retail sales, Kaggle).
- **Subset:** 10 stores × 50 items = **500 product-store series**.
- **Selection rule:** sorted by store and category IDs only — no sales data used → **no information leakage**.
- **Date range:** 2011-01-29 to 2016-04-24 (1,913 days).
- **Total rows in analytical dataset:** 956,500.
- **Zero-demand share:** 63.4% (sparse retail demand).

---

## 3. Technical Stack

- **Language:** Python 3.11 (conda environment `m5forecast`)
- **Data handling:** pandas, NumPy, pyarrow
- **Machine learning:** XGBoost, Scikit-learn
- **Statistical baselines:** Statsmodels
- **Optimization:** Google OR-Tools (SCIP solver)
- **Database:** PostgreSQL 19 + SQLAlchemy + psycopg2
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Windows, 4 GB RAM (memory-safe chunked loading throughout)

---

## 4. Project Structure

Multi_Product_Demand_Forecasting_Inventory_Optimization/
├── data/
│ ├── raw/ # Original M5 files (untouched)
│ └── processed/ # sales_subset_500.csv, analytical_dataset.parquet,
│ # features_dataset.parquet, demand_profile.csv
├── notebooks/
├── src/
├── outputs/
│ ├── forecasts/ # test_recursive_predictions.parquet,
│ │ # val_recursive_predictions.parquet, baseline_predictions.parquet
│ ├── eval/ # baseline_results.csv, val_model_comparison.csv,
│ │ # test_model_comparison.csv, feature_importance.csv
│ └── inventory/ # reorder_point_policy.csv, optimized_policy.csv,
│ # optimization_summary.csv, scenario_analysis.csv
├── visualisations/ # stage10_scenarios.png
├── docs/
├── main.ipynb # Complete end-to-end notebook (Stages 1–11)
├── requirements.txt
└── README.md

---

## 5. Methodology (Stages 1–11)

### Stage 1: Environment Setup
Conda environment `m5forecast` with Python 3.11, XGBoost, OR-Tools, Statsmodels, PostgreSQL drivers.

### Stage 2: Memory-Safe Data Loading
- The raw `sales_train_validation.csv` is ~450 MB (unsafe on 4 GB RAM).
- Read in **chunks of 5,000 rows**, filtered to the 500 selected series, concatenated.
- Saved subset: **1.89 MB** (500 rows × 1,919 columns).

### Stage 3: Data Preprocessing & Integration
- Melted wide → long: **956,500 rows**.
- Joined calendar (dates, weekdays, months, events, SNAP flags).
- Joined prices (store + item + week). **12% missing prices** handled by forward-fill then back-fill within each (store, item) series — never treated as zero.
- Downcast dtypes + category encoding → **98 MB RAM**.
- Saved as Parquet: **3.17 MB**.

### Stage 4: EDA & Demand Classification
- Demand profiled per series: mean, median, std, CV, zero-day %.
- Documented classification rules:
  - **Intermittent:** `zero_day_pct ≥ 0.70` → 218 series (43.6%)
  - **Variable:** `zero_day_pct < 0.70` and `CV ≥ 1.5` → 131 series (26.2%)
  - **Stable:** `zero_day_pct < 0.70` and `CV < 1.5` → 151 series (30.2%)
- Weekly seasonality: Friday–Sunday demand ~35% higher than Mon–Thu.
- Event effect: Cultural/Sporting events lift demand; National events slightly reduce it.

### Stage 5: Time-Series Feature Engineering (25 features)
- **Lags:** 1, 7, 14, 28, 56, 364 days (per series).
- **Rolling stats:** mean & std over 7 / 28 / 56 days — **shifted by 1 before rolling** to prevent leakage.
- **Calendar:** dayofweek, dayofmonth, is_weekend, month, year, has_event, state-matched SNAP.
- **Price:** sell_price, price_change_7d, price_ratio_vs_28d.
- **IDs:** series_code, store_code, item_code, cat_code.

### Stage 6: Chronological Split & Baselines

| Split | Days | Date Range | Rows |
|---|---|---|---|
| Train | d_1 → d_1857 | 2011-01-29 → 2016-02-28 | 928,500 |
| Val | d_1858 → d_1885 | 2016-02-29 → 2016-03-27 | 14,000 |
| Test | d_1886 → d_1913 | 2016-03-28 → 2016-04-24 | 14,000 |

Baselines: Naive (`lag_1`), Seasonal Naive (`lag_7`).

### Stage 7: XGBoost Demand Forecasting
- Global model across all 500 series (one model, shared patterns, ID features distinguish series).
- Config: 300 trees, learning rate 0.05, max depth 6, `tree_method='hist'` (RAM-safe).
- **Recursive 28-day forecasting:** future lags/rolling built from earlier *predictions*, never future actuals. Calendar and published prices are known in advance and used directly.
- Validation WAPE 0.875; Test WAPE **0.821** — consistent, no overfitting.

### Stage 8: Inventory Policy (Reorder-Point)
Per series:
- **Lead-time demand** = sum of forecast over first 7 days.
- **Safety stock** = `Z × σ_daily × √lead_time` (Z = 1.645 at 95% service level; σ from historical demand).
- **Reorder point** = lead-time demand + safety stock.
- **Target stock** = lead-time demand + review-period demand + safety stock.
- **Recommended order** = target − current inventory position (floored at 0).

### Stage 9: Constrained Optimization (OR-Tools)
- Decision vars: integer `order[i]` per series; continuous `shortfall[i]`.
- Objective: minimize holding cost + stockout penalty (3× unit cost) × shortfall.
- Constraints: budget ($10,000 binding), shortfall linearization.
- Solved OPTIMAL with SCIP: stocks 259/500 series, coverage 73.9%, shortfall 2,373 units — prioritizes stable products and starves intermittent ones (emerges from the math).

### Stage 10: Scenario & Sensitivity Analysis
14 scenarios across 4 axes — budget, lead time, minimum service level, stockout penalty. Plotted in `visualisations/stage10_scenarios.png`.

### Stage 11: PostgreSQL Integration
Database `m5_inventory` with 4 tables: `demand_profile`, `test_forecasts`, `optimized_inventory_policy`, `scenario_analysis`. Analytical SQL queries via SQLAlchemy (including a JOIN computing WAPE by demand class directly in SQL).

---

## 6. Results

### Forecasting Performance (Test Set, 28-day Recursive)

| Model | MAE | RMSE | WAPE |
|---|---|---|---|
| Naive | 1.2401 | 2.6086 | 0.9874 |
| Seasonal Naive | 1.2629 | 2.6262 | 1.0055 |
| **XGBoost Recursive** | **1.0311** | **1.9322** | **0.8210** |

XGBoost improves over Naive by **16.8% relative WAPE** and **25.9% relative RMSE**.

### Test WAPE by Demand Class

| Demand Class | Series | WAPE |
|---|---|---|
| Stable | 151 | 0.671 |
| Variable | 131 | 1.007 |
| Intermittent | 218 | 1.211 |

### Why Recursion Doesn't Blow Up
Feature importance is dominated by **rolling means** (`roll_mean_28` 44%, `roll_mean_56` 23%, `roll_mean_7` 9%) while `lag_1` is only 2%. The model relies on smoothed recent level, not "copy yesterday" — so feeding predictions back for 28 days causes only a modest WAPE increase (1-day val 0.831 → 28-day val 0.875).

### Inventory Optimization Findings
1. **Budget vs Coverage:** $6k → 57%, $10k → 74%, $14k → 92%, $16.7k → 100% coverage.
2. **Lead time is the dominant risk driver:** at fixed $10k budget, 3d → 21d lead time drops coverage from 93.1% to 57.0% and quadruples shortfall (444 → 7,461 units).
3. **Service-level trade-off:** 90% minimum service level is **infeasible under $10k**; requires ~$14k+.
4. **Stockout penalty trade-off:** at 5× penalty, stock spreads across 321 series (vs 259 at 3×) but total coverage slightly falls (73.0%) — more equitable, less volume-efficient.
5. **ROP vs Optimization:** the simple reorder-point policy stocks all 500 series ($7,669) with no cost logic; the optimization concentrates spend where expected stockout cost is highest.

---

## 7. Assumptions & Limitations

**Inventory assumptions (ILLUSTRATIVE — not Walmart operational data):**
- Lead time: 7 days (varied 3–21 in scenarios)
- Review period: 7 days
- Service level: 95% (Z = 1.645) for safety stock
- Annual holding rate: 20% of unit cost
- Unit cost: 60% of mean sell price
- Ordering cost: $5 per SKU (consolidated ordering)
- Stockout penalty: 3× unit cost (varied 1×–5×)
- Starting inventory position assumed equal to reorder point
- Baseline optimization budget: $10,000; full-coverage cost ≈ $16,722

**Safety-stock formula assumptions:** fixed (non-random) lead time; approximately normal, day-independent demand; σ from historical demand (not forecast uncertainty).

**Forecasting limitations:**
- Intermittent demand (WAPE 1.211) is inherently hard — zero-heavy series have unpredictable spike timing.
- Global model shared across all 500 series; no per-series models.
- MAPE is undefined/misleading with zero actuals — WAPE used instead.
- Feature importance is predictive association, not causal evidence.

---

## 8. How to Run

Follow these steps in order to reproduce the project from scratch:

### 8.1 Set Up the Python Environment
Open Anaconda Prompt and run:

    conda create -n m5forecast python=3.11 -y
    conda activate m5forecast
    conda install -c conda-forge numpy pandas matplotlib seaborn scikit-learn statsmodels jupyter notebook xgboost psycopg2 sqlalchemy -y
    pip install pyarrow ortools

### 8.2 Prepare the Raw Data
Download the M5 Forecasting dataset from Kaggle and place these files inside data/raw/:
- sales_train_validation.csv
- calendar.csv
- sell_prices.csv

Do not modify the raw files. All cleaned outputs go into data/processed/.

### 8.3 Set Up PostgreSQL
1. Install PostgreSQL locally (default port 5432).
2. Create/remember the password for the postgres user.
3. In main.ipynb, go to Stage 11 and set PG_PASS = "your_password" in the connection cell.
4. Ensure PostgreSQL is running before executing Stage 11.

### 8.4 Run the Notebook
1. Launch Jupyter:

       jupyter notebook

2. Open main.ipynb.
3. Select the m5forecast kernel.
4. Click Kernel -> Restart & Run All (Stages 1-11 run in order).

Note on 4 GB RAM: The notebook is designed to stay memory-safe by chunk-reading the raw 450 MB sales file, downcasting dtypes, using Parquet, and restricting XGBoost to tree_method='hist' with n_jobs=2. Do not load sales_train_validation.csv directly with pd.read_csv() on a 4 GB machine.

### 8.5 Expected Runtime
- Stage 2 (chunked subset extraction): ~1-2 minutes
- Stage 7 (XGBoost training + validation recursion + test recursion): ~7-10 minutes
- Stage 9-10 (OR-Tools scenarios): ~1-3 minutes
- Total end-to-end: roughly 12-15 minutes on a 4 GB laptop.

---

## 9. Deliverables / Outputs

| Deliverable | File / Location | Description |
|---|---|---|
| Raw M5 data | data/raw/ | Original Kaggle files (unmodified) |
| Selected series list | data/processed/selected_series.csv | The 500 chosen product-store IDs |
| Sales subset (wide) | data/processed/sales_subset_500.csv | 500 rows x 1,919 columns (1.89 MB) |
| Analytical dataset (long) | data/processed/analytical_dataset.parquet | 956,500 rows, clean dates/prices/calendar (3.17 MB) |
| Engineered features dataset | data/processed/features_dataset.parquet | 956,500 rows x 44 columns with 25 model features (12.76 MB) |
| Demand profiles & classes | data/processed/demand_profile.csv | 500 rows: mean/std/CV/zero-day%/demand_class |
| Baseline results | outputs/eval/baseline_results.csv | Naive & Seasonal Naive metrics on test |
| Validation comparison | outputs/eval/val_model_comparison.csv | Naive / Snaive / XGB 1-day / XGB recursive |
| Test comparison | outputs/eval/test_model_comparison.csv | Final official metrics on holdout |
| Feature importance | outputs/eval/feature_importance.csv | Ranked contribution of all 25 features |
| Baseline predictions | outputs/forecasts/baseline_predictions.parquet | val+test baseline predictions |
| Validation recursive forecasts | outputs/forecasts/val_recursive_predictions.parquet | 14,000 rows |
| Test recursive forecasts | outputs/forecasts/test_recursive_predictions.parquet | 14,000 rows (28 days x 500 series) |
| Reorder-point policy | outputs/inventory/reorder_point_policy.csv | Safety stock, ROP, target stock, order qty |
| Optimized policy | outputs/inventory/optimized_policy.csv | OR-Tools replenishment decision per series |
| Optimization summary | outputs/inventory/optimization_summary.csv | KPI summary - ROP vs optimized |
| Scenario analysis | outputs/inventory/scenario_analysis.csv | 15 scenarios across 4 axes |
| Scenario visualization | visualisations/stage10_scenarios.png | 4-panel sensitivity analysis figure |
| PostgreSQL database | m5_inventory (local server) | 4 tables: demand_profile, test_forecasts, optimized_inventory_policy, scenario_analysis |

---

## 10. Reproducibility & Documentation Notes

- No information leakage: Subset chosen by ID order only; features use shifted lags/rolling stats; splits are strictly chronological; test set touched only at final evaluation.
- Documented rules: Demand classification thresholds and WAPE formula are explicitly defined in code and README.
- Illustrative assumptions: All inventory cost/lead-time/service-level parameters are project scenario inputs, not real Walmart operational data.
- Package versions should be recorded via pip freeze > requirements.txt for exact reproduction.