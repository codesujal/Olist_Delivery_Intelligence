# Olist Delivery Intelligence

End-to-end logistics risk engine built on the Kaggle Olist Brazilian E-Commerce dataset using PostgreSQL, Python (`scikit-learn`, `lightgbm`), and Streamlit.

## Architecture

1. **PostgreSQL Schema & Ingestion (`sql/01_schema.sql`, `src/load_to_postgres.py`)**
   - Normalized 9-table schema with foreign keys, constraints, and analytical indexes.
   - Bulk CSV streaming via `COPY FROM STDIN` (`1,000,163` geolocation rows, `99,441` orders).
2. **SQL Data Audit & KPI Layer (`sql/02_cleaning_audit.sql`, `sql/03_business_kpis.sql`)**
   - Audited timestamp anomalies, missing categories, and duplicate reviews.
   - Created `vw_clean_delivered_orders` (`96,456` clean delivered orders, `8.11%` late rate).
3. **Point-in-Time Feature Engineering (`src/features.py`)**
   - Checkout-time features only (no post-purchase leakage): promised window, Haversine distance, freight ratio, package volume/weight, and calendar features.
4. **Temporal Modeling & Calibration (`src/train.py`, `src/evaluate.py`)**
   - Strict chronological split: Train (`2016-09 → 2018-04`, `9.02%` late), Val (`2018-04 → 2018-06`, `5.38%` late), Test (`2018-06 → 2018-08`, `6.60%` late).
   - Ablation showed monotonic history counts and raw `purchase_month` caused temporal overfitting under base-rate shift; Platt-calibrated Logistic Regression generalized best.
5. **Interactive Risk Engine (`app/app.py`)**
   - Streamlit interface for simulating checkout-time late delivery probability and viewing holdout evaluation curves.

## Chronological Holdout Results

| Model | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: |
| Dummy (Prior) | 0.5000 | 0.0660 | 0.0622 |
| **Logistic Regression (Base, Platt-Calibrated)** | **0.6749** | **0.1223** | **0.0640** |
| Logistic Regression (+Hist) | 0.6524 | 0.1147 | 0.0618 |
| LightGBM (Base) | 0.5483 | 0.0754 | 0.0683 |
| LightGBM (+Hist) | 0.4837 | 0.0654 | 0.0644 |

- **Cost Assumptions:** False Positive `R$ 15` (proactive alert/coupon) vs. False Negative `R$ 120` (missed delay/churn impact).
- **Peak Holdout Net Savings:** `R$ 5,010.00` at threshold `0.32`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Configure .env with PG_HOST, PG_PORT, PG_DB, PG_USER, PG_PASSWORD
# 2. Place Olist CSVs in data/raw/
python src/load_to_postgres.py
psql -h localhost -U postgres -d olist_db -f sql/02_cleaning_audit.sql
psql -h localhost -U postgres -d olist_db -f sql/03_business_kpis.sql

# 3. Feature engineering, training, evaluation, and app
python src/features.py
python src/train.py
python src/evaluate.py
streamlit run app/app.py
```

## BI Dashboard & Key Findings (`bi/`)

Built a 4-page Power BI executive report (`bi/olist_dashboard.pbix`, exported as `bi/olist_bi_report_2.pdf`) powered by pre-aggregated PostgreSQL views (`sql/04_bi_exports.sql`):

- **Overall Delivery Performance (Order-Weighted):** `96,456` clean delivered orders, `12.56` average delivery days, `8.11%` late delivery rate, and `4.15` average review score across routes.
- **Temporal Delay Spikes:** Late-delivery rates spiked sharply in **November 2017 (~14%)** and **February–March 2018 (>21%)** before dropping in mid-2018—explaining the base-rate shift observed across the chronological ML split (`9.02%` Train → `5.38%` Val → `6.60%` Test).
- **Highest-Risk Routes (≥50 orders):**
  - `SP -> AL`: **26.17%** late (`256` orders, `25.03` avg days vs. `31.74` est.)
  - `MA -> SP`: **25.03%** late
  - `RJ -> CE`: **22.22%** late (`54` orders, `24.92` avg days vs. `29.99` est.)
  - `SP -> MA`: **21.34%** late (`492` orders, `22.07` avg days vs. `30.08` est.)
- **Highest-Delay Categories (≥50 orders):** Led by `audio`, `fashion_underwear_beach`, `home_confort`, and `books_technical` (note: raw Olist category strings retain minor typos such as `home_confort` and `costruction_tools_*`).