# Evocabank Customer Segmentation

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-KMeans-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Portfolio%20Project-green)

End-to-end customer segmentation system built for the Evocabank
Junior Data Scientist technical assessment. Segments 5,000 banking
clients into four behavioral archetypes using K-Means clustering
to support targeted marketing and credit risk strategy.

## Business Context
Evocabank needed a data-driven way to understand its client base
beyond basic demographics. This project delivers four actionable
customer segments derived from behavioral signals across three
product pillars — loans, deposits, and card transactions.

## Segments Identified

| # | Segment | Size | Key Characteristic |
|---|---------|------|--------------------|
| 0 | 💳 Active Daily Borrowers | 765 | High transactions, loan-only, no deposits |
| 1 | 💤 Dormant Debt Servicers | 1,060 | Inactive ~4 years, high churn risk |
| 2 | 🏦 Conservative High-Value Savers | 1,647 | Deposits only, high-value transactions |
| 3 | 👑 High-Net-Worth Holistic VIPs | 1,528 | All 3 products, highest salary and balances |

## Methodology
- **Data Cleaning:** Deduplication, grouped median imputation by
  education level, 99th percentile outlier filtering, amortization
  formula reconstruction of missing loan payments
- **Statistical Validation:** One-way ANOVA, Chi-Square, Welch's T-Test
- **Feature Engineering:** RFM-style behavioral features, product
  breadth (0-3), account tenure, recency with penalty imputation
- **Preprocessing:** Log-transform on monetary columns + RobustScaler
- **Clustering:** K-Means (k=4), justified over DBSCAN and hierarchical
- **Validation:** Elbow method + Silhouette score (0.34)
- **Dashboard:** Streamlit + Plotly with Executive Summary,
  Client Lookup, and Segment Migration tabs

## Production Design
This project was built on a single historical dataset. However,
the pipeline is designed for real-world reuse:
- Trained model and scaler are serialized to `models/`
- `src/run_segmentation.py` scores any new dataset without retraining
- Migration tracker compares segment assignments across periods,
  producing transition matrices and movers lists
- In production this script would run monthly, with results
  feeding the dashboard's Migration tab automatically

## Project Structure
```
evocabank-segmentation/
├── data/                    # Raw parquet files (gitignored)
├── models/                  # Saved KMeans model + scaler + metadata
├── notebooks/
│   └── analysis.ipynb       # Full analysis: EDA, clustering, profiling
├── src/
│   └── run_segmentation.py  # Reusable inference + migration script
├── dashboard/
│   └── app.py               # Streamlit dashboard
├── outputs/                 # Generated CSVs (gitignored)
├── requirements.txt
└── .gitignore
```

## How to Run

**Full analysis notebook:**
```bash
jupyter notebook notebooks/analysis.ipynb
```

**Streamlit dashboard:**
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

**Score new customer data:**
```bash
python src/run_segmentation.py \
    --new_data data/new_customers.csv \
    --output_dir outputs/ \
    --period_label 2024-Q2
```

**Score with migration tracking:**
```bash
python src/run_segmentation.py \
    --new_data data/new_customers.csv \
    --previous_segments outputs/segments_2024-Q1.csv \
    --output_dir outputs/ \
    --period_label 2024-Q2
```

## Tech Stack
- Python 3.8+
- pandas, numpy, scikit-learn, scipy
- matplotlib, seaborn, plotly
- Streamlit
- joblib

## Note on Data
Raw data files are gitignored as they contain synthetic but
realistic banking records. The trained model artifacts in
`models/` are included so the inference pipeline can be
demonstrated without rerunning the full notebook.

<img width="1440" height="820" alt="Screenshot 2026-06-04 at 3 23 34 PM" src="https://github.com/user-attachments/assets/563918df-2457-4782-8d42-7a9fa61a6488" />
<img width="1440" height="819" alt="Screenshot 2026-06-04 at 3 23 54 PM" src="https://github.com/user-attachments/assets/a4c7bcaa-20db-4ded-b3cf-927dcbf5bf72" />
<img width="1440" height="819" alt="Screenshot 2026-06-04 at 3 24 13 PM" src="https://github.com/user-attachments/assets/c73a901e-21c1-40bb-bfab-0f1b0f60f1e2" />
<img width="1440" height="819" alt="Screenshot 2026-06-04 at 3 24 36 PM" src="https://github.com/user-attachments/assets/d273276b-38a8-4456-9a7d-48077865c9d0" />



