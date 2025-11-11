
# Afrimash Customer Intelligence — Streamlit Demo

This Streamlit dashboard delivers:
- Real-time overview of sales & customers
- RFM-based customer segmentation (with KMeans)
- Churn prediction and cohort retention analysis
- Personalized product recommendations (item co-occurrence)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

By default it will try to load:
```
/mnt/data/merged_transaction_rfm_data_clean_final_final.csv
```
You can also upload a new merged CSV in the app sidebar once data is updated.

### Expected Columns
- **Customer_ID**, **Order #**, **Date**, **Product(s)**, **Items sold**, **Revenue**, **Net_Sales**, **Status**
- **Frequency**, **Monetary**, **Avg_Order_Value**, **Customer_Lifetime_Days**, **Purchase_Rate**, **Customer_Type**, **Attribution**, **Total_Items_Sold**

If your columns differ, use the JSON column mapper in the Overview tab to remap.

### Notes
- Churn label uses a user-defined inactivity threshold (default 90 days).
- Recommendations use simple item co-occurrence. If a user has no history, it falls back to overall popular items.
- Cohort analysis computes first purchase month and tracks monthly returning customers.

## Roadmap (Productionizing)
- Move feature engineering to a dbt project on a warehouse (BigQuery/Postgres).
- Create APIs (FastAPI) for segment/churn/recommender services.
- Schedule batch retraining (GitHub Actions, cron) and add data/model drift monitors (evidently).
- Add auth & RBAC for the dashboard.
