# Data Card

## Source

GlobalCommerceIQ uses the Kaggle **Global E-Commerce Dataset (+1M Records, 2024–2026)**. The downloaded CSV contains 1,000,123 rows and 62 columns. It is synthetic and does not represent a real company or real customers.

The raw CSV is intentionally excluded from Git and from the deployed application. Reproduction expects a local path supplied to `scripts/run_pipeline.py`.

## Intended use

The dataset supports portfolio demonstrations of data auditing, exploratory analysis, chronological evaluation, forecasting, anomaly detection, recommendation generation, and compact web deployment.

It must not be used for real credit, fraud, employment, pricing, or customer-treatment decisions.

## Known limitations

- Customer IDs and product IDs are almost unique, limiting meaningful longitudinal modeling.
- `fraud_risk_score` is a synthetic risk score, not an observed fraud outcome.
- Revenue, cost, profit, discount, and margin fields contain arithmetic relationships; downstream fields are excluded from predictive inputs where they would leak outcomes.
- Customer names are synthetic and are excluded from modeling and deployment.
- Model metrics measure consistency within the generator, not real-world business validity.

The generated `reports/data_audit.json` and `reports/quality_report.json` provide the full machine-readable audit.

