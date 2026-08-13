# GlobalCommerceIQ

GlobalCommerceIQ is an AI e-commerce decision copilot that turns **1,000,123 international orders** into explainable forecasts, risk signals, and prioritized actions.

**Live application:** [global-commerce-iq.vercel.app](https://global-commerce-iq.vercel.app)

It is designed in the spirit of decision products such as HarvestIQ and FormShift AI: the goal is not another passive dashboard, but a compact intelligence layer that tells an operator what deserves attention and why.

## Product capabilities

- Profit-leakage detection across countries, categories, products, and campaigns
- Weekly demand forecasting by country and category
- Leakage-safe customer inactivity benchmark with an explicit data limitation
- Fulfillment, returns, discount, and synthetic fraud-risk signals
- Evidence-backed recommendation queue with estimated exposure
- Deterministic business copilot for common executive questions
- Dependency-light Vercel application using compact precomputed artifacts

## Pipeline

```text
410 MB local CSV → chunked audit → quality and leakage review
→ EDA and outlier analysis → chronological model splits
→ inactivity benchmark + weekly demand forecast
→ anomaly and recommendation engine → compact JSON artifact
→ Python API + responsive decision interface → Vercel
```

## Run the full project

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\run_pipeline.py --data "C:\path\to\ecommerce_dataset_+1m.csv"
pytest -q
python scripts\serve.py
```

Open `http://127.0.0.1:8765`.

## Repository layout

```text
src/globalcommerceiq/  audit, EDA, features, ML, recommendations
scripts/               pipeline and local production server
reports/               audit, EDA, recommendations, and figures
models/                tracked metrics; heavy local models are ignored
vercel/api/            dependency-free API and compact data artifact
vercel/public/         responsive decision-copilot interface
tests/                 pipeline, recommendation, copilot, and API checks
```

## Responsible use

The source data is synthetic. GlobalCommerceIQ demonstrates a rigorous data-science and deployment workflow; it is not validated for real customer treatment, fraud blocking, inventory purchasing, or financial decisions. See [DATA_CARD.md](DATA_CARD.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Model context

The active development model context for this build is **Sol**.

## License

MIT
