# Medical Inventory Optimization And Forecasting

![Python](https://img.shields.io/badge/Python-Analytics-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Forecasting](https://img.shields.io/badge/Demand-Forecasting-0F766E?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Placement%20Ready-2E7D32?style=for-the-badge)

End-to-end data analytics project that forecasts medical demand and converts the forecast into inventory decisions such as ABC classification, safety stock, reorder point, EOQ, and stockout-risk prioritization.

## Resume-ready Summary

Built a medical inventory decision-support system using **Python, pandas, NumPy, Plotly, and Streamlit**. The project analyzes **14,192 transactions** across **752 medicines**, validates demand data, compares forecasting models with chronological holdout testing, and recommends reorder actions to reduce medicine shortages.

## Business Problem

Hospitals and pharmacies lose revenue and patient trust when essential medicines are unavailable. The objective is to forecast demand, identify high-risk medicines, and recommend replenishment actions before stockouts happen.

## Key Results

| Metric | Result |
|:--|:--|
| Clean transactions | 14,192 |
| Date range | 2022-01-01 to 2022-12-31 |
| Medicines analyzed | 752 |
| Categories | 22 |
| Total revenue | $3.32M |
| Gross profit | $1.55M |
| Best forecast model | Linear lag regression |
| Validation WAPE | 40.2% |
| Top medicine | HUMAN ALBUMIN 25% INJ |
| Top category | ANTI-INFECTIVES |
| High-risk medicines | 263 |

## Streamlit App

### Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_project_artifacts.py
streamlit run streamlit_app.py
```

Open the local app at `http://localhost:8501`.

For Streamlit Cloud, set the main file path to:

```text
streamlit_app.py
```

## Project Structure

```text
.
├── app.py
├── streamlit_app.py
├── data/
│   ├── raw/medical_inventory.csv
│   └── processed/
├── docs/
├── notebooks/
│   └── medical_inventory_analysis.ipynb
├── reports/
├── scripts/
│   └── build_project_artifacts.py
├── INSIGHTS.md
├── PROJECT_ANALYSIS.md
├── requirements.txt
└── README.md
```

## Dashboard Pages

| Page | What It Shows |
|:--|:--|
| Executive Overview | KPIs, revenue trend, demand trend, category mix |
| Demand Forecast | Forecast validation, 30-day forecast, model metrics |
| Inventory Policy | ABC class, safety stock, reorder point, EOQ, risk level |
| Medicine Analysis | Top medicines, categories, departments, return analysis |
| Data Quality | Missing values, duplicates, anonymization, reproducibility |
| Recommendations | Actions for reducing stockouts and improving replenishment |

## Forecasting

The original notebook trained and tested on the same records. This version uses chronological validation and compares multiple simple, explainable models:

| Model | MAE | RMSE | WAPE | Validation Days |
| :-- | :-- | :-- | :-- | :-- |
| Linear lag regression | 33.12 | 49.57 | 40.2% | 60 |
| Moving average 28-day | 33.37 | 48.31 | 40.5% | 60 |
| Moving average 7-day | 36.31 | 51.71 | 44.0% | 60 |
| Naive previous day | 46.42 | 64.73 | 56.3% | 60 |
| Seasonal naive 7-day | 48.50 | 69.34 | 58.8% | 60 |

## Inventory Optimization

The project calculates:

- ABC classification
- Average daily demand
- Safety stock
- Lead-time demand
- Reorder point
- Economic order quantity
- Coverage days
- Stockout-risk level
- Recommended order quantity

## Documentation

- [Business insights](INSIGHTS.md)
- [Project analysis](PROJECT_ANALYSIS.md)
- [Forecasting methodology](docs/forecasting-methodology.md)
- [Inventory policy](docs/inventory-policy.md)
- [Streamlit app guide](docs/streamlit-app.md)
- [Case study](reports/case-study.md)
- [Data quality report](reports/data-quality-report.md)

## Limitations

- Actual stock-on-hand is not present, so current stock coverage is estimated.
- Supplier lead time is assumed at 14 days.
- Patient identifiers are anonymized for privacy.
- The dataset covers one calendar year; more history would improve seasonality modeling.

## Future Work

- Add real stock-on-hand and purchase-order data.
- Add supplier lead times by medicine/vendor.
- Add service-level targets by ABC class.
- Automate weekly forecast refresh.
- Deploy the Streamlit app publicly.
