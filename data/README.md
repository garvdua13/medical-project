# Data Guide

## Files

| Path | Description |
|:--|:--|
| `raw/medical_inventory.csv` | Recovered raw transaction dataset from the original project notebook output |
| `processed/medical_inventory_clean.csv` | Cleaned transaction-level dataset with anonymized patient keys and engineered fields |
| `processed/daily_demand.csv` | Daily demand aggregate used for forecasting |
| `processed/monthly_demand.csv` | Monthly demand aggregate used for dashboarding |
| `processed/inventory_policy.csv` | ABC class, reorder point, safety stock, EOQ, and stockout-risk recommendations by medicine |
| `processed/demand_forecast.csv` | 30-day demand forecast generated from the selected validation model |

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/build_project_artifacts.py
```

## Dataset Snapshot

| Metric | Value |
|:--|:--|
| Raw rows | 14,218 |
| Clean rows | 14,192 |
| Date range | 2022-01-01 to 2022-12-31 |
| Active days | 365 |
| Medicines | 752 |
| Departments | 3 |
| Total revenue | $3.32M |
| Net quantity | 27,558 |

Patient identifiers are anonymized in the processed dataset as `Patient_Key`.
