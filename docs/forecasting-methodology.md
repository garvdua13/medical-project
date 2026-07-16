# Forecasting Methodology

## Target

The forecasting target is daily net medicine demand:

```text
Net Quantity = Quantity - ReturnQuantity
```

## Validation

Models are evaluated with a chronological holdout window. This avoids the original notebook issue where train and test sets were identical.

## Models Compared

| Model | Description |
|:--|:--|
| Naive previous day | Uses yesterday's demand as today's forecast |
| Seasonal naive 7-day | Uses demand from the same weekday last week |
| Moving average 7-day | Uses trailing 7-day average demand |
| Moving average 28-day | Uses trailing 28-day average demand |
| Linear lag regression | Uses lag, rolling, weekday, and month features with a NumPy least-squares model |

## Model Results

| Model | MAE | RMSE | WAPE | Validation Days |
| :-- | :-- | :-- | :-- | :-- |
| Linear lag regression | 33.12 | 49.57 | 40.2% | 60 |
| Moving average 28-day | 33.37 | 48.31 | 40.5% | 60 |
| Moving average 7-day | 36.31 | 51.71 | 44.0% | 60 |
| Naive previous day | 46.42 | 64.73 | 56.3% | 60 |
| Seasonal naive 7-day | 48.50 | 69.34 | 58.8% | 60 |

## Selected Model

The selected model is **Linear lag regression** because it has the lowest validation WAPE, with RMSE used as a secondary check.
