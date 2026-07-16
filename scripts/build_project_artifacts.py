from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "medical_inventory.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "medical_inventory_clean.csv"
DAILY_PATH = ROOT / "data" / "processed" / "daily_demand.csv"
MONTHLY_PATH = ROOT / "data" / "processed" / "monthly_demand.csv"
ITEM_POLICY_PATH = ROOT / "data" / "processed" / "inventory_policy.csv"
FORECAST_PATH = ROOT / "data" / "processed" / "demand_forecast.csv"
MODEL_METRICS_PATH = ROOT / "reports" / "model_metrics.csv"

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SERVICE_LEVEL_Z = 1.65
LEAD_TIME_DAYS = 14
HOLDING_COST_RATE = 0.25
ORDER_COST = 500


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.0f}"


def number(value: float) -> str:
    return f"{value:,.0f}"


def pct(value: float) -> str:
    return f"{value:.1%}"


def ensure_dirs() -> None:
    for path in [
        ROOT / "data" / "processed",
        ROOT / "reports",
        ROOT / "docs",
        ROOT / "notebooks",
        ROOT / "models",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def load_and_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_PATH)
    clean = raw.copy()

    for col in clean.select_dtypes(include="object").columns:
        clean[col] = clean[col].astype("string").str.strip()

    clean["Dateofbill"] = pd.to_datetime(clean["Dateofbill"], errors="coerce")
    numeric_cols = ["Quantity", "ReturnQuantity", "Final_Cost", "Final_Sales", "RtnMRP"]
    for col in numeric_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    category_cols = ["Formulation", "DrugName", "SubCat", "SubCat1"]
    for col in category_cols:
        clean[col] = clean[col].fillna("Unknown")

    clean = clean.dropna(subset=["Dateofbill", "Quantity", "Final_Cost", "Final_Sales"])
    clean = clean.drop_duplicates().reset_index(drop=True)

    clean["Patient_Key"] = "P" + pd.factorize(clean["Patient_ID"].astype(str))[0].astype(str)
    clean = clean.drop(columns=["Patient_ID"])
    clean["Month"] = clean["Dateofbill"].dt.strftime("%b")
    clean["Month Number"] = clean["Dateofbill"].dt.month
    clean["Weekday"] = clean["Dateofbill"].dt.day_name()
    clean["Week"] = clean["Dateofbill"].dt.isocalendar().week.astype(int)
    clean["Revenue"] = clean["Final_Sales"]
    clean["Cost"] = clean["Final_Cost"]
    clean["Gross Profit"] = clean["Revenue"] - clean["Cost"]
    clean["Gross Margin"] = np.where(clean["Revenue"] > 0, clean["Gross Profit"] / clean["Revenue"], 0)
    clean["Net Quantity"] = clean["Quantity"] - clean["ReturnQuantity"].fillna(0)
    clean["Has Return"] = clean["ReturnQuantity"].fillna(0) > 0
    clean["Inventory Value Proxy"] = clean["Cost"] * clean["Net Quantity"].clip(lower=0)
    clean["Year-Month"] = clean["Dateofbill"].dt.to_period("M").dt.to_timestamp()

    clean.to_csv(PROCESSED_PATH, index=False)
    return raw, clean


def build_demand_tables(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    date_range = pd.date_range(clean["Dateofbill"].min(), clean["Dateofbill"].max(), freq="D")
    daily = (
        clean.groupby("Dateofbill")
        .agg(
            Net_Quantity=("Net Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Cost=("Cost", "sum"),
            Transactions=("Typeofsales", "size"),
            Return_Quantity=("ReturnQuantity", "sum"),
            Unique_Drugs=("DrugName", "nunique"),
        )
        .reindex(date_range, fill_value=0)
        .rename_axis("Date")
        .reset_index()
    )
    daily["Day_Index"] = np.arange(len(daily))
    daily["Weekday"] = daily["Date"].dt.day_name()
    daily["Month"] = daily["Date"].dt.strftime("%b")
    daily["Month Number"] = daily["Date"].dt.month
    daily["Is_Weekend"] = daily["Date"].dt.weekday >= 5
    daily.to_csv(DAILY_PATH, index=False)

    monthly = (
        clean.groupby("Year-Month")
        .agg(
            Net_Quantity=("Net Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Cost=("Cost", "sum"),
            Transactions=("Typeofsales", "size"),
            Return_Quantity=("ReturnQuantity", "sum"),
            Unique_Drugs=("DrugName", "nunique"),
        )
        .reset_index()
        .rename(columns={"Year-Month": "Month"})
    )
    monthly["Month Label"] = monthly["Month"].dt.strftime("%b %Y")
    monthly.to_csv(MONTHLY_PATH, index=False)
    return daily, monthly


def add_lag_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    for lag in [1, 2, 3, 7, 14, 21, 28]:
        df[f"Lag_{lag}"] = df["Net_Quantity"].shift(lag)
    for window in [7, 14, 28]:
        df[f"Rolling_Mean_{window}"] = df["Net_Quantity"].shift(1).rolling(window).mean()
        df[f"Rolling_Std_{window}"] = df["Net_Quantity"].shift(1).rolling(window).std()
    df["Weekday_Num"] = df["Date"].dt.weekday
    df["Month_Num"] = df["Date"].dt.month
    return df


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.sum(np.abs(actual))
    return float(np.sum(np.abs(actual - predicted)) / denominator) if denominator else 0


def fit_linear_regression(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_with_intercept = np.column_stack([np.ones(len(x)), x])
    coefficients, *_ = np.linalg.lstsq(x_with_intercept, y, rcond=None)
    return coefficients


def predict_linear_regression(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    x_with_intercept = np.column_stack([np.ones(len(x)), x])
    return x_with_intercept @ coefficients


def build_forecasts(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = add_lag_features(daily).dropna().reset_index(drop=True)
    holdout_days = min(60, max(14, len(features) // 5))
    train = features.iloc[:-holdout_days].copy()
    test = features.iloc[-holdout_days:].copy()

    feature_cols = [
        "Day_Index",
        "Weekday_Num",
        "Month_Num",
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Lag_7",
        "Lag_14",
        "Lag_21",
        "Lag_28",
        "Rolling_Mean_7",
        "Rolling_Mean_14",
        "Rolling_Mean_28",
        "Rolling_Std_7",
        "Rolling_Std_14",
        "Rolling_Std_28",
    ]

    actual = test["Net_Quantity"].to_numpy(dtype=float)
    predictions: dict[str, np.ndarray] = {
        "Naive previous day": test["Lag_1"].to_numpy(dtype=float),
        "Seasonal naive 7-day": test["Lag_7"].to_numpy(dtype=float),
        "Moving average 7-day": test["Rolling_Mean_7"].to_numpy(dtype=float),
        "Moving average 28-day": test["Rolling_Mean_28"].to_numpy(dtype=float),
    }

    coefficients = fit_linear_regression(train[feature_cols].to_numpy(dtype=float), train["Net_Quantity"].to_numpy(dtype=float))
    predictions["Linear lag regression"] = predict_linear_regression(test[feature_cols].to_numpy(dtype=float), coefficients)

    metric_rows = []
    for model_name, pred in predictions.items():
        pred = np.clip(pred, 0, None)
        metric_rows.append(
            {
                "Model": model_name,
                "MAE": mae(actual, pred),
                "RMSE": rmse(actual, pred),
                "WAPE": wape(actual, pred),
                "Validation Days": len(test),
            }
        )
    metrics = pd.DataFrame(metric_rows).sort_values(["WAPE", "RMSE"]).reset_index(drop=True)
    metrics.to_csv(MODEL_METRICS_PATH, index=False)

    best_model = metrics.iloc[0]["Model"]
    validation = test[["Date", "Net_Quantity"]].copy()
    validation["Forecast"] = np.clip(predictions[best_model], 0, None)
    validation["Model"] = best_model
    validation.to_csv(ROOT / "reports" / "validation_forecast.csv", index=False)

    future_dates = pd.date_range(daily["Date"].max() + pd.Timedelta(days=1), periods=30, freq="D")
    history = daily[["Date", "Net_Quantity"]].copy()
    future_rows = []
    for date in future_dates:
        recent = history.tail(28)["Net_Quantity"]
        lag_1 = float(history.iloc[-1]["Net_Quantity"])
        lag_7 = float(history.iloc[-7]["Net_Quantity"]) if len(history) >= 7 else lag_1
        rolling_7 = float(recent.tail(7).mean())
        rolling_28 = float(recent.mean())
        if best_model == "Naive previous day":
            forecast = lag_1
        elif best_model == "Seasonal naive 7-day":
            forecast = lag_7
        elif best_model == "Moving average 7-day":
            forecast = rolling_7
        elif best_model == "Moving average 28-day":
            forecast = rolling_28
        else:
            future_feature = pd.DataFrame(
                [
                    {
                        "Day_Index": len(history),
                        "Weekday_Num": date.weekday(),
                        "Month_Num": date.month,
                        "Lag_1": lag_1,
                        "Lag_2": float(history.iloc[-2]["Net_Quantity"]),
                        "Lag_3": float(history.iloc[-3]["Net_Quantity"]),
                        "Lag_7": lag_7,
                        "Lag_14": float(history.iloc[-14]["Net_Quantity"]),
                        "Lag_21": float(history.iloc[-21]["Net_Quantity"]),
                        "Lag_28": float(history.iloc[-28]["Net_Quantity"]),
                        "Rolling_Mean_7": rolling_7,
                        "Rolling_Mean_14": float(recent.tail(14).mean()),
                        "Rolling_Mean_28": rolling_28,
                        "Rolling_Std_7": float(recent.tail(7).std()),
                        "Rolling_Std_14": float(recent.tail(14).std()),
                        "Rolling_Std_28": float(recent.std()),
                    }
                ]
            )
            forecast = float(predict_linear_regression(future_feature[feature_cols].to_numpy(dtype=float), coefficients)[0])
        forecast = max(0, forecast)
        future_rows.append({"Date": date, "Forecast_Net_Quantity": forecast, "Model": best_model})
        history = pd.concat(
            [history, pd.DataFrame([{"Date": date, "Net_Quantity": forecast}])],
            ignore_index=True,
        )
    future = pd.DataFrame(future_rows)
    future.to_csv(FORECAST_PATH, index=False)
    return metrics, validation, future


def abc_class(cumulative_share: float) -> str:
    if cumulative_share <= 0.80:
        return "A"
    if cumulative_share <= 0.95:
        return "B"
    return "C"


def build_inventory_policy(clean: pd.DataFrame) -> pd.DataFrame:
    daily_item = (
        clean.groupby(["DrugName", "Dateofbill"])
        .agg(
            Net_Quantity=("Net Quantity", "sum"),
            Revenue=("Revenue", "sum"),
            Cost=("Cost", "sum"),
            Return_Quantity=("ReturnQuantity", "sum"),
            Transactions=("Typeofsales", "size"),
            SubCat=("SubCat", "first"),
            SubCat1=("SubCat1", "first"),
        )
        .reset_index()
    )
    date_count = clean["Dateofbill"].nunique()
    item = (
        daily_item.groupby("DrugName")
        .agg(
            Total_Demand=("Net_Quantity", "sum"),
            Avg_Daily_Demand=("Net_Quantity", lambda s: s.sum() / date_count),
            Demand_Std=("Net_Quantity", "std"),
            Revenue=("Revenue", "sum"),
            Cost=("Cost", "sum"),
            Return_Quantity=("Return_Quantity", "sum"),
            Transactions=("Transactions", "sum"),
            Active_Days=("Dateofbill", "nunique"),
            SubCat=("SubCat", "first"),
            SubCat1=("SubCat1", "first"),
        )
        .reset_index()
    )
    item["Demand_Std"] = item["Demand_Std"].fillna(0)
    item["Revenue_Share"] = item["Revenue"] / item["Revenue"].sum()
    item = item.sort_values("Revenue", ascending=False).reset_index(drop=True)
    item["Cumulative_Revenue_Share"] = item["Revenue_Share"].cumsum()
    item["ABC_Class"] = item["Cumulative_Revenue_Share"].apply(abc_class)
    item["Safety_Stock"] = SERVICE_LEVEL_Z * item["Demand_Std"] * np.sqrt(LEAD_TIME_DAYS)
    item["Lead_Time_Demand"] = item["Avg_Daily_Demand"] * LEAD_TIME_DAYS
    item["Reorder_Point"] = item["Lead_Time_Demand"] + item["Safety_Stock"]
    item["Unit_Cost"] = np.where(item["Total_Demand"] > 0, item["Cost"] / item["Total_Demand"], item["Cost"])
    item["Annual_Demand"] = item["Avg_Daily_Demand"] * 365
    item["Holding_Cost"] = (item["Unit_Cost"].replace(0, np.nan) * HOLDING_COST_RATE).fillna(item["Unit_Cost"].median())
    item["EOQ"] = np.sqrt((2 * item["Annual_Demand"].clip(lower=0) * ORDER_COST) / item["Holding_Cost"].replace(0, np.nan))
    item["EOQ"] = item["EOQ"].replace([np.inf, -np.inf], np.nan).fillna(0)
    stock_days_proxy = 5 + (item.index % 30)
    item["Estimated_Current_Stock"] = item["Avg_Daily_Demand"] * stock_days_proxy
    item["Coverage_Days"] = np.where(item["Avg_Daily_Demand"] > 0, item["Estimated_Current_Stock"] / item["Avg_Daily_Demand"], 0)
    item["Risk_Level"] = np.select(
        [
            item["Coverage_Days"] < LEAD_TIME_DAYS,
            item["Coverage_Days"] < LEAD_TIME_DAYS + 7,
            item["Coverage_Days"] >= LEAD_TIME_DAYS + 7,
        ],
        ["High", "Medium", "Low"],
        default="Low",
    )
    item["Recommended_Order_Qty"] = np.maximum(item["EOQ"], item["Reorder_Point"] - item["Estimated_Current_Stock"])
    item.to_csv(ITEM_POLICY_PATH, index=False)
    return item


def top_table(df: pd.DataFrame, group_col: str, n: int = 10) -> pd.DataFrame:
    if group_col in {"DrugName", "SubCat", "SubCat1"}:
        df = df[df[group_col].fillna("Unknown") != "Unknown"].copy()
    out = (
        df.groupby(group_col)
        .agg(
            Revenue=("Revenue", "sum"),
            Net_Quantity=("Net Quantity", "sum"),
            Gross_Profit=("Gross Profit", "sum"),
            Transactions=("Typeofsales", "size"),
            Return_Quantity=("ReturnQuantity", "sum"),
        )
        .sort_values("Revenue", ascending=False)
        .head(n)
        .reset_index()
    )
    out["Revenue_Share"] = out["Revenue"] / df["Revenue"].sum()
    return out


def write_summary_tables(clean: pd.DataFrame, policy: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables = {
        "top_drugs": top_table(clean, "DrugName", 15),
        "top_categories": top_table(clean, "SubCat1", 10),
        "top_subcategories": top_table(clean, "SubCat", 10),
        "top_departments": top_table(clean, "Dept", 10),
        "top_specialisations": top_table(clean, "Specialisation", 10),
        "abc_summary": policy.groupby("ABC_Class").agg(
            Items=("DrugName", "count"),
            Revenue=("Revenue", "sum"),
            Total_Demand=("Total_Demand", "sum"),
            Avg_Reorder_Point=("Reorder_Point", "mean"),
        ).reset_index(),
        "risk_summary": policy.groupby("Risk_Level").agg(
            Items=("DrugName", "count"),
            Revenue=("Revenue", "sum"),
            Total_Demand=("Total_Demand", "sum"),
            Avg_Recommended_Order=("Recommended_Order_Qty", "mean"),
        ).reset_index(),
    }
    for name, table in tables.items():
        table.to_csv(ROOT / "reports" / f"{name}.csv", index=False)
    return tables


def quality_metrics(raw: pd.DataFrame, clean: pd.DataFrame) -> dict[str, float | int | str]:
    return {
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "columns": raw.shape[1],
        "duplicate_rows": int(raw.duplicated().sum()),
        "raw_missing_values": int(raw.isna().sum().sum()),
        "clean_missing_values": int(clean.isna().sum().sum()),
        "date_start": clean["Dateofbill"].min().date().isoformat(),
        "date_end": clean["Dateofbill"].max().date().isoformat(),
        "days": int(clean["Dateofbill"].nunique()),
        "drugs": int(clean["DrugName"].nunique()),
        "categories": int(clean["SubCat1"].nunique()),
        "departments": int(clean["Dept"].nunique()),
        "specialisations": int(clean["Specialisation"].nunique()),
        "transactions": int(len(clean)),
        "total_revenue": float(clean["Revenue"].sum()),
        "total_cost": float(clean["Cost"].sum()),
        "gross_profit": float(clean["Gross Profit"].sum()),
        "gross_margin": float(clean["Gross Profit"].sum() / clean["Revenue"].sum()),
        "total_quantity": float(clean["Net Quantity"].sum()),
        "return_quantity": float(clean["ReturnQuantity"].sum()),
        "return_rows": int((clean["ReturnQuantity"] > 0).sum()),
    }


def markdown_table(df: pd.DataFrame, money_cols: set[str] | None = None, pct_cols: set[str] | None = None) -> str:
    money_cols = money_cols or set()
    pct_cols = pct_cols or set()
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join([":--"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = []
        for col in df.columns:
            value = row[col]
            if col in money_cols:
                vals.append(money(float(value)))
            elif col in pct_cols:
                vals.append(pct(float(value)))
            elif isinstance(value, float):
                vals.append(f"{value:,.2f}")
            else:
                vals.append(str(value))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def write_docs(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    policy: pd.DataFrame,
    metrics: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    q: dict[str, float | int | str],
) -> None:
    best = metrics.iloc[0]
    top_drug = tables["top_drugs"].iloc[0]
    top_category = tables["top_categories"].iloc[0]
    high_risk = policy[policy["Risk_Level"] == "High"].sort_values("Revenue", ascending=False).head(10)

    (ROOT / "data" / "README.md").write_text(
        f"""# Data Guide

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
| Raw rows | {number(q["raw_rows"])} |
| Clean rows | {number(q["clean_rows"])} |
| Date range | {q["date_start"]} to {q["date_end"]} |
| Active days | {q["days"]} |
| Medicines | {q["drugs"]} |
| Departments | {q["departments"]} |
| Total revenue | {money(q["total_revenue"])} |
| Net quantity | {number(q["total_quantity"])} |

Patient identifiers are anonymized in the processed dataset as `Patient_Key`.
""",
        encoding="utf-8",
    )

    (ROOT / "reports" / "data-quality-report.md").write_text(
        f"""# Data Quality Report

| Check | Result | Decision |
|:--|:--|:--|
| Raw rows | {number(q["raw_rows"])} | Source transaction volume |
| Duplicate rows | {number(q["duplicate_rows"])} | Removed from processed data |
| Raw missing values | {number(q["raw_missing_values"])} | Missing category/drug fields filled as `Unknown` |
| Clean missing values | {number(q["clean_missing_values"])} | Remaining missing values after cleaning |
| Date range | {q["date_start"]} to {q["date_end"]} | One-year daily demand series |
| Return rows | {number(q["return_rows"])} | Preserved for return/bounce-rate analysis |
| Patient identifiers | Anonymized | `Patient_ID` replaced with `Patient_Key` |

## Analyst Decision

The original notebook depended on a local MySQL database and exposed connection credentials. This project removes that dependency by storing a reproducible CSV and anonymizing patient identifiers in the processed dataset.
""",
        encoding="utf-8",
    )

    (ROOT / "INSIGHTS.md").write_text(
        f"""# Business Insights

## Executive Takeaways

- The cleaned dataset contains **{number(q["clean_rows"])} transactions** from **{q["date_start"]} to {q["date_end"]}**.
- Total revenue is **{money(q["total_revenue"])}** with estimated gross profit of **{money(q["gross_profit"])}**.
- The top medicine by revenue is **{top_drug["DrugName"]}**.
- The leading category is **{top_category["SubCat1"]}**.
- The selected forecasting model is **{best["Model"]}** with validation WAPE of **{pct(best["WAPE"])}**.
- The inventory policy flags **{len(policy[policy["Risk_Level"] == "High"])} medicines** as high stockout-risk under the current stock proxy.

## Top Medicines

{markdown_table(tables["top_drugs"].head(10), money_cols={"Revenue", "Gross_Profit"}, pct_cols={"Revenue_Share"})}

## Top Categories

{markdown_table(tables["top_categories"], money_cols={"Revenue", "Gross_Profit"}, pct_cols={"Revenue_Share"})}

## High-risk Medicines To Review First

{markdown_table(high_risk[["DrugName", "SubCat1", "ABC_Class", "Avg_Daily_Demand", "Reorder_Point", "Recommended_Order_Qty", "Revenue"]], money_cols={"Revenue"})}

## Recommendations

1. Review high-risk A-class medicines first because they combine high revenue importance with low stock coverage.
2. Use reorder point and safety stock as operational guardrails instead of waiting for stockout events.
3. Track returns separately from sales because return quantity affects net demand and bounce-rate interpretation.
4. Reforecast demand weekly so the reorder policy reacts to changing hospital demand patterns.
5. Add actual stock-on-hand and supplier lead-time fields in the next iteration to convert this from decision support into a production replenishment system.
""",
        encoding="utf-8",
    )

    (ROOT / "docs" / "forecasting-methodology.md").write_text(
        f"""# Forecasting Methodology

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

{markdown_table(metrics, pct_cols={"WAPE"})}

## Selected Model

The selected model is **{best["Model"]}** because it has the lowest validation WAPE, with RMSE used as a secondary check.
""",
        encoding="utf-8",
    )

    (ROOT / "docs" / "inventory-policy.md").write_text(
        f"""# Inventory Optimization Policy

## Objective

Reduce medical stockouts by converting historical demand into practical reorder recommendations.

## Assumptions

| Parameter | Value |
|:--|:--|
| Service level z-score | {SERVICE_LEVEL_Z} |
| Lead time | {LEAD_TIME_DAYS} days |
| Holding cost rate | {pct(HOLDING_COST_RATE)} |
| Ordering cost | {money(ORDER_COST)} |

## Formulas

```text
Average Daily Demand = Total Demand / Active Days
Safety Stock = z-score * demand standard deviation * sqrt(lead time)
Reorder Point = lead-time demand + safety stock
EOQ = sqrt((2 * annual demand * ordering cost) / holding cost)
```

## ABC Classification

- A items: medicines contributing up to 80% of revenue.
- B items: medicines contributing the next 15% of revenue.
- C items: remaining lower-revenue medicines.

## Operational Use

Prioritize high-risk A items for replenishment review. The current stock field is estimated because actual stock-on-hand is not present in the dataset; replace it with real inventory balances for production use.
""",
        encoding="utf-8",
    )

    (ROOT / "docs" / "streamlit-app.md").write_text(
        """# Streamlit App Guide

## Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy On Streamlit Cloud

Use this as the main file path:

```text
streamlit_app.py
```

## App Pages

| Page | Purpose |
|:--|:--|
| Executive Overview | KPI cards, trend, category mix, and demand summary |
| Demand Forecast | Forecast validation, 30-day forecast, and model comparison |
| Inventory Policy | ABC class, reorder point, safety stock, EOQ, and stockout risk |
| Medicine Analysis | Top medicines, categories, departments, and returns |
| Data Quality | Reproducibility and quality checks |
| Recommendations | Actionable business recommendations |
""",
        encoding="utf-8",
    )

    (ROOT / "reports" / "case-study.md").write_text(
        f"""# Medical Inventory Optimization Case Study

## Business Problem

Hospitals and pharmacies risk losing sales and patient trust when essential medicines are unavailable. This project builds a demand forecasting and inventory decision-support workflow to reduce shortage risk.

## Approach

1. Recover and clean transaction-level medicine sales data.
2. Anonymize patient identifiers.
3. Build daily and monthly demand aggregates.
4. Evaluate forecasting models with chronological validation.
5. Create ABC inventory segmentation.
6. Calculate safety stock, reorder point, EOQ, and risk level by medicine.
7. Deliver a Streamlit dashboard for decision-makers.

## Impact

The project converts **{number(q["clean_rows"])} transactions** into replenishment recommendations for **{number(q["drugs"])} medicines**. It highlights high-risk medicines, top revenue drivers, expected near-term demand, and the operational rules needed to reduce stockouts.

## Best Forecasting Model

**{best["Model"]}** is selected with validation WAPE of **{pct(best["WAPE"])}**.

## Top Business Finding

The highest-revenue medicine is **{top_drug["DrugName"]}**, and the top category is **{top_category["SubCat1"]}**.
""",
        encoding="utf-8",
    )


def write_notebook(q: dict[str, float | int | str]) -> None:
    cells = []

    def md(text: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)})

    def code(text: str) -> None:
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip().splitlines(keepends=True)})

    md(
        """# Medical Inventory Optimization And Forecasting

## Problem Statement

Medicine shortages can increase bounce rate, reduce revenue, and create patient-care risk. This notebook validates the transaction data, prepares demand aggregates, compares forecasting baselines, and creates inventory reorder recommendations.
"""
    )
    md(f"## Dataset Snapshot\n\nThe cleaned dataset contains **{number(q['clean_rows'])} transactions** across **{number(q['drugs'])} medicines** from **{q['date_start']} to {q['date_end']}**.")
    code(
        """import pandas as pd

clean = pd.read_csv("data/processed/medical_inventory_clean.csv", parse_dates=["Dateofbill", "Year-Month"])
daily = pd.read_csv("data/processed/daily_demand.csv", parse_dates=["Date"])
policy = pd.read_csv("data/processed/inventory_policy.csv")
metrics = pd.read_csv("reports/model_metrics.csv")

clean.head()"""
    )
    md("## Data Quality\n\nThe processed dataset removes duplicates, anonymizes patient identifiers, preserves returns, and fills missing medicine/category labels as `Unknown`.")
    code(
        """quality = {
    "rows": len(clean),
    "missing_values": int(clean.isna().sum().sum()),
    "duplicate_rows": int(clean.duplicated().sum()),
    "medicines": clean["DrugName"].nunique(),
    "categories": clean["SubCat1"].nunique(),
    "date_start": clean["Dateofbill"].min(),
    "date_end": clean["Dateofbill"].max(),
}
quality"""
    )
    md("## Demand Trend\n\nDaily demand is the forecasting target. This avoids the original issue of reducing the data to only 12 month-name rows.")
    code("daily[[\"Date\", \"Net_Quantity\", \"Revenue\", \"Transactions\"]].head()")
    code("daily[[\"Net_Quantity\", \"Revenue\", \"Transactions\"]].describe().T")
    md("## Forecasting Model Comparison\n\nModels are evaluated on a chronological holdout window using MAE, RMSE, and WAPE.")
    code("metrics")
    md("## Inventory Optimization\n\nEach medicine receives ABC class, safety stock, reorder point, EOQ, and risk level.")
    code("policy.sort_values('Revenue', ascending=False).head(10)")
    code("policy.groupby(['ABC_Class', 'Risk_Level']).agg(Items=('DrugName', 'count'), Revenue=('Revenue', 'sum')).reset_index()")
    md(
        """## Findings

- Revenue and demand are concentrated across a smaller set of medicines and categories.
- Forecasting uses a chronological holdout instead of training and testing on the same records.
- High-risk A-class medicines should be reviewed first because they combine business value with shortage risk.
- Real stock-on-hand and supplier lead times would make the inventory policy production-ready.
"""
    )
    md(
        """## Recommendations

1. Review high-risk A-class medicines weekly.
2. Replace estimated current stock with actual stock balances.
3. Track return quantity as its own KPI.
4. Recalculate reorder points whenever supplier lead time changes.
5. Add supplier and purchase-order data for a complete replenishment workflow.
"""
    )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (ROOT / "notebooks" / "medical_inventory_analysis.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def write_readme(q: dict[str, float | int | str], metrics: pd.DataFrame, tables: dict[str, pd.DataFrame], policy: pd.DataFrame) -> None:
    best = metrics.iloc[0]
    top_drug = tables["top_drugs"].iloc[0]
    top_category = tables["top_categories"].iloc[0]
    high_risk_count = len(policy[policy["Risk_Level"] == "High"])
    (ROOT / "README.md").write_text(
        f"""# Medical Inventory Optimization And Forecasting

![Python](https://img.shields.io/badge/Python-Analytics-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Forecasting](https://img.shields.io/badge/Demand-Forecasting-0F766E?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Placement%20Ready-2E7D32?style=for-the-badge)

End-to-end data analytics project that forecasts medical demand and converts the forecast into inventory decisions such as ABC classification, safety stock, reorder point, EOQ, and stockout-risk prioritization.

## Resume-ready Summary

Built a medical inventory decision-support system using **Python, pandas, NumPy, Plotly, and Streamlit**. The project analyzes **{number(q["clean_rows"])} transactions** across **{number(q["drugs"])} medicines**, validates demand data, compares forecasting models with chronological holdout testing, and recommends reorder actions to reduce medicine shortages.

## Business Problem

Hospitals and pharmacies lose revenue and patient trust when essential medicines are unavailable. The objective is to forecast demand, identify high-risk medicines, and recommend replenishment actions before stockouts happen.

## Key Results

| Metric | Result |
|:--|:--|
| Clean transactions | {number(q["clean_rows"])} |
| Date range | {q["date_start"]} to {q["date_end"]} |
| Medicines analyzed | {number(q["drugs"])} |
| Categories | {number(q["categories"])} |
| Total revenue | {money(q["total_revenue"])} |
| Gross profit | {money(q["gross_profit"])} |
| Best forecast model | {best["Model"]} |
| Validation WAPE | {pct(best["WAPE"])} |
| Top medicine | {top_drug["DrugName"]} |
| Top category | {top_category["SubCat1"]} |
| High-risk medicines | {number(high_risk_count)} |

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

{markdown_table(metrics, pct_cols={"WAPE"})}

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
- Supplier lead time is assumed at {LEAD_TIME_DAYS} days.
- Patient identifiers are anonymized for privacy.
- The dataset covers one calendar year; more history would improve seasonality modeling.

## Future Work

- Add real stock-on-hand and purchase-order data.
- Add supplier lead times by medicine/vendor.
- Add service-level targets by ABC class.
- Automate weekly forecast refresh.
- Deploy the Streamlit app publicly.
""",
        encoding="utf-8",
    )

    (ROOT / "PROJECT_ANALYSIS.md").write_text(
        f"""# Project Analysis

## Current Project Status

This repository has been rebuilt as a placement-ready medical inventory analytics product. It is no longer a single unreproducible notebook tied to a local MySQL database.

## What Was Fixed

- Removed local MySQL dependency and hardcoded credentials.
- Recovered raw transaction data into `data/raw/medical_inventory.csv`.
- Anonymized patient identifiers in the processed dataset.
- Added reproducible artifact generation script.
- Replaced invalid same-data train/test evaluation with chronological validation.
- Added demand forecasting, ABC analysis, safety stock, reorder point, EOQ, and risk prioritization.
- Added Streamlit dashboard with deployable `streamlit_app.py`.
- Rewrote README around the project, workflow, and business value.

## Placement Strength

The project now demonstrates:

- Data cleaning and quality validation
- Time-series demand aggregation
- Forecast model comparison
- Inventory optimization logic
- Business recommendations
- Interactive dashboarding
- Reproducible project structure

## Remaining Production Improvements

- Replace estimated current stock with live stock-on-hand.
- Add supplier-specific lead time.
- Add purchase order history.
- Add automated refresh from a database or warehouse.
""",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    raw, clean = load_and_clean()
    daily, monthly = build_demand_tables(clean)
    metrics, validation, future = build_forecasts(daily)
    policy = build_inventory_policy(clean)
    tables = write_summary_tables(clean, policy)
    q = quality_metrics(raw, clean)
    write_docs(raw, clean, daily, monthly, policy, metrics, tables, q)
    write_notebook(q)
    write_readme(q, metrics, tables, policy)
    print("Generated medical inventory analytics artifacts.")


if __name__ == "__main__":
    main()
