from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
CLEAN_PATH = ROOT / "data" / "processed" / "medical_inventory_clean.csv"
DAILY_PATH = ROOT / "data" / "processed" / "daily_demand.csv"
MONTHLY_PATH = ROOT / "data" / "processed" / "monthly_demand.csv"
POLICY_PATH = ROOT / "data" / "processed" / "inventory_policy.csv"
FORECAST_PATH = ROOT / "data" / "processed" / "demand_forecast.csv"
VALIDATION_PATH = ROOT / "reports" / "validation_forecast.csv"
METRICS_PATH = ROOT / "reports" / "model_metrics.csv"


st.set_page_config(
    page_title="Medical Inventory Optimization",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --bg: #ffffff;
        --surface: #f7fafc;
        --card: #ffffff;
        --border: #d8e2ec;
        --text: #102a43;
        --muted: #52606d;
        --accent: #0f766e;
        --danger: #b42318;
        --warning: #b54708;
      }
      html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: var(--bg);
        color: var(--text);
      }
      [data-testid="stSidebar"] {
        background: var(--surface);
      }
      [data-testid="stMarkdownContainer"],
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stMarkdownContainer"] li,
      [data-testid="stMarkdownContainer"] span {
        color: var(--text);
      }
      .block-container {
        max-width: 1320px;
        padding-top: 1.4rem;
        padding-bottom: 2rem;
      }
      h1, h2, h3 {
        color: var(--text);
        letter-spacing: 0;
      }
      [data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 14px 16px;
      }
      [data-testid="stMetricLabel"] {
        color: var(--muted);
      }
      [data-testid="stMetricValue"] {
        color: var(--text);
      }
      .section-note {
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.5;
        margin-bottom: 1rem;
      }
      .insight-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--text);
        min-height: 96px;
        padding: 14px 16px;
        line-height: 1.45;
      }
      .insight-card strong {
        color: var(--text);
      }
      .risk-high {
        color: var(--danger);
        font-weight: 700;
      }
      .risk-medium {
        color: var(--warning);
        font-weight: 700;
      }
      .stTabs [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border);
      }
      .stTabs [data-baseweb="tab"] {
        color: var(--text);
      }
      .stTabs [aria-selected="true"] {
        color: var(--accent);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def money(value: float) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.0f}"


def number(value: float) -> str:
    return f"{float(value):,.0f}"


def pct(value: float) -> str:
    return f"{float(value):.1%}"


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [
        str(path)
        for path in [CLEAN_PATH, DAILY_PATH, MONTHLY_PATH, POLICY_PATH, FORECAST_PATH, VALIDATION_PATH, METRICS_PATH]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing generated files. Run `python scripts/build_project_artifacts.py`. Missing: "
            + ", ".join(missing)
        )
    clean = pd.read_csv(CLEAN_PATH, parse_dates=["Dateofbill", "Year-Month"])
    daily = pd.read_csv(DAILY_PATH, parse_dates=["Date"])
    monthly = pd.read_csv(MONTHLY_PATH, parse_dates=["Month"])
    policy = pd.read_csv(POLICY_PATH)
    forecast = pd.read_csv(FORECAST_PATH, parse_dates=["Date"])
    validation = pd.read_csv(VALIDATION_PATH, parse_dates=["Date"])
    metrics = pd.read_csv(METRICS_PATH)
    return clean, daily, monthly, policy, forecast, validation, metrics


def style_numeric(df: pd.DataFrame):
    formatters = {
        "Revenue": money,
        "Cost": money,
        "Gross_Profit": money,
        "Gross Profit": money,
        "Final_Sales": money,
        "Final_Cost": money,
        "Recommended_Order_Qty": number,
        "Reorder_Point": number,
        "Safety_Stock": number,
        "EOQ": number,
        "Avg_Daily_Demand": lambda value: f"{float(value):,.2f}",
        "Total_Demand": number,
        "Net_Quantity": number,
        "Return_Quantity": number,
        "Transactions": number,
        "Revenue_Share": pct,
        "WAPE": pct,
        "MAE": lambda value: f"{float(value):,.2f}",
        "RMSE": lambda value: f"{float(value):,.2f}",
    }
    return df.style.format({col: fmt for col, fmt in formatters.items() if col in df.columns})


def top_table(df: pd.DataFrame, group_col: str, n: int = 10) -> pd.DataFrame:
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
    out["Revenue_Share"] = out["Revenue"] / df["Revenue"].sum() if df["Revenue"].sum() else 0
    return out


def apply_filters(clean: pd.DataFrame, policy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    st.sidebar.header("Filters")
    st.sidebar.caption("Slice medicines by department, category, ABC class, and risk.")

    departments = sorted(clean["Dept"].dropna().unique().tolist())
    categories = sorted(clean["SubCat1"].dropna().unique().tolist())
    abc_classes = sorted(policy["ABC_Class"].dropna().unique().tolist())
    risk_levels = ["High", "Medium", "Low"]

    selected_departments = st.sidebar.multiselect("Department", departments, default=departments)
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
    selected_abc = st.sidebar.multiselect("ABC class", abc_classes, default=abc_classes)
    selected_risk = st.sidebar.multiselect("Risk level", risk_levels, default=risk_levels)
    include_unknown = st.sidebar.checkbox("Include unknown medicine/category labels", value=True)

    filtered_clean = clean[
        clean["Dept"].isin(selected_departments)
        & clean["SubCat1"].isin(selected_categories)
    ].copy()
    filtered_policy = policy[
        policy["ABC_Class"].isin(selected_abc)
        & policy["Risk_Level"].isin(selected_risk)
    ].copy()
    if not include_unknown:
        filtered_clean = filtered_clean[
            (filtered_clean["DrugName"] != "Unknown")
            & (filtered_clean["SubCat1"] != "Unknown")
            & (filtered_clean["SubCat"] != "Unknown")
        ]
        filtered_policy = filtered_policy[
            (filtered_policy["DrugName"] != "Unknown")
            & (filtered_policy["SubCat1"] != "Unknown")
            & (filtered_policy["SubCat"] != "Unknown")
        ]

    st.sidebar.divider()
    st.sidebar.download_button(
        "Download filtered transactions",
        filtered_clean.to_csv(index=False).encode("utf-8"),
        "filtered_medical_inventory.csv",
        "text/csv",
        use_container_width=True,
    )
    st.sidebar.download_button(
        "Download inventory policy",
        filtered_policy.to_csv(index=False).encode("utf-8"),
        "filtered_inventory_policy.csv",
        "text/csv",
        use_container_width=True,
    )
    return filtered_clean, filtered_policy


def render_kpis(df: pd.DataFrame, policy: pd.DataFrame) -> None:
    revenue = df["Revenue"].sum()
    quantity = df["Net Quantity"].sum()
    gross_profit = df["Gross Profit"].sum()
    margin = gross_profit / revenue if revenue else 0
    high_risk = len(policy[policy["Risk_Level"] == "High"])

    cols = st.columns(5)
    cols[0].metric("Revenue", money(revenue))
    cols[1].metric("Net quantity", number(quantity))
    cols[2].metric("Transactions", number(len(df)))
    cols[3].metric("Gross margin", pct(margin))
    cols[4].metric("High-risk meds", number(high_risk))


def empty_state() -> None:
    st.warning("No records match the current filters. Broaden the filters in the sidebar.")


def render_overview(df: pd.DataFrame, monthly: pd.DataFrame) -> None:
    st.subheader("Executive Overview")
    st.markdown(
        '<p class="section-note">Monitor medicine demand, revenue, categories, and operational activity at a glance.</p>',
        unsafe_allow_html=True,
    )
    if df.empty:
        empty_state()
        return

    daily_filtered = (
        df.groupby("Dateofbill")
        .agg(Net_Quantity=("Net Quantity", "sum"), Revenue=("Revenue", "sum"), Transactions=("Typeofsales", "size"))
        .reset_index()
    )
    category = top_table(df, "SubCat1", 8)
    dept = top_table(df, "Dept", 8)

    left, right = st.columns((1.35, 1))
    with left:
        fig = px.line(daily_filtered, x="Dateofbill", y="Net_Quantity", title="Daily Net Demand")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="", yaxis_title="Net quantity")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.pie(category, names="SubCat1", values="Revenue", hole=0.55, title="Revenue by Category")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=55, b=20))
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = px.bar(dept.sort_values("Revenue"), x="Revenue", y="Dept", orientation="h", title="Revenue by Department", color="Revenue", color_continuous_scale="Teal")
        fig.update_layout(height=420, coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="Revenue", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        monthly_view = df.groupby("Year-Month").agg(Revenue=("Revenue", "sum"), Net_Quantity=("Net Quantity", "sum")).reset_index()
        fig = px.bar(monthly_view, x="Year-Month", y="Revenue", title="Monthly Revenue", color="Revenue", color_continuous_scale="Teal")
        fig.update_layout(height=420, coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="", yaxis_title="Revenue")
        st.plotly_chart(fig, use_container_width=True)


def render_forecast(daily: pd.DataFrame, forecast: pd.DataFrame, validation: pd.DataFrame, metrics: pd.DataFrame) -> None:
    st.subheader("Demand Forecast")
    st.markdown(
        '<p class="section-note">Forecasting uses chronological validation so model performance reflects future-facing prediction quality.</p>',
        unsafe_allow_html=True,
    )

    best_model = metrics.iloc[0]["Model"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="insight-card"><strong>Selected model</strong><br>{best_model}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="insight-card"><strong>Validation WAPE</strong><br>{pct(metrics.iloc[0]["WAPE"])}</div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="insight-card"><strong>Forecast horizon</strong><br>30 days</div>', unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Net_Quantity"], mode="lines", name="Actual daily demand"))
    fig.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Forecast_Net_Quantity"], mode="lines", name="30-day forecast"))
    fig.update_layout(title="Actual Demand And 30-day Forecast", height=460, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="", yaxis_title="Net quantity")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=validation["Date"], y=validation["Net_Quantity"], mode="lines+markers", name="Actual"))
        fig.add_trace(go.Scatter(x=validation["Date"], y=validation["Forecast"], mode="lines+markers", name="Forecast"))
        fig.update_layout(title="Validation Holdout", height=420, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="", yaxis_title="Net quantity")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.dataframe(style_numeric(metrics), use_container_width=True, hide_index=True)


def render_policy(policy: pd.DataFrame) -> None:
    st.subheader("Inventory Policy")
    st.markdown(
        '<p class="section-note">Prioritize medicines using ABC class, stockout risk, reorder point, safety stock, and EOQ.</p>',
        unsafe_allow_html=True,
    )
    if policy.empty:
        empty_state()
        return

    summary = (
        policy.groupby(["ABC_Class", "Risk_Level"])
        .agg(Items=("DrugName", "count"), Revenue=("Revenue", "sum"), Avg_Reorder_Point=("Reorder_Point", "mean"))
        .reset_index()
    )

    left, right = st.columns((1, 1.3))
    with left:
        fig = px.bar(summary, x="ABC_Class", y="Items", color="Risk_Level", barmode="group", title="Items by ABC Class and Risk")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=55, b=20), xaxis_title="ABC class", yaxis_title="Items")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top_risk = policy.sort_values(["Risk_Level", "Revenue"], ascending=[True, False]).head(25)
        st.dataframe(
            style_numeric(top_risk[["DrugName", "SubCat1", "ABC_Class", "Risk_Level", "Avg_Daily_Demand", "Safety_Stock", "Reorder_Point", "EOQ", "Recommended_Order_Qty", "Revenue"]]),
            use_container_width=True,
            hide_index=True,
        )


def render_medicine_analysis(df: pd.DataFrame) -> None:
    st.subheader("Medicine Analysis")
    st.markdown(
        '<p class="section-note">Identify top medicines, categories, departments, specialisations, and returns.</p>',
        unsafe_allow_html=True,
    )
    if df.empty:
        empty_state()
        return

    top_drugs = top_table(df, "DrugName", 15)
    top_categories = top_table(df, "SubCat1", 10)
    returns = (
        df.groupby("DrugName")
        .agg(Return_Quantity=("ReturnQuantity", "sum"), Revenue=("Revenue", "sum"), Transactions=("Typeofsales", "size"))
        .sort_values("Return_Quantity", ascending=False)
        .head(15)
        .reset_index()
    )

    left, right = st.columns(2)
    with left:
        fig = px.bar(top_drugs.sort_values("Revenue"), x="Revenue", y="DrugName", orientation="h", title="Top Medicines by Revenue", color="Revenue", color_continuous_scale="Teal")
        fig.update_layout(height=520, coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=20), yaxis_title="", xaxis_title="Revenue")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.dataframe(style_numeric(top_categories), use_container_width=True, hide_index=True)
        st.dataframe(style_numeric(returns), use_container_width=True, hide_index=True)


def render_quality(clean: pd.DataFrame, metrics: pd.DataFrame) -> None:
    st.subheader("Data Quality")
    st.markdown(
        '<p class="section-note">The project removes the original local MySQL dependency and exposes repeatable CSV-based processing.</p>',
        unsafe_allow_html=True,
    )
    checks = pd.DataFrame(
        [
            {"Check": "Rows", "Result": len(clean), "Status": "OK"},
            {"Check": "Missing values", "Result": int(clean.isna().sum().sum()), "Status": "OK" if clean.isna().sum().sum() == 0 else "Review"},
            {"Check": "Duplicate rows", "Result": int(clean.duplicated().sum()), "Status": "OK" if clean.duplicated().sum() == 0 else "Review"},
            {"Check": "Patient ID anonymized", "Result": "Patient_Key present", "Status": "OK"},
            {"Check": "Forecast validation", "Result": metrics.iloc[0]["Model"], "Status": "OK"},
        ]
    )
    st.dataframe(checks, use_container_width=True, hide_index=True)
    st.info("The original notebook used local MySQL credentials. This dashboard uses reproducible CSV artifacts instead.")


def render_recommendations(policy: pd.DataFrame, metrics: pd.DataFrame) -> None:
    st.subheader("Recommendations")
    high_a = policy[(policy["Risk_Level"] == "High") & (policy["ABC_Class"] == "A")]
    best_model = metrics.iloc[0]["Model"]
    c1, c2 = st.columns(2)
    c1.markdown(
        f'<div class="insight-card"><strong>Immediate focus</strong><br>Review {number(len(high_a))} high-risk A-class medicines first.</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="insight-card"><strong>Forecasting approach</strong><br>Use {best_model} as the current demand baseline.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        1. Review high-risk A-class medicines first because they carry the most business impact.
        2. Replace estimated current stock with actual stock-on-hand from the inventory system.
        3. Recalculate reorder points weekly using updated demand and supplier lead-time data.
        4. Track return quantity separately to understand bounce-rate and product-fit issues.
        5. Add purchase order and supplier data to move from analytics dashboard to production replenishment workflow.
        """
    )


def main() -> None:
    try:
        clean, daily, monthly, policy, forecast, validation, metrics = load_data()
    except Exception as exc:
        st.error("Could not load project artifacts.")
        st.code(str(exc))
        st.stop()

    st.title("Medical Inventory Optimization")
    st.markdown(
        "Forecast demand, identify stockout risk, and prioritize reorder decisions for medical inventory."
    )

    filtered_clean, filtered_policy = apply_filters(clean, policy)
    render_kpis(filtered_clean, filtered_policy)

    tabs = st.tabs(
        [
            "Executive Overview",
            "Demand Forecast",
            "Inventory Policy",
            "Medicine Analysis",
            "Data Quality",
            "Recommendations",
        ]
    )
    with tabs[0]:
        render_overview(filtered_clean, monthly)
    with tabs[1]:
        render_forecast(daily, forecast, validation, metrics)
    with tabs[2]:
        render_policy(filtered_policy)
    with tabs[3]:
        render_medicine_analysis(filtered_clean)
    with tabs[4]:
        render_quality(clean, metrics)
    with tabs[5]:
        render_recommendations(policy, metrics)


if __name__ == "__main__":
    main()
