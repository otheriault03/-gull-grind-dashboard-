

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------------
# 1. Application configuration
# -----------------------------------

st.set_page_config(
    page_title="Gull & Grind Dashboard",
    layout="wide"
)

# -----------------------------------
# 2. Load datasets
# -----------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"

@st.cache_data
def load_data():

    sales = pd.read_csv(
        DATA_DIR / "gull_grind_daily_sales.csv"
    )

    stores = pd.read_csv(
        DATA_DIR / "gull_grind_stores.csv"
    )

    calendar = pd.read_csv(
        DATA_DIR / "gull_grind_calendar_2026.csv"
    )

    return sales, stores, calendar

sales, stores, calendar = load_data()

# -----------------------------------
# 3. Data preparation
# -----------------------------------

sales["date"] = pd.to_datetime(sales["date"])
calendar["date"] = pd.to_datetime(calendar["date"])
stores["opened"] = pd.to_datetime(stores["opened"])

# Prepare historical and future calendars
for df in [sales, calendar]:

    # Label intentionally blank indicators
    df["holiday"] = df["holiday"].fillna("None")
    df["event"] = df["event"].fillna("None")

    # Create calendar variables
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["weekday"] = df["date"].dt.day_name()
    df["weekday_num"] = df["date"].dt.dayofweek

    # Monday-starting weeks
    df["week_start"] = (
        df["date"]
        - pd.to_timedelta(df["weekday_num"], unit="D")
    )

# -----------------------------------
# 4. Derived performance variables
# -----------------------------------

sales["sales_per_customer"] = (
    sales["total_sales"]
    / sales["customers"].replace(0, np.nan)
)

sales["customers_per_staff_hour"] = (
    sales["customers"]
    / sales["staff_hours"].replace(0, np.nan)
)


# -----------------------------------
# 5. Global dashboard controls
# -----------------------------------

st.sidebar.header("Dashboard Filters")

# Available historical date range
earliest_date = sales["date"].min().date()
latest_date = sales["date"].max().date()

# Store selection
available_stores = sorted(
    stores["store_name"].unique().tolist()
)

selected_stores = st.sidebar.multiselect(
    "Store locations",
    options=available_stores,
    default=available_stores
)

# Reporting period
reporting_period = st.sidebar.radio(
    "Reporting period",
    [
        "Last 7 days",
        "Last 30 days",
        "Month to date",
        "Year to date",
        "All time",
        "Custom"
    ],
    index=3
)

end_date = latest_date

if reporting_period == "Last 7 days":
    start_date = latest_date - pd.Timedelta(days=6)

elif reporting_period == "Last 30 days":
    start_date = latest_date - pd.Timedelta(days=29)

elif reporting_period == "Month to date":
    start_date = latest_date.replace(day=1)

elif reporting_period == "Year to date":
    start_date = latest_date.replace(month=1, day=1)

elif reporting_period == "All time":
    start_date = earliest_date

else:
    start_date = st.sidebar.date_input(
        "Start date",
        value=max(
            earliest_date,
            latest_date.replace(month=1, day=1)
        ),
        min_value=earliest_date,
        max_value=latest_date
    )

    end_date = st.sidebar.date_input(
        "End date",
        value=latest_date,
        min_value=start_date,
        max_value=latest_date
    )

# Prevent dates outside available history
start_date = max(start_date, earliest_date)

# Performance measure
measures = {
    "Total sales": "total_sales",
    "Customers": "customers",
    "Coffee sales": "coffee_sales",
    "Ice cream sales": "ice_cream_sales",
    "Food sales": "food_sales"
}

selected_measure = st.sidebar.selectbox(
    "Performance measure",
    options=list(measures.keys())
)

measure_column = measures[selected_measure]

# Data freshness
st.sidebar.divider()

st.sidebar.caption(
    f"Latest historical data: {latest_date:%B %d, %Y}"
)

# -----------------------------------
# 6. Apply global filters
# -----------------------------------

filtered_sales = sales[
    sales["store_name"].isin(selected_stores)
    & (sales["date"] >= pd.Timestamp(start_date))
    & (sales["date"] <= pd.Timestamp(end_date))
].copy()

open_sales = filtered_sales[
    filtered_sales["open"] == 1
].copy()

# -----------------------------------
# 7. Temporary interactive overview
# -----------------------------------

st.title("Gull & Grind")
st.subheader("Sales Analytics & Forecasting")

st.caption(
    f"{start_date:%B %d, %Y} to "
    f"{end_date:%B %d, %Y}"
)

if filtered_sales.empty:

    st.warning(
        "No observations match your selected filters."
    )

else:

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected locations",
        len(selected_stores)
    )

    col2.metric(
        "Recorded store-days",
        f"{len(filtered_sales):,}"
    )

    col3.metric(
        "Open store-days",
        f"{len(open_sales):,}"
    )

    st.subheader(selected_measure)

    total = filtered_sales[measure_column].sum(
        min_count=1
    )

    if pd.isna(total):
        st.metric(selected_measure, "Unavailable")

    elif selected_measure == "Customers":
        st.metric(selected_measure, f"{total:,.0f}")

    else:
        st.metric(selected_measure, f"${total:,.2f}")

    with st.expander("View underlying data"):
        st.dataframe(filtered_sales)
