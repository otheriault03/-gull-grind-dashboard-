import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Gull & Grind Dashboard",
    layout="wide"
)

# Establish data directory
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

# Load datasets
sales = pd.read_csv(DATA_DIR / "gull_grind_daily_sales.csv")
stores = pd.read_csv(DATA_DIR / "gull_grind_stores.csv")
calendar = pd.read_csv(DATA_DIR / "gull_grind_calendar_2026.csv")


# Data inspection
st.header("Data Inspection")

datasets = {
    "Historical Sales": sales,
    "Store Information": stores,
    "2026 Calendar": calendar
}

for name, df in datasets.items():
    st.subheader(name)

    st.write("Number of rows:", df.shape[0])
    st.write("Number of columns:", df.shape[1])

    st.write("Column names:")
    st.write(df.columns.tolist())

    st.write("Data types:")
    st.dataframe(df.dtypes.astype(str))

    st.write("Missing values:")
    st.dataframe(df.isna().sum())


# Data inspection
st.header("Data Validation")

datasets = {
    "Historical Sales": sales,
    "Store Information": stores,
    "2026 Calendar": calendar
}

for name, df in datasets.items():
    st.subheader(name)

    inspection = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isna().sum(),
        "Unique Values": df.nunique()
    })

    st.dataframe(inspection)

    st.write("Duplicate rows:", df.duplicated().sum())

    st.code(inspection.to_string())


# Investigate missing observations
st.header("Missing Data Investigation")

outcome_columns = [
    "customers",
    "coffee_sales",
    "ice_cream_sales",
    "food_sales",
    "total_sales"
]

missing_outcomes = sales[
    sales[outcome_columns].isna().any(axis=1)
]

st.subheader("Missing Business Outcomes")
st.dataframe(missing_outcomes)

missing_temperature = sales[
    sales["temp_high_c"].isna()
]

st.subheader("Missing Temperature Observations")
st.dataframe(missing_temperature)

st.write(
    "Number of dates with missing temperature:",
    missing_temperature["date"].nunique()
)

# Investigate store coverage
st.header("Historical Store Coverage")

coverage = sales.groupby("store_name").agg(
    first_date=("date", "min"),
    last_date=("date", "max"),
    observations=("date", "count"),
    open_days=("open", "sum")
)

st.dataframe(coverage)
st.code(coverage.to_string())

# Check unique store-day combinations
st.header("Duplicate Store-Days")

st.write(
    "Historical duplicates:",
    sales.duplicated(subset=["date", "store_id"]).sum()
)

st.write(
    "Calendar duplicates:",
    calendar.duplicated(subset=["date", "store_id"]).sum()
)

sales[sales["temp_high_c"].isna()]
# Investigate store coverage
st.header("Historical Store Coverage")

coverage = sales.groupby("store_name").agg(
    first_date=("date", "min"),
    last_date=("date", "max"),
    observations=("date", "count"),
    open_days=("open", "sum")
)

st.dataframe(coverage)
st.code(coverage.to_string())


# Final validation checks
st.header("Final Validation Checks")

# 1. Examine missing sales records
st.subheader("Missing Business Records")

st.code(
    missing_outcomes[
        ["date", "store_name", "open"] + outcome_columns
    ].to_string(index=False)
)

# 2. Check temperature recovery
st.subheader("Temperature Recovery")

daily_temperature = sales.groupby("date")[
    "temp_high_c"
].transform("mean")

recoverable = (
    sales["temp_high_c"].isna()
    & daily_temperature.notna()
)

st.write("Recoverable temperatures:", recoverable.sum())

st.write(
    "Remaining missing temperatures:",
    sales["temp_high_c"].isna().sum() - recoverable.sum()
)

# 3. Verify sales components
st.subheader("Sales Consistency")

components = sales[
    ["coffee_sales", "ice_cream_sales", "food_sales"]
].sum(axis=1, min_count=3)

difference = (components - sales["total_sales"]).abs()

st.write(
    "Discrepancies greater than $0.01:",
    (difference > 0.010001).sum()
)

st.write("Maximum discrepancy:", difference.max())

# 4. Verify closed-day activity
st.subheader("Closed-Day Consistency")

closed_days = sales[sales["open"] == 0]

st.write(
    "Closed days with nonzero sales:",
    closed_days["total_sales"].dropna().ne(0).sum()
)

st.write(
    "Closed days with nonzero customers:",
    closed_days["customers"].dropna().ne(0).sum()
)

st.write(
    "Closed days with nonzero staff hours:",
    closed_days["staff_hours"].dropna().ne(0).sum()
)