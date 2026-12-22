from forecast_engine import (
    generate_2026_forecast,
    get_model_performance,
    VALIDATION_MAPE
)

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px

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
# 6A. Performance metric calculations
# -----------------------------------

def calculate_kpis(df):

    # Aggregate business outcomes
    total_sales = df["total_sales"].sum(min_count=1)
    total_customers = df["customers"].sum(min_count=1)

    # Valid observations for spending per customer
    spending_data = df.dropna(
        subset=["total_sales", "customers"]
    )

    spending_sales = spending_data["total_sales"].sum()
    spending_customers = spending_data["customers"].sum()

    # Valid observations for labour productivity
    labour_data = df.dropna(
        subset=["customers", "staff_hours"]
    )

    labour_customers = labour_data["customers"].sum()
    labour_hours = labour_data["staff_hours"].sum()

    # Calculate aggregate ratios
    sales_per_customer = (
        spending_sales / spending_customers
        if spending_customers > 0
        else np.nan
    )

    customers_per_staff_hour = (
        labour_customers / labour_hours
        if labour_hours > 0
        else np.nan
    )

    return {
        "total_sales": total_sales,
        "total_customers": total_customers,
        "sales_per_customer": sales_per_customer,
        "customers_per_staff_hour": customers_per_staff_hour
    }


current_kpis = calculate_kpis(filtered_sales)

# -----------------------------------
# 6B. Year-over-year comparison
# -----------------------------------

previous_start = (
    pd.Timestamp(start_date) - pd.DateOffset(years=1)
)

previous_end = (
    pd.Timestamp(end_date) - pd.DateOffset(years=1)
)

previous_sales = sales[
    sales["store_name"].isin(selected_stores)
    & (sales["date"] >= previous_start)
    & (sales["date"] <= previous_end)
].copy()

previous_kpis = calculate_kpis(previous_sales)

# Check whether the comparison period
# falls within available historical data
comparison_available = (
    previous_start >= pd.Timestamp(earliest_date)
    and previous_end <= pd.Timestamp(latest_date)
    and not previous_sales.empty
)


def calculate_yoy(current, previous):

    if pd.isna(current) or pd.isna(previous):
        return np.nan

    if previous == 0:
        return np.nan

    return ((current - previous) / previous) * 100


yoy_changes = {
    key: (
        calculate_yoy(
            current_kpis[key],
            previous_kpis[key]
        )
        if comparison_available
        else np.nan
    )
    for key in current_kpis
}




# -----------------------------------
# 7. Performance overview
# -----------------------------------

st.title("Gull & Grind")
st.subheader("Performance Overview")

st.caption(
    f"{start_date:%B %d, %Y} to "
    f"{end_date:%B %d, %Y}"
)

if filtered_sales.empty:

    st.warning(
        "No observations match your selected filters."
    )

else:

    # Format KPI values
    def format_value(value, format_spec):

        if pd.isna(value):
            return "Unavailable"

        return format(value, format_spec)

    # Format year-over-year changes
    def format_delta(key):

        value = yoy_changes[key]

        if pd.isna(value):
            return None

        return f"{value:+.1f}% YoY"

    # Create four KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total sales",
        (
            f"${current_kpis['total_sales']:,.2f}"
            if pd.notna(current_kpis["total_sales"])
            else "Unavailable"
        ),
        format_delta("total_sales"),
        border=True
    )

    col2.metric(
        "Total customers",
        format_value(
            current_kpis["total_customers"], ",.0f"
        ),
        format_delta("total_customers"),
        border=True
    )

    col3.metric(
        "Sales per customer",
        (
            f"${current_kpis['sales_per_customer']:,.2f}"
            if pd.notna(current_kpis["sales_per_customer"])
            else "Unavailable"
        ),
        format_delta("sales_per_customer"),
        border=True
    )

    col4.metric(
        "Customers per staff hour",
        format_value(
            current_kpis["customers_per_staff_hour"],
            ",.2f"
        ),
        format_delta("customers_per_staff_hour"),
        border=True
    )

    # Explain the comparison period
    if comparison_available:

        st.caption(
            f"Compared with {previous_start:%B %d, %Y} "
            f"to {previous_end:%B %d, %Y}."
        )

        # Identify stores without full prior-period coverage
        incomplete_stores = stores[
            stores["store_name"].isin(selected_stores)
            & (stores["opened"] > previous_start)
        ]

        if not incomplete_stores.empty:

            st.info(
                "Year-over-year comparisons may reflect "
                "store openings as well as changes in "
                "existing store performance."
            )

    else:

        st.caption(
            "Year-over-year comparisons are unavailable "
            "because complete historical comparison "
            "data are not available."
        )

    st.divider()

    # Report missing business observations
    missing_records = filtered_sales[
        filtered_sales["total_sales"].isna()
    ]

    if not missing_records.empty:

        st.caption(
            f"{len(missing_records)} store-day records "
            "contain missing sales data. Missing values "
            "are excluded rather than treated as zero."
        )

    with st.expander("View underlying data"):

        st.dataframe(filtered_sales)

# -----------------------------------
# 8. Store-level performance
# -----------------------------------

store_performance = (
    filtered_sales
    .groupby("store_id")[measure_column]
    .sum(min_count=1)
    .reset_index()
)

store_performance = stores[
    stores["store_name"].isin(selected_stores)
].merge(
    store_performance,
    on="store_id",
    how="left"
)

store_performance = store_performance.sort_values(
    measure_column,
    ascending=False
)

# Temporary validation
st.subheader("Store Performance Validation")
st.dataframe(store_performance)
# -----------------------------------
# 8B. Store performance visualization
# -----------------------------------

st.subheader("Store Performance")

unit = (
    "Customers"
    if selected_measure == "Customers"
    else "CAD"
)

fig = px.bar(
    store_performance,
    x=measure_column,
    y="store_name",
    orientation="h",
    title=f"{selected_measure} by Location",
    labels={
        measure_column: f"{selected_measure} ({unit})",
        "store_name": "Store location"
    },
    hover_data=["store_type", "seats"]
)

fig.update_layout(
    yaxis={"categoryorder": "total ascending"},
    showlegend=False
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    f"Compare {selected_measure.lower()} across selected "
    "locations during the reporting period."
)
# -----------------------------------
# 8C. Geographic performance overview
# -----------------------------------

st.subheader("Geographic Overview")

if store_performance.empty:

    st.info("Select at least one store to view the map.")

else:

    map_data = store_performance.copy()

    # Format performance values for map hover
    map_data["Performance"] = map_data[measure_column].apply(
        lambda value: (
            "Unavailable"
            if pd.isna(value)
            else (
                f"{value:,.0f}"
                if selected_measure == "Customers"
                else f"${value:,.2f}"
            )
        )
    )

    map_fig = px.scatter_map(
        map_data,
        lat="latitude",
        lon="longitude",
        hover_name="store_name",
        hover_data={
            "Performance": True,
            "store_type": True,
            "seats": True,
            "latitude": False,
            "longitude": False
        },
        color="store_type",
        labels={
            "store_type": "Store type",
            "seats": "Seating capacity",
            "Performance": selected_measure
        },
               center={
            "lat": map_data["latitude"].mean(),
            "lon": map_data["longitude"].mean()
        },
        zoom=11 if len(map_data) == 1 else 9,
        height=450,
        map_style="carto-positron"
    )

    map_fig.update_traces(marker={"size": 16})

    map_fig.update_layout(
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        legend_title_text="Store type"
    )

    st.plotly_chart(
        map_fig,
        use_container_width=True
    )

    st.caption(
        f"Explore store locations and their "
        f"{selected_measure.lower()} during the "
        "selected reporting period."
    )
# -----------------------------------
# 9. Historical performance trends
# -----------------------------------

st.subheader("Historical Performance")

col1, col2 = st.columns(2)

with col1:

    trend_frequency = st.radio(
        "Reporting frequency",
        ["Daily", "Weekly", "Monthly"],
        index=2,
        horizontal=True
    )

with col2:

    trend_view = st.radio(
        "Performance breakdown",
        ["Combined", "By location"],
        horizontal=True
    )

trend_data = filtered_sales.copy()

if trend_frequency == "Daily":

    trend_data["period"] = trend_data["date"]

elif trend_frequency == "Weekly":

    trend_data["period"] = trend_data["week_start"]

else:

    trend_data["period"] = (
        trend_data["date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

grouping_columns = ["period"]

if trend_view == "By location":

    grouping_columns.append("store_name")

trend_summary = (
    trend_data
    .groupby(grouping_columns)[measure_column]
    .sum(min_count=1)
    .reset_index()
)

# -----------------------------------
# 9B. Historical trend visualization
# -----------------------------------

if trend_summary.empty:

    st.info("No data available for the selected filters.")

else:

    trend_fig = px.line(
        trend_summary,
        x="period",
        y=measure_column,
        color=(
            "store_name"
            if trend_view == "By location"
            else None
        ),
        title=f"{trend_frequency} {selected_measure.lower()}",
        labels={
            "period": "Date",
            measure_column: (
                "Customers"
                if selected_measure == "Customers"
                else f"{selected_measure} (CAD)"
            ),
            "store_name": "Store location"
        },
        markers=trend_frequency != "Daily"
    )

    trend_fig.update_layout(
        hovermode="x unified",
        height=450
    )

    trend_fig.update_traces(
        connectgaps=False
    )

    st.plotly_chart(
        trend_fig,
        use_container_width=True
    )

    st.caption(
        f"Explore {trend_frequency.lower()} changes in "
        f"{selected_measure.lower()} across the "
        "selected reporting period."
    )

    if trend_frequency != "Daily":

        st.caption(
            "Weeks or months at the boundaries of the "
            "reporting period may be incomplete."
        )
# -----------------------------------
# 10. Demand patterns and seasonality
# -----------------------------------

st.subheader("Demand Patterns & Seasonality")

pattern_options = {
    "Day of the week": "weekday",
    "Month": "month_name",
    "Holiday": "holiday",
    "Festival or event": "event",
    "Brock academic calendar": "brock_session"
}

selected_pattern = st.selectbox(
    "Analyze demand by",
    options=list(pattern_options.keys())
)

pattern_column = pattern_options[selected_pattern]

pattern_view = st.radio(
    "Demand breakdown",
    ["Combined", "By location"],
    horizontal=True
)

pattern_data = open_sales.copy()

pattern_groups = [pattern_column]

if pattern_view == "By location":

    pattern_groups.append("store_name")

pattern_summary = (
    pattern_data
    .groupby(pattern_groups)
    .agg(
        average_performance=(measure_column, "mean"),
        valid_observations=(measure_column, "count"),
        open_days=(measure_column, "size")
    )
    .reset_index()
)

# Temporary validation
# -----------------------------------
# 10B. Demand patterns visualization
# -----------------------------------

category_orders = {}

if selected_pattern == "Day of the week":

    category_orders[pattern_column] = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

elif selected_pattern == "Month":

    category_orders[pattern_column] = [
        "January", "February", "March",
        "April", "May", "June",
        "July", "August", "September",
        "October", "November", "December"
    ]

if pattern_summary.empty:

    st.info("No open store-days match the selected filters.")

else:

    pattern_fig = px.bar(
        pattern_summary,
        x=pattern_column,
        y="average_performance",
        color=(
            "store_name"
            if pattern_view == "By location"
            else None
        ),
        barmode="group",
        category_orders=category_orders,
        title=f"Average {selected_measure.lower()} by {selected_pattern.lower()}",
        labels={
            pattern_column: selected_pattern,
            "average_performance": (
                "Customers per open day"
                if selected_measure == "Customers"
                else f"{selected_measure} per open day (CAD)"
            ),
            "store_name": "Store location",
            "valid_observations": "Valid observations",
            "open_days": "Recorded open store-days"
        },
        hover_data=[
            "valid_observations",
            "open_days"
        ]
    )

    pattern_fig.update_layout(
        height=450,
        xaxis_type="category"
    )

    st.plotly_chart(
        pattern_fig,
        use_container_width=True
    )

    st.caption(
        f"Compare average {selected_measure.lower()} "
        f"per open store-day across "
        f"{selected_pattern.lower()} categories."
    )

    st.caption(
        "Closed days and missing performance values "
        "are excluded from the averages."
    )

# -----------------------------------
# 11. Weather and demand
# -----------------------------------

st.subheader("Weather & Demand")

# Retain valid temperature and performance observations
temperature_data = open_sales.dropna(
    subset=["temp_high_c", measure_column]
).copy()

if temperature_data.empty:

    st.info(
        "No valid temperature observations "
        "match the selected filters."
    )

else:

    temperature_fig = px.scatter(
        temperature_data,
        x="temp_high_c",
        y=measure_column,
        color="store_name",
        facet_col="store_name",
        facet_col_wrap=2,
        title=f"Temperature and {selected_measure.lower()}",
        labels={
            "temp_high_c": "Daily high temperature (°C)",
            measure_column: (
                "Customers"
                if selected_measure == "Customers"
                else f"{selected_measure} (CAD)"
            ),
            "store_name": "Store location"
        },
        hover_data=["date", "weather"],
        opacity=0.5
    )

    temperature_fig.for_each_annotation(
        lambda a: a.update(
            text=a.text.split("=")[-1]
        )
    )

    temperature_fig.update_layout(
        height=320 * (
            (temperature_data["store_name"].nunique() + 1) // 2
        ),
        showlegend=False
    )

    st.plotly_chart(
        temperature_fig,
        use_container_width=True
    )

    st.caption(
        f"Examine how daily temperature relates to "
        f"{selected_measure.lower()} at each location."
    )

    st.caption(
        "Only open store-days with valid temperature "
        "and performance observations are included."
    )
    
    
# -----------------------------------
# 11B. Rain versus dry days
# -----------------------------------

rain_data = open_sales[
    open_sales["weather"].isin(
        ["sunny", "cloudy", "rain"]
    )
].copy()

rain_data["weather_condition"] = np.where(
    rain_data["weather"] == "rain",
    "Rainy",
    "Dry"
)

rain_summary = (
    rain_data
    .groupby(["store_name", "weather_condition"])
    .agg(
        average_performance=(measure_column, "mean"),
        valid_observations=(measure_column, "count")
    )
    .reset_index()
)

if rain_summary.empty:

    st.info("No valid rain or dry-day observations.")

else:

    rain_fig = px.bar(
        rain_summary,
        x="store_name",
        y="average_performance",
        color="weather_condition",
        barmode="group",
        title=f"Average {selected_measure.lower()}: Rainy vs Dry Days",
        labels={
            "store_name": "Store location",
            "weather_condition": "Weather condition",
            "average_performance": (
                "Customers per open day"
                if selected_measure == "Customers"
                else f"{selected_measure} per open day (CAD)"
            ),
            "valid_observations": "Valid observations"
        },
        hover_data=["valid_observations"],
        color_discrete_map={
            "Rainy": "#6485A6",
            "Dry": "#D6AD60"
        }
    )

    rain_fig.update_layout(height=400)

    st.plotly_chart(
        rain_fig,
        use_container_width=True
    )

    st.caption(
        f"Compare average {selected_measure.lower()} "
        "on rainy and dry operating days at each location."
    )

    st.caption(
        "Dry days include sunny and cloudy weather. "
        "Snow days are excluded from this comparison."
    )

    # -----------------------------------
# 12. Operational efficiency
# -----------------------------------

st.subheader("Operational Efficiency")

efficiency_options = {
    "Sales per customer": "sales_per_customer",
    "Customers per staff hour": "customers_per_staff_hour"
}

selected_efficiency = st.radio(
    "Efficiency measure",
    options=list(efficiency_options.keys()),
    horizontal=True
)

efficiency_column = efficiency_options[selected_efficiency]

efficiency_records = []

for store_name, store_data in open_sales.groupby("store_name"):

    store_kpis = calculate_kpis(store_data)

    efficiency_records.append({
        "store_name": store_name,
        "sales_per_customer": store_kpis["sales_per_customer"],
        "customers_per_staff_hour": store_kpis["customers_per_staff_hour"]
    })

efficiency_summary = pd.DataFrame(efficiency_records)

if efficiency_summary.empty:

    st.info("No open store-days match the selected filters.")

else:

    efficiency_summary = efficiency_summary.sort_values(
        efficiency_column,
        ascending=False
    )

    efficiency_fig = px.bar(
        efficiency_summary,
        x=efficiency_column,
        y="store_name",
        orientation="h",
        title=f"{selected_efficiency} by Location",
        labels={
            efficiency_column: (
                "Sales per customer (CAD)"
                if selected_efficiency == "Sales per customer"
                else "Customers per staff hour"
            ),
            "store_name": "Store location"
        }
    )

    efficiency_fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        height=350
    )

    st.plotly_chart(
        efficiency_fig,
        use_container_width=True
    )

    st.caption(
        f"Compare {selected_efficiency.lower()} "
        "across locations during the selected reporting period."
    )
    # -----------------------------------
# 12B. Promotional performance
# -----------------------------------

st.subheader("Promotional Performance")

promo_data = open_sales.dropna(
    subset=[measure_column, "promo"]
).copy()

promo_summary = (
    promo_data
    .groupby(["store_name", "weekday", "promo"])
    .agg(
        average_performance=(measure_column, "mean"),
        observations=(measure_column, "count")
    )
    .reset_index()
)

promo_summary["Promotion"] = promo_summary["promo"].map({
    0: "Ordinary day",
    1: "Promotional day"
})


# -----------------------------------
# 12C. Promotional performance visualization
# -----------------------------------

ordinary_days = promo_summary[
    promo_summary["promo"] == 0
].copy()

promotional_days = promo_summary[
    promo_summary["promo"] == 1
].copy()

promo_comparison = ordinary_days.merge(
    promotional_days,
    on=["store_name", "weekday"],
    suffixes=("_ordinary", "_promo")
)

promo_comparison["promo_difference_pct"] = (
    (
        promo_comparison["average_performance_promo"]
        / promo_comparison["average_performance_ordinary"]
        .replace(0, np.nan)
    ) - 1
) * 100

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

promo_heatmap = promo_comparison.pivot(
    index="store_name",
    columns="weekday",
    values="promo_difference_pct"
).reindex(
    index=selected_stores,
    columns=weekday_order
)

if not promo_heatmap.notna().any().any():

    st.info(
        "Insufficient comparable promotional "
        "and ordinary days."
    )

else:

    promo_fig = px.imshow(
        promo_heatmap,
        text_auto="+.1f",
        aspect="auto",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        title=f"Promotional Difference in {selected_measure}",
        labels={
            "x": "Day of the week",
            "y": "Store location",
            "color": "Difference (%)"
        }
    )

    promo_fig.update_layout(height=350)

    st.plotly_chart(
        promo_fig,
        use_container_width=True
    )

    st.caption(
        "Percentage difference in average performance "
        "between promotional and ordinary days at the "
        "same store and on the same weekday."
    )

    st.caption(
        "Blank cells indicate insufficient comparable "
        "observations or a zero ordinary-day average. "
        "Differences do not establish a causal effect."
    )

    with st.expander("View promotional comparison data"):

        st.dataframe(
            promo_comparison[[
                "store_name",
                "weekday",
                "average_performance_ordinary",
                "average_performance_promo",
                "observations_ordinary",
                "observations_promo",
                "promo_difference_pct"
            ]],
            hide_index=True
        )

# -----------------------------------
# 13. 2026 Sales Outlook
# -----------------------------------

st.divider()

st.header("2026 Sales Outlook")

st.caption(
    "Explore projected sales and the potential "
    "impact of changing weather conditions."
)

temperature_shift = st.slider(
    "Temperature scenario",
    min_value=-5.0,
    max_value=5.0,
    value=0.0,
    step=0.5,
    format="%+.1f °C",
    help=(
        "Adjust daily high temperatures relative "
        "to historical monthly averages."
    )
)

if temperature_shift == 0:

    st.caption("Scenario: Typical historical weather")

elif temperature_shift > 0:

    st.caption(
        f"Scenario: {temperature_shift:.1f}°C warmer "
        "than typical conditions"
    )

else:

    st.caption(
        f"Scenario: {abs(temperature_shift):.1f}°C cooler "
        "than typical conditions"
    )


@st.cache_data
def load_forecast_scenario(temperature_shift):

    return generate_2026_forecast(
        temperature_shift
    )


baseline_forecast = load_forecast_scenario(0.0)

scenario_forecast = load_forecast_scenario(
    temperature_shift
)

# Apply global store selection

baseline_selected = baseline_forecast[
    baseline_forecast["store_name"].isin(
        selected_stores
    )
].copy()

scenario_selected = scenario_forecast[
    scenario_forecast["store_name"].isin(
        selected_stores
    )
].copy()

actual_2025 = sales[
    (sales["year"] == 2025)
    & sales["store_name"].isin(selected_stores)
].copy()

# Forecast performance indicators

if scenario_selected.empty:

    st.warning(
        "Select at least one store to view forecasts."
    )

else:

    projected_sales = (
        scenario_selected["forecast_total_sales"].sum()
    )

    baseline_sales = (
        baseline_selected["forecast_total_sales"].sum()
    )

    actual_sales_2025 = (
        actual_2025["total_sales"].sum(min_count=1)
    )

    projected_growth = (
        (projected_sales / actual_sales_2025 - 1) * 100
        if actual_sales_2025 > 0
        else np.nan
    )

    weather_impact = projected_sales - baseline_sales

    weather_impact_pct = (
        (projected_sales / baseline_sales - 1) * 100
        if baseline_sales > 0
        else np.nan
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "2026 projected sales",
        f"${projected_sales:,.0f}",
        border=True
    )

    col2.metric(
        "Projected annual growth",
        (
            f"{projected_growth:+.1f}%"
            if pd.notna(projected_growth)
            else "N/A"
        ),
        border=True
    )

    col3.metric(
        "Weather scenario impact",
        f"${weather_impact:+,.0f}",
        delta=(
            f"{weather_impact_pct:+.1f}%"
            if pd.notna(weather_impact_pct)
            else None
        ),
        border=True
    )

    col4.metric(
        "Company-wide validation MAPE",
        f"{VALIDATION_MAPE:.2f}%",
        help=(
            "Average absolute percentage error "
            "across store-weeks in 2025 validation."
        ),
        border=True
    )

    st.caption(
        "Forecasts cover the full 2026 calendar year "
        "for the selected locations and include the "
        "scheduled 3% price increase from April 1. "
        "Weather scenarios are conditional estimates."
    )

# -----------------------------------
# 14. Forecast comparison and analysis
# -----------------------------------

if not scenario_selected.empty:

    st.subheader("Historical Performance & Future Outlook")

    forecast_frequency = st.radio(
        "Comparison frequency",
        ["Weekly", "Monthly"],
        index=1,
        horizontal=True,
        key="forecast_frequency"
    )

    # Align 2025 and 2026 by reporting period

    historical_comparison = actual_2025.copy()

    future_comparison = scenario_selected.copy()

    if forecast_frequency == "Monthly":

        historical_comparison["period"] = (
            historical_comparison["date"].dt.month
        )

        future_comparison["period"] = (
            future_comparison["date"].dt.month
        )

        period_label = "Month"

    else:

        historical_comparison["period"] = (
            historical_comparison["date"]
            .dt.isocalendar().week.astype(int)
        )

        future_comparison["period"] = (
            future_comparison["date"]
            .dt.isocalendar().week.astype(int)
        )

        # Keep year-end dates in their calendar year

        for df in [
            historical_comparison,
            future_comparison
        ]:

            year_end_mask = (
                (df["date"].dt.month == 12)
                & (df["period"] == 1)
            )

            df.loc[year_end_mask, "period"] = 53

        period_label = "Week"

    historical_totals = (
        historical_comparison
        .groupby("period")["total_sales"]
        .sum(min_count=1)
        .reset_index(name="Sales")
    )

    historical_totals["Series"] = "2025 actual"

    forecast_totals = (
        future_comparison
        .groupby("period")["forecast_total_sales"]
        .sum(min_count=1)
        .reset_index(name="Sales")
    )

    forecast_totals["Series"] = "2026 forecast"

    comparison_chart_data = pd.concat(
        [historical_totals, forecast_totals],
        ignore_index=True
    )

    fig_forecast = px.line(
        comparison_chart_data,
        x="period",
        y="Sales",
        color="Series",
        line_dash="Series",
        markers=True,
        title="2025 Actual Sales vs. 2026 Forecast",
        labels={
            "period": period_label,
            "Sales": "Total sales (CAD)"
        },
        color_discrete_map={
            "2025 actual": "#64748B",
            "2026 forecast": "#438579"
        }
    )

    fig_forecast.update_layout(
        hovermode="x unified",
        legend_title_text="",
        height=420
    )

    fig_forecast.update_yaxes(
        tickprefix="$",
        tickformat=",.0f"
    )

    if forecast_frequency == "Monthly":

        fig_forecast.update_xaxes(
            tickmode="array",
            tickvals=list(range(1, 13)),
            ticktext=[
                "Jan", "Feb", "Mar", "Apr",
                "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"
            ]
        )

    st.plotly_chart(
        fig_forecast,
        use_container_width=True
    )

    st.caption(
        "Compare historical sales with projected "
        "2026 performance under the selected weather "
        "scenario. Weekly boundary periods may contain "
        "different numbers of days."
    )

    # -----------------------------------
    # 15. Forecast performance by location
    # -----------------------------------

    st.subheader("Location Outlook")

    store_actuals = (
        actual_2025.groupby("store_name")
        ["total_sales"]
        .sum(min_count=1)
        .rename("2025 actual")
    )

    store_baseline = (
        baseline_selected.groupby("store_name")
        ["forecast_total_sales"]
        .sum()
        .rename("2026 baseline")
    )

    store_scenario = (
        scenario_selected.groupby("store_name")
        ["forecast_total_sales"]
        .sum()
        .rename("2026 scenario")
    )

    location_outlook = pd.concat(
        [
            store_actuals,
            store_baseline,
            store_scenario
        ],
        axis=1
    ).reset_index()

    location_outlook["Projected growth (%)"] = (
        (
            location_outlook["2026 scenario"]
            / location_outlook["2025 actual"]
            .replace(0, np.nan)
        ) - 1
    ) * 100

    location_outlook["Weather impact"] = (
        location_outlook["2026 scenario"]
        - location_outlook["2026 baseline"]
    )

    location_outlook = location_outlook.sort_values(
        "2026 scenario",
        ascending=False
    )

    location_chart_data = location_outlook.melt(
        id_vars="store_name",
        value_vars=[
            "2025 actual",
            "2026 scenario"
        ],
        var_name="Series",
        value_name="Sales"
    )

    fig_location_outlook = px.bar(
        location_chart_data,
        x="Sales",
        y="store_name",
        color="Series",
        barmode="group",
        orientation="h",
        title="Annual Sales Outlook by Location",
        labels={
            "Sales": "Annual sales (CAD)",
            "store_name": "Location"
        },
        color_discrete_map={
            "2025 actual": "#64748B",
            "2026 scenario": "#438579"
        }
    )

    fig_location_outlook.update_layout(
        legend_title_text="",
        height=400,
        yaxis={"autorange": "reversed"}
    )

    fig_location_outlook.update_xaxes(
        tickprefix="$",
        tickformat=",.0f"
    )

    st.plotly_chart(
        fig_location_outlook,
        use_container_width=True
    )

    st.caption(
        "Compare projected annual revenue across "
        "locations and identify where the selected "
        "weather scenario has the greatest impact."
    )

    st.dataframe(
        location_outlook.rename(
            columns={"store_name": "Location"}
        ),
        hide_index=True,
        use_container_width=True,
        column_config={
            "2025 actual": st.column_config.NumberColumn(
                format="$%.2f"
            ),
            "2026 baseline": st.column_config.NumberColumn(
                format="$%.2f"
            ),
            "2026 scenario": st.column_config.NumberColumn(
                format="$%.2f"
            ),
            "Projected growth (%)":
                st.column_config.NumberColumn(
                    format="%.2f%%"
                ),
            "Weather impact":
                st.column_config.NumberColumn(
                    format="$%.2f"
                )
        }
    )

    # -----------------------------------
    # 16. Detailed forecast table
    # -----------------------------------

    st.subheader("Forecast Details")

    forecast_table = scenario_selected.copy()

    forecast_table["period"] = (
        future_comparison["period"]
    )

    forecast_table = (
        forecast_table.groupby(
            ["store_name", "period"]
        )
        .agg(
            projected_sales=(
                "forecast_total_sales", "sum"
            ),
            open_days=("open", "sum")
        )
        .reset_index()
    )

    forecast_table["Average open-day sales"] = (
        forecast_table["projected_sales"]
        / forecast_table["open_days"]
        .replace(0, np.nan)
    )

    forecast_table = forecast_table.rename(
        columns={
            "store_name": "Location",
            "period": period_label,
            "projected_sales": "Projected sales",
            "open_days": "Open days"
        }
    )

    st.dataframe(
        forecast_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Projected sales":
                st.column_config.NumberColumn(
                    format="$%.2f"
                ),
            "Average open-day sales":
                st.column_config.NumberColumn(
                    format="$%.2f"
                )
        }
    )

    # Download scenario-specific daily predictions

    download_forecast = scenario_selected[[
        "date",
        "store_id",
        "forecast_total_sales"
    ]].copy()

    download_forecast["date"] = (
        download_forecast["date"]
        .dt.strftime("%Y-%m-%d")
    )

    download_forecast["forecast_total_sales"] = (
        download_forecast["forecast_total_sales"]
        .round(2)
    )

    download_forecast = download_forecast.sort_values(
        ["date", "store_id"]
    )

    st.download_button(
        label="Download selected forecast",
        data=download_forecast.to_csv(index=False),
        file_name=(
            f"gull_grind_forecast_2026_"
            f"{temperature_shift:+.1f}C.csv"
        ),
        mime="text/csv",
        key="download_forecast"
    )

    st.caption(
        "The download reflects your selected locations "
        "and weather scenario. It does not overwrite "
        "the original baseline forecast file."
    )

    # -----------------------------------
    # 17. Forecast reliability
    # -----------------------------------

    st.subheader("Forecast Reliability")

    model_performance = get_model_performance()

    model_performance = model_performance[
        model_performance["Store"].isin(
            selected_stores
        )
    ]

    st.dataframe(
        model_performance,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Historical R-squared":
                st.column_config.NumberColumn(
                    "Historical R²",
                    format="%.3f"
                ),
            "Validation MAPE (%)":
                st.column_config.NumberColumn(
                    format="%.2f%%"
                ),
            "Validation bias (%)":
                st.column_config.NumberColumn(
                    format="%.2f%%"
                )
        }
    )

    st.caption(
        "Historical R² describes how closely a method "
        "matches historical sales. Validation MAPE "
        "measures average absolute weekly forecast "
        "error on 2025 observations. Lower MAPE "
        "indicates better forecasting performance."
    )

    with st.expander("How are these forecasts calculated?"):

        st.markdown("""
        **Model development**

        Eight forecasting approaches were evaluated
        using 2022–2024 training data and 2025
        validation data.

        The final store-specific approach achieved
        a company-wide weekly validation MAPE
        of 12.25%.

        **Selected forecasting methods**

        - Downtown St. Catharines and Port Dalhousie
          use historical average sales for the same
          month and weekday.
        - Brock University, Niagara-on-the-Lake and
          Clifton Hill use sales from 52 weeks earlier.
        - Regression predictions provide a fallback
          when comparable historical observations
          are unavailable.

        Selected models were refitted using all
        available historical data through 2025.

        **Weather scenarios**

        Typical weather is represented by historical
        monthly average temperatures and precipitation.

        Store-specific regressions estimate incremental
        changes in sales associated with changes
        in temperature.

        The temperature slider adjusts daily high
        temperatures while holding precipitation
        and calendar conditions constant.

        **Business assumptions**

        - Closed locations generate zero sales.
        - Missing historical sales are not treated
          as zero.
        - The scheduled April 1, 2026 price increase
          is applied once as a 3% increase in revenue,
          assuming unchanged purchase quantities.

        **Limitations**

        - Model selection and validation use the
          same 2025 observations.
        - Historical R² calculations differ in sample
          coverage across forecasting methods.
        - All selected models underestimated aggregate
          sales during validation.
        - Weather effects represent estimated
          associations, not proven causal effects.
        - Seasonal and previous-year forecasts retain
          historical weather influences in their
          baseline predictions.
        - Clifton Hill has a shorter historical record
          and greater forecasting uncertainty.

        Forecasts should support business planning,
        rather than be interpreted as guaranteed
        future sales.
        """)

# -----------------------------------
# 18. About the Data
# -----------------------------------

st.divider()

st.header("About the Data")

st.caption(
    "Data coverage, quality and analytical methodology."
)

# Dataset coverage

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical store-days",
    f"{len(sales):,}",
    border=True
)

col2.metric(
    "Store locations",
    f"{len(stores):,}",
    border=True
)

col3.metric(
    "2026 calendar records",
    f"{len(calendar):,}",
    border=True
)

st.markdown("""
The dashboard uses three supplied datasets representing
the operations of Gull & Grind across five Niagara locations.

All monetary values are expressed in Canadian dollars.
The datasets represent a simulated business environment.
""")

dataset_summary = pd.DataFrame({
    "Dataset": [
        "Historical daily sales",
        "Store information",
        "2026 operating calendar"
    ],
    "Coverage": [
        (
            f"{sales['date'].min():%b %Y} – "
            f"{sales['date'].max():%b %Y}"
        ),
        "All five locations",
        "January – December 2026"
    ],
    "Records": [
        len(sales),
        len(stores),
        len(calendar)
    ],
    "Purpose": [
        "Historical performance and model estimation",
        "Location characteristics and mapping",
        "Future operating schedules and forecasting"
    ]
})

st.dataframe(
    dataset_summary,
    hide_index=True,
    use_container_width=True
)

# Historical coverage by location

st.subheader("Historical Coverage by Location")

coverage = (
    sales.groupby("store_name")
    .agg(
        first_record=("date", "min"),
        last_record=("date", "max"),
        recorded_days=("date", "count"),
        open_days=("open", "sum")
    )
    .reset_index()
)

coverage["closed_days"] = (
    coverage["recorded_days"]
    - coverage["open_days"]
)

coverage = coverage.rename(columns={
    "store_name": "Location",
    "first_record": "First record",
    "last_record": "Last record",
    "recorded_days": "Recorded days",
    "open_days": "Open days",
    "closed_days": "Closed days"
})

st.dataframe(
    coverage,
    hide_index=True,
    use_container_width=True,
    column_config={
        "First record": st.column_config.DateColumn(
            format="YYYY-MM-DD"
        ),
        "Last record": st.column_config.DateColumn(
            format="YYYY-MM-DD"
        )
    }
)

st.caption(
    "Locations have different operating schedules "
    "and historical coverage. Clifton Hill opened "
    "in May 2024, while Port Dalhousie operates "
    "seasonally."
)

# Data quality

st.subheader("Data Quality")

missing_sales = sales[
    (sales["open"] == 1)
    & sales["total_sales"].isna()
]

missing_temperature = sales[
    sales["temp_high_c"].isna()
]

duplicate_records = sales.duplicated(
    subset=["date", "store_id"]
).sum()

quality_summary = pd.DataFrame({
    "Quality check": [
        "Missing sales on open days",
        "Missing temperature records",
        "Duplicate historical store-days",
        "Recorded closed days"
    ],
    "Records": [
        len(missing_sales),
        len(missing_temperature),
        duplicate_records,
        int((sales["open"] == 0).sum())
    ],
    "Treatment": [
        "Excluded from calculations requiring sales",
        "Excluded from temperature-dependent analysis",
        "Checked during data validation",
        "Retained as genuine zero-activity days"
    ]
})

st.dataframe(
    quality_summary,
    hide_index=True,
    use_container_width=True
)

with st.expander("View missing sales observations"):

    st.dataframe(
        missing_sales[[
            "date",
            "store_name",
            "customers",
            "total_sales",
            "staff_hours"
        ]],
        hide_index=True,
        use_container_width=True
    )

# Analytical definitions

st.subheader("How Performance Is Measured")

with st.expander("Performance indicators"):

    st.markdown("""
    **Total sales**

    Combined revenue from coffee, ice cream and food.

    **Customers**

    Recorded customer transactions.

    **Sales per customer**

    Total recorded sales divided by the corresponding
    number of customers.

    **Customers per staff hour**

    Total recorded customers divided by the corresponding
    paid staff hours.

    **Year-over-year change**

    Percentage change relative to the equivalent
    calendar period in the previous year.

    Ratio-based indicators use aggregated numerators
    and denominators rather than simple averages
    of daily ratios.
    """)

with st.expander("Data treatment and comparability"):

    st.markdown("""
    - Average daily performance is calculated using
      open days with available observations.

    - Missing observations are not replaced with zero.

    - Closed days are retained as genuine zero-activity
      observations.

    - Records before a location opened are not
      interpreted as missing observations.

    - Missing holiday and event labels indicate
      that no holiday or event was recorded.

    - Observations with zero denominators are excluded
      from the relevant ratio calculations.

    - Year-over-year growth may reflect changes
      in the number of operating locations.

    - Rain comparisons exclude snow days.
    """)

with st.expander("Interpretation and limitations"):

    st.markdown("""
    Historical relationships are descriptive and
    should not automatically be interpreted as causal.

    Differences in performance may reflect seasonality,
    location characteristics, weather, promotions,
    academic schedules or other unobserved factors.

    Promotion comparisons control for location and
    weekday but do not isolate the causal effect
    of promotions.

    Historical data are available through December 2025.
    The dashboard does not currently receive live
    transaction data.

    Forecasts are conditional estimates based on
    historical observations and the supplied 2026
    operating calendar.
    """)

st.caption(
    "Source: Gull & Grind supplied business datasets."
)
