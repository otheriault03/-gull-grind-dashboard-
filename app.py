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
from textwrap import dedent

# -----------------------------------
# 1. Application configuration
# -----------------------------------

st.set_page_config(
    page_title="Gull & Grind | Operations Intelligence",
    page_icon="☕",
    initial_sidebar_state="collapsed",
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
    df["weekday_num"] = df["date"].dt.day_of_week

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



# Shared presentation style. Theme colours are defined in .streamlit/config.toml.
FOREST = "#203E36"
SAGE = "#438579"
SAND = "#C5A47E"
INK = "#29463D"
MUTED = "#62786E"
STORE_COLORS = {
    "Brock University Campus": "#748DAA",
    "Downtown St. Catharines": "#438579",
    "Niagara Falls Clifton Hill": "#BA896A",
    "Niagara-on-the-Lake": "#857BA7",
    "Port Dalhousie Waterfront": "#B5A05D",
}
STORE_TYPE_COLORS = {
    "campus": "#748DAA", "commuter": "#438579",
    "tourist": "#BA896A", "waterfront": "#B5A05D",
}
px.defaults.color_discrete_sequence = [
    SAGE, "#748DAA", "#BA896A", "#857BA7", "#B5A05D"
]

st.markdown("""
<style>
    .block-container {
        max-width: 1450px;
        padding-top: 2.5rem;
        padding-bottom: 2.5rem;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E7DF;
        border-radius: 16px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] { color: #62786E; }
    [data-testid="stMetricValue"] {
        color: #203E36;
        font-size: clamp(1.25rem, 2.15vw, 2rem);
    }
    [data-testid="stMetricValue"] > div {
        font-size: inherit;
    }
    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border-radius: 16px;
        border: 1px solid #E2E7DF;
        padding: 0.35rem;
        overflow: hidden;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 9px;
        padding: 0.25rem 0.35rem;
    }
    .gg-brand { letter-spacing: .06em; font-size: 1.15rem; font-weight: 700; }
    .gg-brand-sub { font-size: .82rem; color: #62786E; }
    .st-key-top_ribbon {
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #DCE4DB;
    }
    .st-key-top_ribbon [data-testid="stButtonGroup"] button {
        border-radius: 10px;
        font-weight: 600;
        white-space: normal;
    }
    .st-key-global_filter_bar {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 0.15rem;
    }
    .st-key-overview_scope {
        background: #EEF2E9;
        border-radius: 16px;
    }
    [class*="st-key-exec_"] {
        background: #FFFFFF;
        border-radius: 16px;
    }
    [class*="st-key-exec_"] [data-testid="stPlotlyChart"] {
        border: 0;
        border-radius: 0;
        padding: 0;
    }
    [class*="st-key-exec_"] [data-testid="stBaseButton-tertiary"] {
        color: #327063;
        font-weight: 600;
        padding-left: 0;
        text-align: left;
    }
</style>
""", unsafe_allow_html=True)


def render_chart(fig):
    """Apply consistent chart styling without altering the underlying values."""
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", color=INK, size=13),
        title_font=dict(size=17, color=FOREST),
        margin=dict(l=24, r=24, t=68, b=48),
        legend_title_text="",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DDE5DE",
                        font=dict(color=FOREST)),
    )
    fig.update_xaxes(gridcolor="#EDF0EB", zerolinecolor="#DDE5DE",
                     showline=False, automargin=True)
    fig.update_yaxes(gridcolor="#EDF0EB", zerolinecolor="#DDE5DE",
                     showline=False, automargin=True)
    if any(trace.type == "bar" for trace in fig.data):
        fig.update_layout(barcornerradius=6)
        fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    if any(trace.type == "scatter" and "lines" in (trace.mode or "") for trace in fig.data):
        # Maintain straight interpolation between observed points.
        fig.update_traces(line_width=2.8, selector=dict(type="scatter"))
    if any(trace.type == "scattermap" for trace in fig.data):
        fig.update_layout(margin=dict(l=0, r=0, t=12, b=0), legend_title_text="Store type")
    st.plotly_chart(fig, use_container_width=True)


# -----------------------------------
# 5. Navigation and shared analysis filters
# -----------------------------------

PAGE_NAMES = [
    "Overview",
    "Sales Performance",
    "Demand Patterns",
    "Weather & Demand",
    "Operational Efficiency",
    "2026 Sales Outlook",
    "About the Data",
]

NAV_LABELS = dict(zip(PAGE_NAMES, [
    "Overview", "Sales", "Demand", "Weather",
    "Efficiency", "2026 Outlook", "About the Data"
]))

earliest_date = sales["date"].min().date()
latest_date = sales["date"].max().date()
available_stores = sorted(stores["store_name"].unique().tolist())
default_start = max(earliest_date, latest_date.replace(month=1, day=1))
period_options = [
    "Last 7 days", "Last 30 days", "Month to date",
    "Year to date", "All time", "Custom"
]
measures = {
    "Total sales": "total_sales",
    "Customers": "customers",
    "Coffee sales": "coffee_sales",
    "Ice cream sales": "ice_cream_sales",
    "Food sales": "food_sales"
}

# Permanent session values are separate from widget keys. Streamlit can
# remove a widget's state when its page is hidden, so keep the shared
# analysis choices here and mirror them into whichever controls are shown.
state = st.session_state

def reset_analysis_filters():
    state["_gg_stores"] = available_stores.copy()
    state["_gg_period"] = "Year to date"
    state["_gg_measure"] = "Total sales"
    state["_gg_start"] = default_start
    state["_gg_end"] = latest_date
    state["_gg_page"] = "Overview"

if "_gg_page" not in state:
    reset_analysis_filters()

# Preserve selections if available history or the store list changes.
state["_gg_stores"] = [
    name for name in state["_gg_stores"] if name in available_stores
]
state["_gg_start"] = min(latest_date, max(earliest_date, state["_gg_start"]))
state["_gg_end"] = min(latest_date, max(state["_gg_start"], state["_gg_end"]))

def sync_navigation(widget_key):
    choice = state.get(widget_key)
    if choice in PAGE_NAMES:
        state["_gg_page"] = choice

def sync_filter(widget_key, value_key):
    state[value_key] = state[widget_key]
    if value_key == "_gg_start" and state["_gg_start"] > state["_gg_end"]:
        state["_gg_end"] = state["_gg_start"]
    elif value_key == "_gg_end" and state["_gg_end"] < state["_gg_start"]:
        state["_gg_start"] = state["_gg_end"]

brand, freshness = st.columns([2, 1], vertical_alignment="center")
with brand:
    st.markdown(
        '<div class="gg-brand">GULL &amp; GRIND</div>'
        '<div class="gg-brand-sub">Operations Intelligence</div>',
        unsafe_allow_html=True,
    )
with freshness:
    st.caption(f"Historical data through {latest_date:%B %d, %Y}")

with st.container(key="top_ribbon"):
    state["gg_top_nav"] = state["_gg_page"]
    st.segmented_control(
        "Navigate",
        PAGE_NAMES,
        format_func=lambda name: NAV_LABELS[name],
        key="gg_top_nav",
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        width="stretch",
        on_change=sync_navigation,
        args=("gg_top_nav",),
    )

# Optional secondary navigation only; it mirrors the top ribbon.
st.sidebar.markdown(
    '<div class="gg-brand">GULL &amp; GRIND</div>'
    '<div class="gg-brand-sub">Operations Intelligence</div>',
    unsafe_allow_html=True,
)
state["gg_sidebar_nav"] = state["_gg_page"]
st.sidebar.radio(
    "Navigate", PAGE_NAMES,
    key="gg_sidebar_nav",
    on_change=sync_navigation,
    args=("gg_sidebar_nav",),
)

page = state["_gg_page"]
overview_page = page == "Overview"
about_page = page == "About the Data"
forecast_page = page == "2026 Sales Outlook"
historical_page = not (overview_page or forecast_page or about_page)

if overview_page:
    # This page is a fixed executive snapshot regardless of analysis filters.
    with st.container(key="overview_scope", border=True):
        scope, reset_col = st.columns([3, 1], vertical_alignment="center")
        with scope:
            st.markdown("**Company-wide overview**")
            st.caption("All locations · Year to date · Total sales")
        with reset_col:
            st.button(
                "Reset analysis filters", key="gg_overview_reset",
                on_click=reset_analysis_filters, use_container_width=True,
                help="Restore all locations, year to date and total sales on the analysis pages.",
            )

elif about_page:
    st.caption("Company-wide data coverage and methodology. Analysis filters do not apply.")

else:
    with st.container(key="global_filter_bar", border=True):
        st.markdown("**Reporting filters**")
        store_col, period_col, measure_col, reset_col = st.columns(
            [1.5, 1.2, 1.2, 1.1], vertical_alignment="bottom"
        )
        with store_col:
            chosen = state["_gg_stores"]
            if len(chosen) == len(available_stores):
                store_label = f"All {len(available_stores)} locations"
            elif len(chosen) == 1:
                store_label = chosen[0]
            else:
                store_label = f"{len(chosen)} of {len(available_stores)} locations"
            st.caption("Store locations")
            with st.popover(store_label, use_container_width=True):
                state["global_stores"] = chosen.copy()
                st.multiselect(
                    "Choose locations", options=available_stores,
                    key="global_stores",
                    on_change=sync_filter, args=("global_stores", "_gg_stores"),
                )
                st.caption("Selections carry across analysis pages.")
                def select_all_stores():
                    state["_gg_stores"] = available_stores.copy()
                st.button("Select all locations", key="gg_all_stores",
                          on_click=select_all_stores, use_container_width=True)

        with period_col:
            if forecast_page:
                st.caption("Forecast period")
                st.markdown("**Full year 2026**")
            else:
                state["global_period"] = state["_gg_period"]
                st.selectbox(
                    "Reporting period", period_options, key="global_period",
                    on_change=sync_filter, args=("global_period", "_gg_period"),
                )
        with measure_col:
            if forecast_page:
                st.caption("Performance measure")
                st.markdown("**Total sales**")
            else:
                state["global_measure"] = state["_gg_measure"]
                st.selectbox(
                    "Performance measure", list(measures), key="global_measure",
                    on_change=sync_filter, args=("global_measure", "_gg_measure"),
                )
        with reset_col:
            st.button(
                "Reset & overview", key="gg_reset_filters",
                on_click=reset_analysis_filters, use_container_width=True,
                help="Restore all locations, year to date and total sales, then return to Overview.",
            )

        if historical_page and state["_gg_period"] == "Custom":
            start_col, end_col = st.columns(2)
            with start_col:
                state["gg_custom_start"] = state["_gg_start"]
                st.date_input(
                    "Start date", min_value=earliest_date, max_value=latest_date,
                    key="gg_custom_start", on_change=sync_filter,
                    args=("gg_custom_start", "_gg_start"),
                )
            with end_col:
                state["gg_custom_end"] = state["_gg_end"]
                st.date_input(
                    "End date", min_value=earliest_date, max_value=latest_date,
                    key="gg_custom_end", on_change=sync_filter,
                    args=("gg_custom_end", "_gg_end"),
                )
        if forecast_page:
            st.caption("Store selection applies to the forecast. Historical period and measure are retained for the analysis pages.")
        elif 1 < len(state["_gg_stores"]) < len(available_stores):
            st.caption("Selected: " + " · ".join(state["_gg_stores"]))

# Resolve the effective reporting scope, without modifying saved filters.
selected_stores = (
    available_stores.copy() if overview_page or about_page
    else state["_gg_stores"].copy()
)
reporting_period = (
    "Year to date" if overview_page or about_page or forecast_page
    else state["_gg_period"]
)
selected_measure = (
    "Total sales" if overview_page or about_page or forecast_page
    else state["_gg_measure"]
)
measure_column = measures[selected_measure]
end_date = latest_date

if reporting_period == "Last 7 days":
    start_date = latest_date - pd.Timedelta(days=6)
elif reporting_period == "Last 30 days":
    start_date = latest_date - pd.Timedelta(days=29)
elif reporting_period == "Month to date":
    start_date = latest_date.replace(day=1)
elif reporting_period == "Year to date":
    start_date = default_start
elif reporting_period == "All time":
    start_date = earliest_date
else:
    start_date = state["_gg_start"]
    end_date = state["_gg_end"]
start_date = max(start_date, earliest_date)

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





@st.cache_data
def load_forecast_scenario(temperature_shift):
    return generate_2026_forecast(temperature_shift)


def show_store_comparison(include_snapshot=True):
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
            "store_name": "Store location", "store_type": "Store type", "seats": "Seats"
        },
        hover_data=["store_type", "seats"],
        color="store_name",
        color_discrete_map=STORE_COLORS
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        showlegend=False,
        height=360,
    )
    fig.update_xaxes(
        tickprefix="" if selected_measure == "Customers" else "$",
        tickformat="~s",
    )
    render_chart(fig)

    if store_performance[measure_column].isna().any():
        unavailable = store_performance.loc[
            store_performance[measure_column].isna(), "store_name"
        ].tolist()
        st.caption("No observed performance in this period: " + ", ".join(unavailable))

    st.caption(
        f"Compare {selected_measure.lower()} across selected "
        "locations during the reporting period."
    )
    # -----------------------------------
    # 8C. Location snapshot (replaces geographic map)
    # -----------------------------------
    if not include_snapshot:
        return

    st.subheader("Customer Spending by Location")
    paired = filtered_sales.dropna(subset=["total_sales", "customers"])
    spending = paired.groupby("store_name")[["total_sales", "customers"]].sum()
    spending["Sales per customer"] = (
        spending["total_sales"] / spending["customers"].replace(0, np.nan)
    )
    spending = spending.reset_index().sort_values("Sales per customer")
    fig_spending = px.bar(
        spending, x="Sales per customer", y="store_name",
        orientation="h", color="store_name", color_discrete_map=STORE_COLORS,
        labels={"store_name": "Location", "Sales per customer": "Sales per customer (CAD)"},
        title="Average customer spending",
        custom_data=["customers", "total_sales"],
    )
    fig_spending.update_traces(
        hovertemplate="%{y}<br>Sales per customer: $%{x:,.2f}"
                      "<br>Customers: %{customdata[0]:,.0f}"
                      "<br>Recorded sales: $%{customdata[1]:,.0f}<extra></extra>",
        texttemplate="$%{x:,.2f}", textposition="outside", cliponaxis=False
    )
    fig_spending.update_layout(
        showlegend=False, height=335, yaxis={"categoryorder": "total ascending"},
    )
    fig_spending.update_xaxes(tickprefix="$", tickformat=".2f", rangemode="tozero")
    render_chart(fig_spending)
    st.caption("Total recorded sales divided by total customers at each location, using observations with both values available.")


# -----------------------------------
# 7. Executive overview
# -----------------------------------

# Display shorter location names in compact charts, with full names on hover.
OVERVIEW_STORE_LABELS = {
    "Brock University Campus": "Brock Campus",
    "Downtown St. Catharines": "Downtown St. Cath.",
    "Niagara Falls Clifton Hill": "Clifton Hill",
    "Niagara-on-the-Lake": "Niagara-on-the-Lake",
    "Port Dalhousie Waterfront": "Port Dalhousie",
}
OVERVIEW_WEEKDAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]
OVERVIEW_MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def open_overview_detail(destination):
    """Follow a snapshot to the matching unfiltered analysis.

    Ribbon and sidebar navigation still retain the user's analysis selections.
    """
    if destination != "About the Data":
        reset_analysis_filters()
    state["_gg_page"] = destination


def overview_link(destination, label, key):
    st.button(
        label + " →", key=key, type="tertiary",
        on_click=open_overview_detail, args=(destination,),
        help=(
            "Open this page using the same company-wide reporting scope."
            if destination != "About the Data"
            else "Review data coverage, quality and methodology."
        ),
    )


def overview_plot(fig, height=260, legend=False):
    """Compact, fixed-axis executive charts with hover details."""
    fig.update_layout(
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", color=INK, size=12),
        title_font=dict(size=13, color=FOREST),
        margin=dict(l=10, r=20, t=62 if legend else 32, b=36),
        height=height,
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DDE5DE",
                        font=dict(color=FOREST)),
    )
    fig.update_xaxes(gridcolor="#EDF0EB", zerolinecolor="#DDE5DE",
                     automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor="#EDF0EB", zerolinecolor="#DDE5DE",
                     automargin=True, fixedrange=True)
    if any(trace.type == "bar" for trace in fig.data):
        fig.update_layout(barcornerradius=6)
        fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    if any(trace.type == "scatter" for trace in fig.data):
        fig.update_traces(line_width=2.5, selector=dict(type="scatter"))
    st.plotly_chart(
        fig, use_container_width=True,
        config={"displayModeBar": False, "scrollZoom": False},
    )


def overview_store_chart(data, value_column, chart_title, x_axis_label,
                         tickprefix="", ticksuffix="",
                         tickformat="~s", hovertemplate=None, height=270):
    """A location comparison in the established store colours."""
    chart_data = data.copy().sort_values(value_column)
    chart_data["Location"] = chart_data["store_name"].map(
        OVERVIEW_STORE_LABELS
    ).fillna(chart_data["store_name"])
    order = chart_data["Location"].tolist()

    fig = px.bar(
        chart_data, x=value_column, y="Location", orientation="h",
        color="store_name", color_discrete_map=STORE_COLORS,
        custom_data=["store_name"], title=chart_title,
        labels={value_column: x_axis_label, "Location": "Location", "store_name": "Location"},
    )
    fig.update_layout(
        yaxis=dict(categoryorder="array", categoryarray=order),
        showlegend=False,
    )
    fig.update_xaxes(
        tickprefix=tickprefix, ticksuffix=ticksuffix,
        tickformat=tickformat, rangemode="tozero",
    )
    if hovertemplate:
        fig.update_traces(hovertemplate=hovertemplate)
    overview_plot(fig, height)


def overview_sales_snapshot():
    with st.container(key="exec_sales", border=True):
        st.subheader("Sales Performance")
        st.caption("Year-to-date revenue by location")

        totals = (
            filtered_sales.groupby("store_name")["total_sales"]
            .sum(min_count=1).dropna().reset_index()
        )
        if totals.empty:
            st.info("No recorded sales for this period.")
        else:
            leader = totals.loc[totals["total_sales"].idxmax()]
            st.markdown(
                f"**{leader['store_name']}** leads recorded sales "
                f"at **${leader['total_sales']:,.0f}**."
            )
            overview_store_chart(
                totals, "total_sales", "Revenue by location", "Total sales (CAD)", tickprefix="$",
                hovertemplate="%{customdata[0]}<br>Sales: $%{x:,.2f}<extra></extra>",
            )
            st.caption("Longer bars indicate higher recorded revenue.")
        overview_link("Sales Performance", "Explore sales performance", "exec_link_sales")


def overview_demand_snapshot():
    with st.container(key="exec_demand", border=True):
        st.subheader("Demand Patterns")
        st.caption("Average sales per open store-day")

        demand = (
            open_sales.groupby("weekday")["total_sales"]
            .agg(["mean", "count"])
            .reindex(OVERVIEW_WEEKDAYS)
            .dropna(subset=["mean"])
            .reset_index()
        )
        if demand.empty:
            st.info("No valid open-day sales for this period.")
        else:
            busiest = demand.loc[demand["mean"].idxmax()]
            st.markdown(
                f"**{busiest['weekday']}** has the highest average sales "
                f"at **${busiest['mean']:,.0f}** per open store-day."
            )
            demand["Day"] = demand["weekday"].str[:3]
            demand["Peak"] = np.where(demand["weekday"] == busiest["weekday"],
                                      "Highest average", "Other days")
            fig = px.bar(
                demand, x="Day", y="mean", color="Peak",
                color_discrete_map={"Highest average": SAGE, "Other days": "#B8C8BE"},
                category_orders={"Day": [day[:3] for day in OVERVIEW_WEEKDAYS]},
                custom_data=["weekday", "count"],
                title="Sales by day of the week",
                labels={"Day": "Weekday", "mean": "Sales per open store-day (CAD)"},
            )
            fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
            fig.update_traces(
                hovertemplate="%{customdata[0]}<br>Average sales: $%{y:,.2f}"
                              "<br>Valid store-days: %{customdata[1]:,.0f}<extra></extra>"
            )
            overview_plot(fig, 270)
            st.caption("Higher bars indicate stronger average sales on open days.")
        overview_link("Demand Patterns", "Explore demand patterns", "exec_link_demand")


def overview_weather_snapshot():
    with st.container(key="exec_weather", border=True):
        st.subheader("Weather & Demand")
        st.caption("Rainy-day sales compared with dry days")

        rainy = open_sales.loc[
            open_sales["weather"].isin(["sunny", "cloudy", "rain"])
        ].dropna(subset=["total_sales"]).copy()
        rainy["Condition"] = np.where(rainy["weather"] == "rain", "Rainy", "Dry")
        weather = (
            rainy.groupby(["store_name", "Condition"])["total_sales"]
            .mean().unstack("Condition").reindex(columns=["Rainy", "Dry"])
        )
        weather = weather.dropna(subset=["Rainy", "Dry"])
        weather = weather[weather["Dry"] > 0].copy()

        if weather.empty:
            st.info("Not enough comparable rain and dry-day observations.")
        else:
            weather["Rain difference (%)"] = (
                weather["Rainy"] / weather["Dry"] - 1
            ) * 100
            weather = weather.reset_index()
            largest = weather.loc[weather["Rain difference (%)"].abs().idxmax()]
            st.markdown(
                f"**{largest['store_name']}** has the largest observed "
                f"rain–dry difference (**{largest['Rain difference (%)']:+.1f}%**)."
            )
            overview_store_chart(
                weather, "Rain difference (%)", "Rainy vs. dry performance", "Sales difference (%)",
                ticksuffix="%", tickformat=".0f",
                hovertemplate=(
                    "%{customdata[0]}<br>Rain vs dry: %{x:+.1f}%<extra></extra>"
                ),
            )
            st.caption("Negative values mean lower rainy-day sales; dry means sunny or cloudy. These are descriptive comparisons of open days, not causal effects.")
        overview_link("Weather & Demand", "Explore weather & demand", "exec_link_weather")


def overview_efficiency_snapshot():
    with st.container(key="exec_efficiency", border=True):
        st.subheader("Operational Efficiency")
        st.caption("Average customer spending by location")

        records = [
            {"store_name": name, **calculate_kpis(data)}
            for name, data in open_sales.groupby("store_name")
        ]
        spending = pd.DataFrame(records)
        if spending.empty:
            st.info("No valid spending observations.")
        else:
            spending = spending.dropna(subset=["sales_per_customer"])
            if spending.empty:
                st.info("No valid spending observations.")
            else:
                leader = spending.loc[spending["sales_per_customer"].idxmax()]
                st.markdown(
                    f"**{leader['store_name']}** has the highest "
                    f"sales per customer at **${leader['sales_per_customer']:,.2f}**."
                )
                overview_store_chart(
                    spending, "sales_per_customer", "Customer spending by location",
                    "Sales per customer (CAD)", tickprefix="$", tickformat=".2f",
                    hovertemplate="%{customdata[0]}<br>Sales per customer: $%{x:,.2f}<extra></extra>",
                )
                st.caption("Calculated as total sales divided by total customers on comparable records.")
        overview_link(
            "Operational Efficiency", "Explore operational efficiency", "exec_link_efficiency"
        )


def overview_forecast_snapshot():
    with st.container(key="exec_forecast", border=True):
        st.subheader("2026 Sales Outlook")
        st.caption("All locations · Full calendar year · Typical historical weather")

        # Same validated production forecast as the detail page. Do not
        # refit models or replace the user's established forecast assumptions.
        try:
            forecast = load_forecast_scenario(0.0)
            forecast = forecast[forecast["store_name"].isin(available_stores)].copy()
        except Exception:
            st.warning("The forecast summary is temporarily unavailable. The historical overview is still available.")
            overview_link("2026 Sales Outlook", "Explore 2026 sales outlook", "exec_link_forecast")
            return

        actual = sales[
            (sales["date"].dt.year == 2025)
            & sales["store_name"].isin(available_stores)
        ].copy()

        projected = forecast["forecast_total_sales"].sum(min_count=1)
        actual_total = actual["total_sales"].sum(min_count=1)
        growth = calculate_yoy(projected, actual_total)

        left, right = st.columns([1, 2], vertical_alignment="center")
        with left:
            st.metric(
                "Projected 2026 sales",
                f"${projected:,.0f}" if pd.notna(projected) else "Unavailable",
                f"{growth:+.1f}% vs. 2025" if pd.notna(growth) else None,
            )
            st.metric("2025 validation MAPE", f"{VALIDATION_MAPE:.2f}%")
            st.caption("Conditional forecast; includes the scheduled April 1 price increase.")
        with right:
            actual_month = (
                actual.groupby(actual["date"].dt.month)["total_sales"]
                .sum(min_count=1).rename("2025 actual")
            )
            projected_month = (
                forecast.groupby(forecast["date"].dt.month)["forecast_total_sales"]
                .sum(min_count=1).rename("2026 forecast")
            )
            comparison = pd.concat([actual_month, projected_month], axis=1)
            comparison.index.name = "Month"
            comparison = (
                comparison.reset_index().melt(
                    id_vars="Month", var_name="Series", value_name="Sales"
                )
            )
            fig = px.line(
                comparison, x="Month", y="Sales", color="Series",
                line_dash="Series", markers=True,
                color_discrete_map={"2025 actual": "#64748B", "2026 forecast": SAGE},
                category_orders={"Series": ["2025 actual", "2026 forecast"]},
                title="2025 actual vs. 2026 forecast",
                labels={"Month": "Month", "Sales": "Total sales (CAD)"},
            )
            fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)),
                             ticktext=OVERVIEW_MONTHS)
            fig.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
            fig.update_layout(hovermode="x unified")
            fig.update_traces(hovertemplate="$%{y:,.0f}<extra>%{fullData.name}</extra>")
            overview_plot(fig, height=289, legend=True)
            st.caption("Compare monthly recorded revenue with the typical-weather forecast.")

        overview_link("2026 Sales Outlook", "Explore 2026 sales outlook", "exec_link_forecast")


HISTORICAL_DISPLAY_NAMES = {
    "date": "Date", "store_id": "Store ID", "store_name": "Location",
    "open": "Open (1 = yes)", "holiday": "Holiday", "event": "Event",
    "brock_session": "Brock academic session", "promo": "Promotion (1 = yes)",
    "temp_high_c": "Daily high temperature (°C)", "precip_mm": "Precipitation (mm)",
    "weather": "Weather", "customers": "Customers", "coffee_sales": "Coffee sales (CAD)",
    "ice_cream_sales": "Ice cream sales (CAD)", "food_sales": "Food sales (CAD)",
    "total_sales": "Total sales (CAD)", "staff_hours": "Staff hours",
    "year": "Year", "month": "Month number", "month_name": "Month",
    "weekday": "Weekday", "weekday_num": "Weekday number (Mon = 0)",
    "week_start": "Week starting", "sales_per_customer": "Sales per customer (CAD)",
    "customers_per_staff_hour": "Customers per staff hour",
}


def show_location_map():
    """Optional, fixed geographic reference using the supplied coordinates."""
    with st.expander("Store locations · map", expanded=False):
        map_data = stores.dropna(subset=["latitude", "longitude"]).copy()
        if map_data.empty:
            st.info("No store coordinates are available.")
            return
        center = {
            "lat": float((map_data["latitude"].min() + map_data["latitude"].max()) / 2),
            "lon": float((map_data["longitude"].min() + map_data["longitude"].max()) / 2),
        }
        fig = px.scatter_map(
            map_data, lat="latitude", lon="longitude",
            color="store_name", color_discrete_map=STORE_COLORS,
            hover_name="store_name", center=center, zoom=9.5,
            map_style="carto-positron", height=400,
            title="Gull & Grind locations — Niagara region",
            labels={"store_name": "Location"},
        )
        fig.update_traces(marker={"size": 17})
        fig.update_layout(
            paper_bgcolor="#FFFFFF",
            title_font=dict(size=16, color=FOREST),
            font=dict(color=INK, size=12),
            margin=dict(l=8, r=8, t=44, b=8),
            legend_title_text="",
            dragmode=False,
        )
        st.plotly_chart(
            fig, use_container_width=True,
            config={"staticPlot": True, "scrollZoom": False, "displayModeBar": False},
            key="gg_location_map",
        )
        st.caption("The coloured markers identify all five locations; the legend uses the same store colours as the dashboard. This fixed map is a geographic reference.")


def show_overview():
    st.title("Welcome, Jordan.")
    st.markdown(
        f"A company-wide snapshot across all {len(available_stores)} Gull & Grind locations."
    )
    st.caption(
        f"{start_date:%B %d, %Y} to {end_date:%B %d, %Y}"
    )

    if filtered_sales.empty:
        st.warning("No historical observations are available for this reporting period.")
        return

    def metric_value(key, format_spec, prefix=""):
        value = current_kpis[key]
        return prefix + format(value, format_spec) if pd.notna(value) else "Unavailable"

    def metric_delta(key):
        value = yoy_changes[key]
        return f"{value:+.1f}% YoY" if pd.notna(value) else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total sales", metric_value("total_sales", ",.2f", "$"),
                metric_delta("total_sales"), border=True)
    col2.metric("Total customers", metric_value("total_customers", ",.0f"),
                metric_delta("total_customers"), border=True)
    col3.metric("Sales per customer", metric_value("sales_per_customer", ",.2f", "$"),
                metric_delta("sales_per_customer"), border=True)
    col4.metric("Customers per staff hour", metric_value("customers_per_staff_hour", ",.2f"),
                metric_delta("customers_per_staff_hour"), border=True)

    if comparison_available:
        st.caption(
            f"Compared with {previous_start:%B %d, %Y} to {previous_end:%B %d, %Y}."
        )
        incomplete_stores = stores[
            stores["store_name"].isin(selected_stores) & (stores["opened"] > previous_start)
        ]
        if not incomplete_stores.empty:
            st.caption("Year-over-year changes include the effect of store openings.")
    else:
        st.caption("Complete prior-year comparison data are unavailable.")

    # Executive overview of every analytical page. Each snapshot is brief
    # and has its own entry point, instead of reproducing the detail page.
    st.caption("Explore any snapshot for the full company-wide analysis.")
    sales_col, demand_col = st.columns(2, gap="medium")
    with sales_col:
        overview_sales_snapshot()
    with demand_col:
        overview_demand_snapshot()

    weather_col, efficiency_col = st.columns(2, gap="medium")
    with weather_col:
        overview_weather_snapshot()
    with efficiency_col:
        overview_efficiency_snapshot()

    overview_forecast_snapshot()
    show_location_map()

    with st.container(key="exec_data", border=True):
        st.subheader("About the Data")
        missing = int(filtered_sales["total_sales"].isna().sum())
        st.caption(
            f"Historical data through {latest_date:%B %d, %Y} · "
            f"{len(sales):,} historical store-days · "
            f"{len(calendar):,} forecast-calendar records"
        )
        if missing:
            st.caption(
                f"{missing} store-day records in this reporting period lack sales data. "
                "Missing values are not treated as zero."
            )
        overview_link("About the Data", "Review data & methodology", "exec_link_data")
        with st.expander("View underlying overview data", expanded=False):
            if st.checkbox("Show historical store-day records", key="exec_show_records"):
                st.dataframe(filtered_sales.rename(columns=HISTORICAL_DISPLAY_NAMES),
                             hide_index=True, height=280, use_container_width=True)


def show_sales():
    # -----------------------------------
    # 9. Historical performance trends
    # -----------------------------------

    st.title("Sales Performance")
    st.caption(f"{start_date:%b %d, %Y} – {end_date:%b %d, %Y}")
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
            markers=trend_frequency != "Daily",
            color_discrete_map=STORE_COLORS
        )

        trend_fig.update_layout(
            hovermode="x unified",
            height=450
        )

        trend_fig.update_traces(
            connectgaps=False
        )

        render_chart(trend_fig)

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

    show_store_comparison(include_snapshot=False)


    with st.expander("Compare stores with the prior year", expanded=False):
        if not comparison_available:
            st.info("The full prior-year reporting period is not available.")
        else:
            current = filtered_sales.groupby("store_name")[measure_column].sum(min_count=1)
            prior = previous_sales.groupby("store_name")[measure_column].sum(min_count=1)
            comparison = pd.DataFrame({"Current period": current, "Prior year": prior})
            comparison = comparison.reindex(selected_stores)
            comparison.index.name = "Location"
            comparison["Change (%)"] = (
                comparison["Current period"] / comparison["Prior year"].replace(0, np.nan) - 1
            ) * 100
            value_format = "%.0f" if selected_measure == "Customers" else "$%.2f"
            st.caption(f"{selected_measure}: {start_date:%b %d, %Y}–{end_date:%b %d, %Y} "
                       f"compared with {previous_start:%b %d, %Y}–{previous_end:%b %d, %Y}.")
            st.dataframe(
                comparison.reset_index(), hide_index=True, use_container_width=True,
                column_config={
                    "Current period": st.column_config.NumberColumn(format=value_format),
                    "Prior year": st.column_config.NumberColumn(format=value_format),
                    "Change (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
            st.caption("Blank changes indicate unavailable or zero prior-year observations. Growth may include the effect of new store openings.")


def show_demand():
    # -----------------------------------
    # 10. Demand patterns and seasonality
    # -----------------------------------

    st.title("Demand Patterns")
    st.caption(f"{start_date:%b %d, %Y} – {end_date:%b %d, %Y}")
    st.subheader("Seasonality and calendar effects")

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
            color_discrete_map=STORE_COLORS,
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

        render_chart(pattern_fig)

        st.caption(
            f"Compare average {selected_measure.lower()} "
            f"per open store-day across "
            f"{selected_pattern.lower()} categories."
        )

        st.caption(
            "Closed days and missing performance values "
            "are excluded from the averages."
        )


def show_weather():
    # -----------------------------------
    # 11. Weather and demand
    # -----------------------------------

    st.title("Weather & Demand")
    st.caption(f"{start_date:%b %d, %Y} – {end_date:%b %d, %Y}")

    # Keep the full comparison available, with a compact one-location view by default.
    temperature_scope = st.selectbox(
        "Temperature chart location",
        ["All selected locations"] + selected_stores,
        index=1,
        key="temperature_scope",
    )

    # Retain valid temperature and performance observations
    temperature_data = open_sales.dropna(
        subset=["temp_high_c", measure_column]
    ).copy()

    if temperature_scope != "All selected locations":
        temperature_data = temperature_data[
            temperature_data["store_name"] == temperature_scope
        ].copy()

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
            color_discrete_map=STORE_COLORS,
            facet_col=("store_name" if temperature_scope == "All selected locations" else None),
            facet_col_wrap=2,
            title=f"Temperature and {selected_measure.lower()}",
            labels={
                "temp_high_c": "Daily high temperature (°C)",
                measure_column: (
                    "Customers"
                    if selected_measure == "Customers"
                    else f"{selected_measure} (CAD)"
                ),
                "store_name": "Store location", "date": "Date", "weather": "Weather"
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
            height=max(400, 320 * (
                (temperature_data["store_name"].nunique() + 1) // 2
            )),
            showlegend=False
        )

        render_chart(temperature_fig)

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
                "Rainy": "#748DAA",
                "Dry": "#C5A47E"
            }
        )

        rain_fig.update_layout(height=400)

        render_chart(rain_fig)

        st.caption(
            f"Compare average {selected_measure.lower()} "
            "on rainy and dry operating days at each location."
        )

        st.caption(
            "Dry days include sunny and cloudy weather. "
            "Snow days are excluded from this comparison."
        )


def show_efficiency():
    # -----------------------------------
    # 12. Operational efficiency
    # -----------------------------------

    st.title("Operational Efficiency")
    st.caption(f"{start_date:%b %d, %Y} – {end_date:%b %d, %Y}")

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

        benchmark = calculate_kpis(open_sales)[efficiency_column]
        efficiency_fig = px.scatter(
            efficiency_summary,
            x=efficiency_column,
            y="store_name",
            color="store_name",
            color_discrete_map=STORE_COLORS,
            title=f"{selected_efficiency} by Location",
            labels={
                efficiency_column: (
                    "Sales per customer (CAD)"
                    if selected_efficiency == "Sales per customer"
                    else "Customers per staff hour"
                ),
                "store_name": "Store location",
            },
        )

        efficiency_fig.update_traces(marker=dict(size=16, opacity=0.9))
        efficiency_fig.update_layout(
            height=360,
            showlegend=False,
            yaxis=dict(categoryorder="array",
                       categoryarray=efficiency_summary["store_name"].tolist(),
                       autorange="reversed")
        )
        if pd.notna(benchmark):
            efficiency_fig.add_vline(
                x=benchmark, line_dash="dot", line_color="#8B6A49",
                annotation_text=f"Selected locations: {benchmark:,.2f}",
                annotation_position="top",
            )

        render_chart(efficiency_fig)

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
            color_continuous_scale=["#B97972", "#F7F5EF", "#438579"],
            color_continuous_midpoint=0,
            title=f"Promotional Difference in {selected_measure}",
            labels={
                "x": "Day of the week",
                "y": "Store location",
                "color": "Difference (%)"
            }
        )

        promo_fig.update_layout(height=350)

        render_chart(promo_fig)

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
                ]].rename(columns={
                    "store_name": "Location", "weekday": "Weekday",
                    "average_performance_ordinary": "Ordinary-day average",
                    "average_performance_promo": "Promotion-day average",
                    "observations_ordinary": "Ordinary-day observations",
                    "observations_promo": "Promotion-day observations",
                    "promo_difference_pct": "Difference (%)",
                }),
                hide_index=True
            )


def show_forecast():
    # -----------------------------------
    # 13. 2026 Sales Outlook
    # -----------------------------------

    st.title("2026 Sales Outlook")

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
            ("-" if weather_impact < 0 else "+" if weather_impact > 0 else "")
            + f"${abs(weather_impact):,.0f}",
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

        render_chart(fig_forecast)

        st.caption(
            "Compare historical sales with projected "
            "2026 performance under the selected weather "
            "scenario. Weekly boundary periods may contain "
            "different numbers of days. View the exact chart values in Forecast details."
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

        render_chart(fig_location_outlook)

        st.caption(
            "Compare projected annual revenue across "
            "locations and identify where the selected "
            "weather scenario has the greatest impact."
        )

        # -----------------------------------
        # 16. Detailed forecast analysis
        # -----------------------------------

        with st.expander("Forecast details", expanded=False):
            forecast_table = scenario_selected.copy()
            forecast_table["period"] = future_comparison["period"]
            forecast_table = (
                forecast_table.groupby(["store_name", "period"])
                .agg(
                    projected_sales=("forecast_total_sales", "sum"),
                    open_days=("open", "sum")
                ).reset_index()
            )
            forecast_table["Average open-day sales"] = (
                forecast_table["projected_sales"]
                / forecast_table["open_days"].replace(0, np.nan)
            )
            forecast_table = forecast_table.rename(columns={
                "store_name": "Location", "period": period_label,
                "projected_sales": "Projected sales", "open_days": "Open days",
            })

            # Period forecasts at a glance. Line colours match each store.
            detail_chart = px.line(
                forecast_table, x=period_label, y="Projected sales",
                color="Location", color_discrete_map=STORE_COLORS,
                title=f"{forecast_frequency} projected sales by location",
                markers=forecast_frequency == "Monthly",
                custom_data=["Open days", "Average open-day sales"],
                labels={"Projected sales": "Projected sales (CAD)"},
            )
            detail_chart.update_traces(
                hovertemplate="%{fullData.name}<br>Projected sales: $%{y:,.0f}"
                              "<br>Open days: %{customdata[0]:,.0f}"
                              "<br>Average open-day sales: $%{customdata[1]:,.0f}<extra></extra>"
            )
            detail_chart.update_layout(height=385, hovermode="closest")
            detail_chart.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
            if period_label == "Month":
                detail_chart.update_xaxes(
                    tickmode="array", tickvals=list(range(1, 13)),
                    ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                )
            render_chart(detail_chart)
            st.caption("Compare projected revenue by location for each selected reporting period.")

            impact = location_outlook.copy()
            impact_chart = px.bar(
                impact, x="Weather impact", y="store_name",
                orientation="h", color="store_name", color_discrete_map=STORE_COLORS,
                title="Weather scenario impact by location",
                labels={"store_name": "Location", "Weather impact": "Change from typical weather (CAD)"},
                custom_data=["Projected growth (%)"],
            )
            impact_chart.update_traces(
                hovertemplate="%{y}<br>Weather impact: $%{x:,.0f}"
                              "<br>Projected annual growth: %{customdata[0]:+.1f}%<extra></extra>"
            )
            impact_chart.update_layout(showlegend=False, height=325)
            impact_chart.update_xaxes(tickprefix="$", tickformat="~s")
            render_chart(impact_chart)
            st.caption("Weather impact compares the selected scenario with the typical-weather baseline, not with 2025 actuals.")

            if st.checkbox("Show detailed forecast tables", key="gg_forecast_tables"):
                st.markdown(f"**{forecast_frequency} actual vs. forecast**")
                comparison_table = (
                    comparison_chart_data.pivot(
                        index="period", columns="Series", values="Sales"
                    ).reindex(columns=["2025 actual", "2026 forecast"])
                    .rename_axis(columns=None)
                    .reset_index()
                    .rename(columns={"period": period_label})
                )
                if forecast_frequency == "Monthly":
                    comparison_table[period_label] = comparison_table[period_label].map(
                        dict(enumerate(OVERVIEW_MONTHS, start=1))
                    )
                st.dataframe(
                    comparison_table,
                    hide_index=True, use_container_width=True, height=280,
                    column_config={
                        "2025 actual": st.column_config.NumberColumn(format="$%.2f"),
                        "2026 forecast": st.column_config.NumberColumn(format="$%.2f"),
                    },
                )
                st.caption("These are the exact values in the comparison chart for the selected stores and weather scenario. Weekly boundary periods may have unequal lengths.")
                st.markdown("**Annual location comparison**")
                st.dataframe(
                    location_outlook.rename(columns={"store_name": "Location"}),
                    hide_index=True, use_container_width=True,
                    column_config={
                        "2025 actual": st.column_config.NumberColumn(format="$%.2f"),
                        "2026 baseline": st.column_config.NumberColumn(format="$%.2f"),
                        "2026 scenario": st.column_config.NumberColumn(format="$%.2f"),
                        "Projected growth (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "Weather impact": st.column_config.NumberColumn(format="$%.2f"),
                    },
                )
                st.markdown(f"**{forecast_frequency} forecast records**")
                st.dataframe(
                    forecast_table, hide_index=True, use_container_width=True,
                    height=280,
                    column_config={
                        "Projected sales": st.column_config.NumberColumn(format="$%.2f"),
                        "Average open-day sales": st.column_config.NumberColumn(format="$%.2f"),
                    },
                )

            download_forecast = scenario_selected[[
                "date", "store_id", "forecast_total_sales"
            ]].copy()
            download_forecast["date"] = download_forecast["date"].dt.strftime("%Y-%m-%d")
            download_forecast["forecast_total_sales"] = download_forecast["forecast_total_sales"].round(2)
            download_forecast = download_forecast.sort_values(["date", "store_id"])

            dl_daily, dl_summary = st.columns(2)
            with dl_daily:
                st.download_button(
                    "Download daily forecast",
                    data=download_forecast.to_csv(index=False),
                    file_name=f"gull_grind_forecast_2026_{temperature_shift:+.1f}C.csv",
                    mime="text/csv", key="download_forecast", use_container_width=True,
                )
            with dl_summary:
                st.download_button(
                    f"Download {forecast_frequency.lower()} summary",
                    data=forecast_table.to_csv(index=False),
                    file_name=f"gull_grind_{forecast_frequency.lower()}_{temperature_shift:+.1f}C.csv",
                    mime="text/csv", key="download_forecast_summary", use_container_width=True,
                )
            st.caption("Exports reflect the selected locations and temperature scenario; they do not overwrite the baseline forecast.")

        # -----------------------------------
        # 17. Forecast reliability
        # -----------------------------------
        with st.expander("Forecast reliability", expanded=False):
            model_performance = get_model_performance()
            model_performance = model_performance[
                model_performance["Store"].isin(selected_stores)
            ].copy()

            st.caption("2025 backtesting shows how each location's selected method performed on historical validation data.")
            reliability = px.bar(
                model_performance.sort_values("Validation MAPE (%)"),
                x="Validation MAPE (%)", y="Store", color="Store",
                color_discrete_map=STORE_COLORS, orientation="h",
                title="Weekly forecast error · lower is better",
                labels={"Store": "Location", "Validation MAPE (%)": "Average weekly absolute error (%)"},
                custom_data=["Method", "Validation bias (%)", "Historical R-squared"],
            )
            reliability.update_traces(
                texttemplate="%{x:.1f}%", textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>MAPE: %{x:.2f}%<br>Method: %{customdata[0]}"
                              "<br>Bias: %{customdata[1]:+.2f}%"
                              "<br>Historical R²: %{customdata[2]:.3f}<extra></extra>",
            )
            reliability.update_layout(showlegend=False, height=335,
                                      yaxis={"categoryorder": "total descending"})
            reliability.update_xaxes(ticksuffix="%", rangemode="tozero")
            render_chart(reliability)
            st.caption("Compare average absolute weekly forecast errors; a shorter bar indicates lower validation error.")
            bias_chart = px.bar(
                model_performance.sort_values("Validation bias (%)"),
                x="Validation bias (%)", y="Store", orientation="h",
                color="Store", color_discrete_map=STORE_COLORS,
                title="Forecast bias · negative means underprediction",
                labels={"Store": "Location", "Validation bias (%)": "Validation bias (%)"},
            )
            bias_chart.update_traces(
                texttemplate="%{x:+.1f}%", textposition="outside", cliponaxis=False,
                hovertemplate="%{y}<br>Validation bias: %{x:+.2f}%<extra></extra>",
            )
            bias_chart.update_layout(showlegend=False, height=335)
            bias_chart.update_xaxes(ticksuffix="%", zeroline=True, zerolinewidth=2, rangemode="tozero")
            render_chart(bias_chart)
            st.caption(
                "MAPE measures average absolute weekly percentage error; bias indicates "
                "the direction of forecast error. Historical R² measures historical fit, "
                "not out-of-sample accuracy. Model selection used the same 2025 validation year."
            )
            if st.checkbox("Show model methods and validation statistics", key="gg_reliability_table"):
                st.dataframe(
                    model_performance, hide_index=True, use_container_width=True,
                    column_config={
                        "Historical R-squared": st.column_config.NumberColumn("Historical R²", format="%.3f"),
                        "Validation MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "Validation bias (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )
            st.download_button(
                "Download model validation statistics",
                data=model_performance.to_csv(index=False),
                file_name="gull_grind_model_validation.csv", mime="text/csv",
                key="gg_download_validation",
            )

        with st.expander("How are these forecasts calculated?"):

            st.markdown(dedent("""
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
            """))


def show_about():
    # -----------------------------------
    # 18. About the Data
    # -----------------------------------

    st.title("About the Data")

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

    st.markdown(dedent("""
    The dashboard uses three supplied datasets representing
    the operations of Gull & Grind across five Niagara locations.

    All monetary values are expressed in Canadian dollars.
    The datasets represent a simulated business environment.
    """))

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
            "Location characteristics",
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
            ]].rename(columns=HISTORICAL_DISPLAY_NAMES),
            hide_index=True,
            use_container_width=True
        )

    # Analytical definitions

    st.subheader("How Performance Is Measured")

    with st.expander("Performance indicators"):

        st.markdown(dedent("""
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
        """))

    with st.expander("Data treatment and comparability"):

        st.markdown(dedent("""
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
        """))

    with st.expander("Interpretation and limitations"):

        st.markdown(dedent("""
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
        """))

    st.caption(
        "Source: Gull & Grind supplied business datasets."
    )

# Run one selected page. Empty store selection is handled before chart creation.
PAGES = {
    "Overview": show_overview,
    "Sales Performance": show_sales,
    "Demand Patterns": show_demand,
    "Weather & Demand": show_weather,
    "Operational Efficiency": show_efficiency,
    "2026 Sales Outlook": show_forecast,
    "About the Data": show_about,
}

if not selected_stores and not about_page:
    st.title(page)
    st.info("Select at least one store in the reporting filter bar to continue.")
else:
    PAGES[page]()

st.divider()
st.caption("Gull & Grind · Operations Intelligence")
