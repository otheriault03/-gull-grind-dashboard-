
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

from pathlib import Path
from functools import lru_cache


# -----------------------------------
# 1. Configuration
# -----------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"

SELECTED_MODELS = {
    "Brock University Campus": "Previous year",
    "Downtown St. Catharines": "Seasonal",
    "Niagara Falls Clifton Hill": "Previous year",
    "Niagara-on-the-Lake": "Previous year",
    "Port Dalhousie Waterfront": "Seasonal"
}

VALIDATION_MAPE = 12.25

PRICE_INCREASE_DATE = pd.Timestamp("2026-04-01")

PRICE_INCREASE = 1.03


# -----------------------------------
# 2. Historical model performance
# -----------------------------------

def get_model_performance():

    return pd.DataFrame({
        "Store": [
            "Brock University Campus",
            "Downtown St. Catharines",
            "Niagara Falls Clifton Hill",
            "Niagara-on-the-Lake",
            "Port Dalhousie Waterfront"
        ],
        "Method": [
            "Previous year",
            "Seasonal",
            "Previous year",
            "Previous year",
            "Seasonal"
        ],
        "Historical R-squared": [
            0.7399,
            0.6207,
            0.5658,
            0.7258,
            0.6325
        ],
        "Validation MAPE (%)": [
            9.15,
            5.71,
            25.29,
            7.83,
            13.82
        ],
        "Validation bias (%)": [
            -7.04,
            -1.72,
            -8.09,
            -4.97,
            -8.79
        ],
        "Fit observations": [
            724,
            1437,
            227,
            1090,
            854
        ]
    })


# -----------------------------------
# 3. Prepare forecasting variables
# -----------------------------------

def prepare_calendar(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df["holiday"] = df["holiday"].fillna("None")

    df["event"] = df["event"].fillna("None")

    df["year"] = df["date"].dt.year

    df["month"] = df["date"].dt.month

    df["weekday_num"] = df["date"].dt.day_of_week

    df["week_start"] = (
        df["date"]
        - pd.to_timedelta(df["weekday_num"], unit="D")
    )

    df["is_holiday"] = (
        df["holiday"] != "None"
    ).astype(int)

    df["is_event"] = (
        df["event"] != "None"
    ).astype(int)

    return df


# -----------------------------------
# 4. Load and estimate production models
# -----------------------------------

@lru_cache(maxsize=1)
def load_forecast_resources():

    sales = pd.read_csv(
        DATA_DIR / "gull_grind_daily_sales.csv"
    )

    calendar = pd.read_csv(
        DATA_DIR / "gull_grind_calendar_2026.csv"
    )

    sales = prepare_calendar(sales)

    calendar = prepare_calendar(calendar)

    history = sales[
        sales["open"] == 1
    ].dropna(
        subset=["total_sales"]
    ).copy()

    history["temperature_squared"] = (
        history["temp_high_c"] ** 2
    )

    # Typical monthly weather

    typical_weather = (
        sales[[
            "date",
            "month",
            "temp_high_c",
            "precip_mm"
        ]]
        .drop_duplicates(subset=["date"])
        .groupby("month")
        .agg(
            typical_temperature=("temp_high_c", "mean"),
            typical_precipitation=("precip_mm", "mean")
        )
        .reset_index()
    )

    # Seasonal averages

    seasonal = (
        history.groupby(
            ["store_id", "month", "weekday_num"]
        )["total_sales"]
        .mean()
        .reset_index(name="seasonal_forecast")
    )

    weekday = (
        history.groupby(
            ["store_id", "weekday_num"]
        )["total_sales"]
        .mean()
        .reset_index(name="weekday_forecast")
    )

    store_average = (
        history.groupby("store_id")["total_sales"]
        .mean()
        .reset_index(name="store_average")
    )

    # Previous-year observations

    reference = history[[
        "date",
        "store_id",
        "total_sales"
    ]].copy()

    reference["date"] += pd.Timedelta(weeks=52)

    reference = reference.rename(
        columns={
            "total_sales": "previous_year_forecast"
        }
    )

    # Weather and fallback regression models

    regression_history = history.dropna(
        subset=["temp_high_c", "precip_mm"]
    )

    regression_models = {}

    for store_name, store_data in (
        regression_history.groupby("store_name")
    ):

        formula = (
            "total_sales ~ temp_high_c "
            "+ temperature_squared "
            "+ precip_mm "
            "+ C(weekday_num) "
            "+ is_holiday "
            "+ is_event "
            "+ promo"
        )

        if store_name == "Brock University Campus":

            formula += " + C(brock_session)"

        # Preserve the specification used during validation

        training_subset = store_data[
            store_data["year"] < 2025
        ]

        if training_subset["is_holiday"].nunique() <= 1:

            formula = formula.replace(
                " + is_holiday", ""
            )

        regression_models[store_name] = smf.ols(
            formula=formula,
            data=store_data
        ).fit()

    return {
        "calendar": calendar,
        "typical_weather": typical_weather,
        "seasonal": seasonal,
        "weekday": weekday,
        "store_average": store_average,
        "reference": reference,
        "regression_models": regression_models
    }


# -----------------------------------
# 5. Generate 2026 forecasts
# -----------------------------------

def generate_2026_forecast(temperature_shift=0):

    resources = load_forecast_resources()

    future = resources["calendar"].copy()

    # Apply weather scenario

    future = future.merge(
        resources["typical_weather"],
        on="month",
        how="left"
    )

    future["temp_high_c"] = (
        future["typical_temperature"]
        + temperature_shift
    )

    future["precip_mm"] = (
        future["typical_precipitation"]
    )

    future["temperature_squared"] = (
        future["temp_high_c"] ** 2
    )

    # Seasonal forecasting

    future = future.merge(
        resources["seasonal"],
        on=["store_id", "month", "weekday_num"],
        how="left"
    )

    future = future.merge(
        resources["weekday"],
        on=["store_id", "weekday_num"],
        how="left"
    )

    future = future.merge(
        resources["store_average"],
        on="store_id",
        how="left"
    )

    future["seasonal_forecast"] = (
        future["seasonal_forecast"]
        .fillna(future["weekday_forecast"])
        .fillna(future["store_average"])
    )

    # Regression and incremental weather effects

    future["fallback_forecast"] = 0.0

    future["scenario_adjustment"] = 0.0

    for store_name, model in (
        resources["regression_models"].items()
    ):

        mask = (
            (future["store_name"] == store_name)
            & (future["open"] == 1)
        )

        subset = future.loc[mask]

        if subset.empty:
            continue

        future.loc[mask, "fallback_forecast"] = (
            model.predict(subset).clip(lower=0)
        )

        beta_t = model.params.get(
            "temp_high_c", 0
        )

        beta_t2 = model.params.get(
            "temperature_squared", 0
        )

        typical_temp = subset["typical_temperature"]

        scenario_temp = subset["temp_high_c"]

        future.loc[mask, "scenario_adjustment"] = (
            beta_t * (scenario_temp - typical_temp)
            + beta_t2 * (
                scenario_temp ** 2
                - typical_temp ** 2
            )
        )

    # Previous-year forecasting

    future = future.merge(
        resources["reference"],
        on=["date", "store_id"],
        how="left",
        validate="one_to_one"
    )

    previous_available = (
        future["previous_year_forecast"].notna()
    )

    future.loc[
        previous_available,
        "previous_year_forecast"
    ] += future.loc[
        previous_available,
        "scenario_adjustment"
    ]

    future["previous_year_forecast"] = (
        future["previous_year_forecast"]
        .fillna(future["fallback_forecast"])
        .clip(lower=0)
    )

    future["seasonal_forecast"] = (
        future["seasonal_forecast"]
        + future["scenario_adjustment"]
    ).clip(lower=0)

    # Select forecasting method by store

    future["selected_model"] = (
        future["store_name"].map(SELECTED_MODELS)
    )

    future["forecast_total_sales"] = np.where(
        future["selected_model"] == "Seasonal",
        future["seasonal_forecast"],
        future["previous_year_forecast"]
    )

    # Scheduled price increase

    price_mask = (
        future["date"] >= PRICE_INCREASE_DATE
    )

    future.loc[
        price_mask,
        "forecast_total_sales"
    ] *= PRICE_INCREASE

    # Closed stores

    future.loc[
        future["open"] == 0,
        "forecast_total_sales"
    ] = 0.0

    future["forecast_total_sales"] = (
        future["forecast_total_sales"].clip(lower=0)
    )

    # Validation

    assert len(future) == 1825

    assert not future.duplicated(
        subset=["date", "store_id"]
    ).any()

    assert future["selected_model"].notna().all()

    assert future["forecast_total_sales"].notna().all()

    assert np.isfinite(
        future["forecast_total_sales"]
    ).all()

    assert (
        future.loc[
            future["open"] == 0,
            "forecast_total_sales"
        ] == 0
    ).all()

    return future


# -----------------------------------
# 6. Independent engine testing
# -----------------------------------

if __name__ == "__main__":

    baseline = generate_2026_forecast(0)

    cooler = generate_2026_forecast(-3)

    warmer = generate_2026_forecast(3)

    print("\nFORECAST ENGINE TEST")

    print("Forecast rows:", len(baseline))

    print(
        "Baseline total:",
        round(baseline["forecast_total_sales"].sum(), 2)
    )

    print(
        "Cooler scenario:",
        round(cooler["forecast_total_sales"].sum(), 2)
    )

    print(
        "Warmer scenario:",
        round(warmer["forecast_total_sales"].sum(), 2)
    )

    print("\nMODEL PERFORMANCE")

    print(
        get_model_performance().to_string(index=False)
    )

    # Compare engine output with original submission CSV

    original = pd.read_csv(
        DATA_DIR.parent / "forecast_2026.csv"
    )

    original["date"] = pd.to_datetime(
        original["date"]
    )

    comparison = baseline[[
        "date",
        "store_id",
        "forecast_total_sales"
    ]].merge(
        original,
        on=["date", "store_id"],
        suffixes=("_engine", "_original"),
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    assert len(comparison) == 1825

    assert (comparison["_merge"] == "both").all()

    difference = (
        comparison["forecast_total_sales_engine"].round(2)
        - comparison["forecast_total_sales_original"]
    ).abs()

    print(
        "\nMaximum difference from original CSV:",
        round(difference.max(), 4)
    )

    assert difference.max() < 0.011

    print("\nAll engine tests passed.")
