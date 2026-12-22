import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path

# -----------------------------------
# 1. Load forecasting datasets
# -----------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"

sales = pd.read_csv(
    DATA_DIR / "gull_grind_daily_sales.csv"
)

calendar = pd.read_csv(
    DATA_DIR / "gull_grind_calendar_2026.csv"
)

stores = pd.read_csv(
    DATA_DIR / "gull_grind_stores.csv"
)

# -----------------------------------
# 2. Prepare modelling variables
# -----------------------------------

for df in [sales, calendar]:

    df["date"] = pd.to_datetime(df["date"])

    df["holiday"] = df["holiday"].fillna("None")
    df["event"] = df["event"].fillna("None")

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.day_name()
    df["weekday_num"] = df["date"].dt.dayofweek

    df["week_start"] = (
        df["date"]
        - pd.to_timedelta(df["weekday_num"], unit="D")
    )

# -----------------------------------
# 3. Establish modelling sample
# -----------------------------------

model_data = sales[
    sales["open"] == 1
].dropna(
    subset=["total_sales"]
).copy()

training_data = model_data[
    model_data["year"] < 2025
].copy()

testing_data = model_data[
    model_data["year"] == 2025
].copy()

# -----------------------------------
# 4. Validate modelling samples
# -----------------------------------

print("Historical modelling observations:", len(model_data))
print("Training observations:", len(training_data))
print("Testing observations:", len(testing_data))

sample_summary = pd.concat(
    [
        training_data.groupby("store_name").size().rename("Training"),
        testing_data.groupby("store_name").size().rename("Testing")
    ],
    axis=1
)

print(sample_summary)
# -----------------------------------
# 5. Seasonal forecasting baseline
# -----------------------------------

baseline_averages = (
    training_data
    .groupby(["store_id", "month", "weekday_num"])
    ["total_sales"]
    .mean()
    .reset_index(name="baseline_forecast")
)

baseline_test = testing_data.merge(
    baseline_averages,
    on=["store_id", "month", "weekday_num"],
    how="left"
)

# Fallback: average by store and weekday
weekday_averages = (
    training_data
    .groupby(["store_id", "weekday_num"])
    ["total_sales"]
    .mean()
    .reset_index(name="weekday_forecast")
)

baseline_test = baseline_test.merge(
    weekday_averages,
    on=["store_id", "weekday_num"],
    how="left"
)

baseline_test["baseline_forecast"] = (
    baseline_test["baseline_forecast"]
    .fillna(baseline_test["weekday_forecast"])
)

# Validate baseline predictions
print("\nBASELINE FORECAST")

print(
    baseline_test[[
        "date",
        "store_name",
        "total_sales",
        "baseline_forecast"
    ]].head(10)
)

print(
    "\nMissing predictions:",
    baseline_test["baseline_forecast"].isna().sum()
)
# -----------------------------------
# 6. Forecast accuracy evaluation
# -----------------------------------

def evaluate_forecast(df, forecast_column):

    if df[forecast_column].isna().any():
        raise ValueError("Forecast contains missing predictions.")

    weekly_results = (
        df.groupby(["store_name", "week_start"])
        .agg(
            actual_sales=("total_sales", "sum"),
            forecast_sales=(forecast_column, "sum"),
            observations=("total_sales", "count")
        )
        .reset_index()
    )

    # Exclude weeks without positive actual sales
    weekly_results = weekly_results[
        weekly_results["actual_sales"] > 0
    ].copy()

    weekly_results["absolute_pct_error"] = (
        (
            weekly_results["actual_sales"]
            - weekly_results["forecast_sales"]
        ).abs()
        / weekly_results["actual_sales"]
    ) * 100

    overall_mape = (
        weekly_results["absolute_pct_error"].mean()
    )

    store_mape = (
        weekly_results
        .groupby("store_name")["absolute_pct_error"]
        .mean()
        .sort_values()
    )

    return overall_mape, store_mape, weekly_results


baseline_mape, baseline_store_mape, baseline_weekly = (
    evaluate_forecast(
        baseline_test,
        "baseline_forecast"
    )
)

print("\nBASELINE FORECAST ACCURACY")

print(f"Overall weekly MAPE: {baseline_mape:.2f}%")

print("\nWeekly MAPE by store:")

print(baseline_store_mape.round(2))

print("\nStore-weeks evaluated:", len(baseline_weekly))
# -----------------------------------
# 7. Regression model preparation
# -----------------------------------

origin_date = sales["date"].min()

for df in [training_data, testing_data]:

    df["time_trend"] = (
        (df["date"] - origin_date).dt.days / 365.25
    )

    df["temperature_squared"] = (
        df["temp_high_c"] ** 2
    )

    df["is_holiday"] = (
        df["holiday"] != "None"
    ).astype(int)

    df["is_event"] = (
        df["event"] != "None"
    ).astype(int)

regression_training = training_data.dropna(
    subset=["temp_high_c", "precip_mm"]
).copy()

store_models = {}
model_results = []

for store_name, store_data in regression_training.groupby(
    "store_name"
):

    formula = (
        "total_sales ~ temp_high_c "
        "+ temperature_squared "
        "+ precip_mm "
        "+ C(weekday_num) "
        "+ is_holiday "
        "+ is_event "
        "+ promo "
        "+ time_trend"
    )

    if store_name == "Brock University Campus":
        formula += " + C(brock_session)"

    if store_data["is_holiday"].nunique() <= 1:
        formula = formula.replace(" + is_holiday", "")

    model = smf.ols(
        formula=formula,
        data=store_data
    ).fit()

    store_models[store_name] = model

    model_results.append({
        "Store": store_name,
        "Observations": int(model.nobs),
        "R-squared": model.rsquared,
        "Adjusted R-squared": model.rsquared_adj
    })

model_summary = pd.DataFrame(model_results)

print("\nREGRESSION MODEL FIT")
print(model_summary.round(4).to_string(index=False))

print("\nModels successfully estimated:", len(store_models))
# -----------------------------------
# 8. Regression diagnostics
# -----------------------------------

diagnostic_results = []

for store_name, model in store_models.items():

    design_matrix = model.model.exog

    number_of_columns = design_matrix.shape[1]

    matrix_rank = np.linalg.matrix_rank(
        design_matrix
    )

    constant_variables = [
        name
        for name, column in zip(
            model.model.exog_names,
            design_matrix.T
        )
        if np.ptp(column) == 0
        and name != "Intercept"
    ]

    diagnostic_results.append({
        "Store": store_name,
        "Columns": number_of_columns,
        "Matrix rank": matrix_rank,
        "Rank deficiency": number_of_columns - matrix_rank,
        "Constant variables": ", ".join(
            constant_variables
        ) or "None"
    })

diagnostic_summary = pd.DataFrame(
    diagnostic_results
)

print("\nREGRESSION DIAGNOSTICS")

print(
    diagnostic_summary.to_string(index=False)
)
# -----------------------------------
# 9. Typical weather estimates
# -----------------------------------

historical_weather = (
    sales[sales["year"] < 2025]
    [["date", "month", "temp_high_c", "precip_mm"]]
    .drop_duplicates(subset=["date"])
    .copy()
)

typical_weather = (
    historical_weather
    .groupby("month")
    .agg(
        typical_temperature=("temp_high_c", "mean"),
        typical_precipitation=("precip_mm", "mean")
    )
    .reset_index()
)

print("\nTYPICAL MONTHLY WEATHER")

print(
    typical_weather.round(2).to_string(index=False)
)
# -----------------------------------
# 10. Regression forecast validation
# -----------------------------------

regression_test = testing_data.merge(
    typical_weather,
    on="month",
    how="left"
)

# Replace observed weather with typical weather
regression_test["temp_high_c"] = (
    regression_test["typical_temperature"]
)

regression_test["precip_mm"] = (
    regression_test["typical_precipitation"]
)

# Recalculate squared temperature
regression_test["temperature_squared"] = (
    regression_test["temp_high_c"] ** 2
)

# Initialize forecast column
regression_test["regression_forecast"] = np.nan

# Generate predictions for each store
for store_name, model in store_models.items():

    store_mask = (
        regression_test["store_name"] == store_name
    )

    predictions = model.predict(
        regression_test.loc[store_mask]
    )

    regression_test.loc[
        store_mask,
        "regression_forecast"
    ] = predictions.clip(lower=0)

print("\nREGRESSION FORECAST")

print(
    regression_test[[
        "date",
        "store_name",
        "total_sales",
        "regression_forecast"
    ]].head(10)
)

print(
    "\nMissing regression predictions:",
    regression_test["regression_forecast"].isna().sum()
)

# Evaluate regression forecasting accuracy
regression_mape, regression_store_mape, regression_weekly = (
    evaluate_forecast(
        regression_test,
        "regression_forecast"
    )
)

print("\nREGRESSION FORECAST ACCURACY")

print(f"Overall weekly MAPE: {regression_mape:.2f}%")

print("\nWeekly MAPE by store:")
print(regression_store_mape.round(2))

# Compare forecasting methods
forecast_comparison = pd.concat(
    [
        baseline_store_mape.rename("Baseline MAPE"),
        regression_store_mape.rename("Regression MAPE")
    ],
    axis=1
)

forecast_comparison["Improvement (pp)"] = (
    forecast_comparison["Baseline MAPE"]
    - forecast_comparison["Regression MAPE"]
)

print("\nFORECAST MODEL COMPARISON")
print(forecast_comparison.round(2))

print(
    f"\nOverall improvement: "
    f"{baseline_mape - regression_mape:.2f} "
    "percentage points"
)
# -----------------------------------
# 11. Investigate estimated time trends
# -----------------------------------

trend_results = []

for store_name, model in store_models.items():

    average_sales = (
        regression_training.loc[
            regression_training["store_name"] == store_name,
            "total_sales"
        ].mean()
    )

    annual_trend = model.params.get(
        "time_trend", np.nan
    )

    trend_results.append({
        "Store": store_name,
        "Average daily sales": average_sales,
        "Estimated annual change": annual_trend,
        "Annual change relative to mean (%)": (
            annual_trend / average_sales
        ) * 100,
        "Trend p-value": model.pvalues.get(
            "time_trend", np.nan
        )
    })

trend_summary = pd.DataFrame(trend_results)

print("\nESTIMATED TIME TRENDS")
print(trend_summary.round(3).to_string(index=False))
# -----------------------------------
# 12. Regression without time trend
# -----------------------------------

no_trend_models = {}
no_trend_results = []

for store_name, store_data in regression_training.groupby(
    "store_name"
):

    # Reuse the original specification
    original_formula = (
        store_models[store_name].model.formula
    )

    # Remove the time trend
    formula = original_formula.replace(
        " + time_trend", ""
    )

    model = smf.ols(
        formula=formula,
        data=store_data
    ).fit()

    no_trend_models[store_name] = model

    no_trend_results.append({
        "Store": store_name,
        "R-squared": model.rsquared,
        "Adjusted R-squared": model.rsquared_adj
    })

print("\nNO-TREND REGRESSION FIT")

print(
    pd.DataFrame(no_trend_results)
    .round(4)
    .to_string(index=False)
)

# Generate forecasts using typical weather
no_trend_test = regression_test.copy()

no_trend_test["no_trend_forecast"] = np.nan

for store_name, model in no_trend_models.items():

    store_mask = (
        no_trend_test["store_name"] == store_name
    )

    predictions = model.predict(
        no_trend_test.loc[store_mask]
    )

    no_trend_test.loc[
        store_mask,
        "no_trend_forecast"
    ] = predictions.clip(lower=0)

# Evaluate forecasting accuracy
no_trend_mape, no_trend_store_mape, no_trend_weekly = (
    evaluate_forecast(
        no_trend_test,
        "no_trend_forecast"
    )
)

print("\nNO-TREND FORECAST ACCURACY")

print(f"Overall weekly MAPE: {no_trend_mape:.2f}%")

# Compare all three models
three_model_comparison = pd.concat(
    [
        baseline_store_mape.rename("Seasonal baseline"),
        regression_store_mape.rename("Full regression"),
        no_trend_store_mape.rename("No-trend regression")
    ],
    axis=1
)

print("\nTHREE-MODEL COMPARISON")
print(three_model_comparison.round(2))

print("\nOVERALL MODEL ACCURACY")
print(f"Seasonal baseline:   {baseline_mape:.2f}%")
print(f"Full regression:     {regression_mape:.2f}%")
print(f"No-trend regression: {no_trend_mape:.2f}%")
# -----------------------------------
# 13. Previous-year forecasting
# -----------------------------------

previous_year_sales = training_data[[
    "date",
    "store_id",
    "total_sales"
]].copy()

# Shift historical observations forward by 52 weeks
previous_year_sales["date"] = (
    previous_year_sales["date"]
    + pd.Timedelta(weeks=52)
)

previous_year_sales = previous_year_sales.rename(
    columns={"total_sales": "previous_year_forecast"}
)

previous_year_test = no_trend_test.merge(
    previous_year_sales,
    on=["date", "store_id"],
    how="left"
)

# Identify where fallback predictions are required
previous_year_test["fallback_used"] = (
    previous_year_test["previous_year_forecast"].isna()
)

# Use no-trend regression where history is unavailable
previous_year_test["previous_year_forecast"] = (
    previous_year_test["previous_year_forecast"]
    .fillna(previous_year_test["no_trend_forecast"])
)

# Evaluate forecast accuracy
previous_year_mape, previous_year_store_mape, previous_year_weekly = (
    evaluate_forecast(
        previous_year_test,
        "previous_year_forecast"
    )
)

print("\nPREVIOUS-YEAR FORECAST ACCURACY")

print(f"Overall weekly MAPE: {previous_year_mape:.2f}%")

print("\nFallback observations by store:")

print(
    previous_year_test.groupby("store_name")
    ["fallback_used"].sum()
)

# Compare all four forecasting methods
four_model_comparison = pd.concat(
    [
        baseline_store_mape.rename("Seasonal"),
        regression_store_mape.rename("Full regression"),
        no_trend_store_mape.rename("No-trend"),
        previous_year_store_mape.rename("Previous year")
    ],
    axis=1
)

print("\nFOUR-MODEL COMPARISON")
print(four_model_comparison.round(2))

print("\nOVERALL MODEL ACCURACY")
print(f"Seasonal baseline:   {baseline_mape:.2f}%")
print(f"Full regression:     {regression_mape:.2f}%")
print(f"No-trend regression: {no_trend_mape:.2f}%")
print(f"Previous year:       {previous_year_mape:.2f}%")
# -----------------------------------
# 14. Ensemble forecasting
# -----------------------------------

ensemble_test = previous_year_test.merge(
    baseline_test[[
        "date",
        "store_id",
        "baseline_forecast"
    ]],
    on=["date", "store_id"],
    how="left"
)

ensemble_test["ensemble_forecast"] = (
    ensemble_test["baseline_forecast"]
    + ensemble_test["no_trend_forecast"]
    + ensemble_test["previous_year_forecast"]
) / 3

ensemble_mape, ensemble_store_mape, ensemble_weekly = (
    evaluate_forecast(
        ensemble_test,
        "ensemble_forecast"
    )
)

five_model_comparison = pd.concat(
    [
        four_model_comparison,
        ensemble_store_mape.rename("Ensemble")
    ],
    axis=1
)

print("\nFIVE-MODEL COMPARISON")
print(five_model_comparison.round(2))

print("\nOVERALL MODEL ACCURACY")
print(f"Seasonal baseline:   {baseline_mape:.2f}%")
print(f"Full regression:     {regression_mape:.2f}%")
print(f"No-trend regression: {no_trend_mape:.2f}%")
print(f"Previous year:       {previous_year_mape:.2f}%")
print(f"Ensemble:            {ensemble_mape:.2f}%")
# -----------------------------------
# 15. Store-specific model selection
# -----------------------------------

model_columns = {
    "Seasonal": "baseline_forecast",
    "Full regression": "regression_forecast",
    "No-trend": "no_trend_forecast",
    "Previous year": "previous_year_forecast",
    "Ensemble": "ensemble_forecast"
}

best_models = five_model_comparison.idxmin(axis=1)

ensemble_test["selected_model"] = (
    ensemble_test["store_name"].map(best_models)
)

ensemble_test["hybrid_forecast"] = np.nan

for model_name, forecast_column in model_columns.items():

    model_mask = (
        ensemble_test["selected_model"] == model_name
    )

    ensemble_test.loc[
        model_mask,
        "hybrid_forecast"
    ] = ensemble_test.loc[
        model_mask,
        forecast_column
    ]

hybrid_mape, hybrid_store_mape, hybrid_weekly = (
    evaluate_forecast(
        ensemble_test,
        "hybrid_forecast"
    )
)

selection_summary = pd.concat(
    [
        best_models.rename("Selected model"),
        hybrid_store_mape.rename("Weekly MAPE")
    ],
    axis=1
)

print("\nFINAL MODEL SELECTION")
print(selection_summary.round(2))

print(f"\nHybrid weekly MAPE: {hybrid_mape:.2f}%")

# -----------------------------------
# 16. Additional forecasting functions
# -----------------------------------

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score


def prepare_features(df):

    df = df.copy()

    df["time_trend"] = (
        (df["date"] - origin_date).dt.days / 365.25
    )

    df["temperature_squared"] = df["temp_high_c"] ** 2

    df["is_holiday"] = (
        df["holiday"] != "None"
    ).astype(int)

    df["is_event"] = (
        df["event"] != "None"
    ).astype(int)

    day_of_year = df["date"].dt.dayofyear

    df["season_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )

    df["season_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    return df


def calculate_typical_weather(history):

    return (
        history[[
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


def apply_typical_weather(df, weather_table, temperature_shift=0):

    df = df.drop(
        columns=[
            "typical_temperature",
            "typical_precipitation"
        ],
        errors="ignore"
    ).copy()

    df = df.merge(
        weather_table,
        on="month",
        how="left"
    )

    df["temp_high_c"] = (
        df["typical_temperature"] + temperature_shift
    )

    df["precip_mm"] = df["typical_precipitation"]

    return prepare_features(df)


def weather_normalized_predictions(df, history, models):

    reference = history[[
        "date",
        "store_id",
        "total_sales",
        "temp_high_c",
        "precip_mm"
    ]].copy()

    reference["date"] += pd.Timedelta(weeks=52)

    reference = reference.rename(columns={
        "total_sales": "reference_sales",
        "temp_high_c": "reference_temperature",
        "precip_mm": "reference_precipitation"
    })

    result = df.merge(
        reference,
        on=["date", "store_id"],
        how="left",
        validate="one_to_one"
    )

    result["weather_normalized_forecast"] = (
        result["no_trend_forecast"]
    )

    result["weather_adjustment"] = np.nan

    result["normalization_available"] = (
        result[[
            "reference_sales",
            "reference_temperature",
            "reference_precipitation",
            "temp_high_c",
            "precip_mm"
        ]].notna().all(axis=1)
    )

    for store_name, model in models.items():

        mask = (
            (result["store_name"] == store_name)
            & result["normalization_available"]
        )

        subset = result.loc[mask]

        beta_t = model.params.get("temp_high_c", 0)
        beta_t2 = model.params.get("temperature_squared", 0)
        beta_p = model.params.get("precip_mm", 0)

        historical_effect = (
            beta_t * subset["reference_temperature"]
            + beta_t2 * subset["reference_temperature"] ** 2
            + beta_p * subset["reference_precipitation"]
        )

        forecast_effect = (
            beta_t * subset["temp_high_c"]
            + beta_t2 * subset["temp_high_c"] ** 2
            + beta_p * subset["precip_mm"]
        )

        adjustment = forecast_effect - historical_effect

        result.loc[mask, "weather_adjustment"] = adjustment

        result.loc[mask, "weather_normalized_forecast"] = (
            subset["reference_sales"] + adjustment
        ).clip(lower=0)

    return result


weather_normalized_test = weather_normalized_predictions(
    ensemble_test,
    training_data,
    no_trend_models
)

normalized_mape, normalized_store_mape, normalized_weekly = (
    evaluate_forecast(
        weather_normalized_test,
        "weather_normalized_forecast"
    )
)

print("\nWEATHER-NORMALIZED FORECAST")

print(f"Weekly MAPE: {normalized_mape:.2f}%")

print(normalized_store_mape.round(2))

print("\nWEATHER ADJUSTMENT DIAGNOSTICS")

print(
    weather_normalized_test.groupby("store_name")
    .agg(
        normalized_days=("normalization_available", "sum"),
        average_adjustment=("weather_adjustment", "mean"),
        minimum_adjustment=("weather_adjustment", "min"),
        maximum_adjustment=("weather_adjustment", "max")
    )
    .round(2)
)


# -----------------------------------
# 17. Machine learning models
# -----------------------------------

numeric_features = [
    "temp_high_c",
    "precip_mm",
    "season_sin",
    "season_cos",
    "is_holiday",
    "is_event",
    "promo"
]

categorical_features = [
    "store_name",
    "weekday_num",
    "brock_session"
]

feature_columns = numeric_features + categorical_features


def build_ml_model(model_type):

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            )
        ]
    )

    if model_type == "Random forest":

        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )

    elif model_type == "Gradient boosting":

        estimator = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            loss="squared_error",
            random_state=42
        )

    else:

        raise ValueError("Unknown machine learning model")

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator)
    ])


ml_training = prepare_features(training_data)

ml_training = ml_training.dropna(
    subset=feature_columns + ["total_sales"]
)

all_model_test = prepare_features(
    weather_normalized_test
)

ml_models = {}

ml_validation_results = {}

ml_fit_results = []

ml_forecast_columns = {
    "Random forest": "random_forest_forecast",
    "Gradient boosting": "gradient_boosting_forecast"
}

for model_name, forecast_column in ml_forecast_columns.items():

    model = build_ml_model(model_name)

    model.fit(
        ml_training[feature_columns],
        ml_training["total_sales"]
    )

    ml_models[model_name] = model

    fitted_sales = model.predict(
        ml_training[feature_columns]
    )

    historical_r2 = r2_score(
        ml_training["total_sales"],
        fitted_sales
    )

    all_model_test[forecast_column] = np.maximum(
        model.predict(all_model_test[feature_columns]),
        0
    )

    mape, store_mape, weekly = evaluate_forecast(
        all_model_test,
        forecast_column
    )

    ml_validation_results[model_name] = store_mape

    ml_fit_results.append({
        "Model": model_name,
        "Historical R-squared": historical_r2,
        "Weekly validation MAPE": mape
    })

print("\nMACHINE LEARNING RESULTS")

print(
    pd.DataFrame(ml_fit_results)
    .round(4)
    .to_string(index=False)
)


# -----------------------------------
# 18. Final model comparison and bias
# -----------------------------------

final_model_columns = {
    "Seasonal": "baseline_forecast",
    "Full regression": "regression_forecast",
    "No-trend": "no_trend_forecast",
    "Previous year": "previous_year_forecast",
    "Ensemble": "ensemble_forecast",
    "Weather normalized": "weather_normalized_forecast",
    "Random forest": "random_forest_forecast",
    "Gradient boosting": "gradient_boosting_forecast"
}

comparison_results = {}

overall_results = []

bias_results = []

for model_name, forecast_column in final_model_columns.items():

    mape, store_mape, weekly = evaluate_forecast(
        all_model_test,
        forecast_column
    )

    comparison_results[model_name] = store_mape

    overall_results.append({
        "Model": model_name,
        "Weekly MAPE": mape
    })

    for store_name, subset in weekly.groupby("store_name"):

        actual = subset["actual_sales"].sum()

        predicted = subset["forecast_sales"].sum()

        bias_pct = (
            (predicted - actual) / actual
        ) * 100

        bias_results.append({
            "Store": store_name,
            "Model": model_name,
            "Actual sales": actual,
            "Forecast sales": predicted,
            "Bias (%)": bias_pct
        })

final_comparison = pd.DataFrame(comparison_results)

bias_summary = pd.DataFrame(bias_results)

print("\nFINAL EIGHT-MODEL COMPARISON")

print(final_comparison.round(2).to_string())

print("\nOVERALL MODEL ACCURACY")

print(
    pd.DataFrame(overall_results)
    .sort_values("Weekly MAPE")
    .round(2)
    .to_string(index=False)
)

print("\nFORECAST BIAS BY MODEL AND STORE")

print(
    bias_summary.pivot(
        index="Store",
        columns="Model",
        values="Bias (%)"
    ).round(2).to_string()
)


# -----------------------------------
# 19. Final store-specific selection
# -----------------------------------

selected_models = final_comparison.idxmin(axis=1)

# Prefer a simpler model when its validation MAPE
# is within 0.5 percentage points of the best model.

simplicity_order = [
    "Seasonal",
    "Previous year",
    "No-trend",
    "Full regression",
    "Weather normalized",
    "Ensemble",
    "Random forest",
    "Gradient boosting"
]

tolerance = 0.5

for store_name in final_comparison.index:

    best_error = final_comparison.loc[store_name].min()

    for candidate in simplicity_order:

        candidate_error = final_comparison.loc[
            store_name, candidate
        ]

        if candidate_error <= best_error + tolerance:

            selected_models.loc[store_name] = candidate

            break


all_model_test["selected_model"] = (
    all_model_test["store_name"].map(selected_models)
)

all_model_test["final_forecast"] = np.nan

for model_name, forecast_column in final_model_columns.items():

    mask = all_model_test["selected_model"] == model_name

    all_model_test.loc[mask, "final_forecast"] = (
        all_model_test.loc[mask, forecast_column]
    )

final_mape, final_store_mape, final_weekly = (
    evaluate_forecast(
        all_model_test,
        "final_forecast"
    )
)

final_selection = pd.concat([
    selected_models.rename("Selected model"),
    final_store_mape.rename("Validation MAPE")
], axis=1)

selected_bias = bias_summary.merge(
    selected_models.rename("Selected model"),
    left_on="Store",
    right_index=True
)

selected_bias = selected_bias[
    selected_bias["Model"] == selected_bias["Selected model"]
]

print("\nFINAL SELECTED MODELS")

print(final_selection.round(2).to_string())

print(f"\nFinal hybrid weekly MAPE: {final_mape:.2f}%")

print("\nSELECTED MODEL BIAS")

print(
    selected_bias[[
        "Store",
        "Model",
        "Bias (%)"
    ]].round(2).to_string(index=False)
)


# -----------------------------------
# 20. Refit using all historical data
# -----------------------------------

def fit_production_models(history, selection):

    history = prepare_features(history)

    regression_history = history.dropna(
        subset=["temp_high_c", "precip_mm", "total_sales"]
    )

    full_models = {}
    no_trend_final_models = {}

    for store_name, store_data in regression_history.groupby(
        "store_name"
    ):

        formula = store_models[store_name].model.formula

        full_models[store_name] = smf.ols(
            formula=formula,
            data=store_data
        ).fit()

        no_trend_formula = formula.replace(
            " + time_trend", ""
        )

        no_trend_final_models[store_name] = smf.ols(
            formula=no_trend_formula,
            data=store_data
        ).fit()

    production_ml_models = {}

    ml_history = history.dropna(
        subset=feature_columns + ["total_sales"]
    )

    for model_name in ml_forecast_columns:

        if model_name not in selection.values:
            continue

        model = build_ml_model(model_name)

        model.fit(
            ml_history[feature_columns],
            ml_history["total_sales"]
        )

        production_ml_models[model_name] = model

    return (
        full_models,
        no_trend_final_models,
        production_ml_models
    )


production_history = model_data.copy()

production_weather = calculate_typical_weather(sales)

(
    production_full_models,
    production_no_trend_models,
    production_ml_models
) = fit_production_models(
    production_history,
    selected_models
)


# -----------------------------------
# 21. Production forecasting function
# -----------------------------------

def generate_2026_forecast(temperature_shift=0):

    future = apply_typical_weather(
        calendar,
        production_weather,
        temperature_shift
    )

    # Seasonal averages

    seasonal = (
        production_history
        .groupby(["store_id", "month", "weekday_num"])
        ["total_sales"]
        .mean()
        .reset_index(name="baseline_forecast")
    )

    weekday = (
        production_history
        .groupby(["store_id", "weekday_num"])
        ["total_sales"]
        .mean()
        .reset_index(name="weekday_forecast")
    )

    store_average = (
        production_history
        .groupby("store_id")["total_sales"]
        .mean()
        .reset_index(name="store_average")
    )

    future = future.merge(
        seasonal,
        on=["store_id", "month", "weekday_num"],
        how="left"
    )

    future = future.merge(
        weekday,
        on=["store_id", "weekday_num"],
        how="left"
    )

    future = future.merge(
        store_average,
        on="store_id",
        how="left"
    )

    future["baseline_forecast"] = (
        future["baseline_forecast"]
        .fillna(future["weekday_forecast"])
        .fillna(future["store_average"])
    )

    # Regression forecasts

    future["regression_forecast"] = 0.0

    future["no_trend_forecast"] = 0.0

    future["scenario_adjustment"] = 0.0

    for store_name in production_full_models:

        mask = (
            (future["store_name"] == store_name)
            & (future["open"] == 1)
        )

        subset = future.loc[mask]

        if subset.empty:
            continue

        full_model = production_full_models[store_name]

        no_trend_model = (
            production_no_trend_models[store_name]
        )

        future.loc[mask, "regression_forecast"] = (
            full_model.predict(subset).clip(lower=0)
        )

        future.loc[mask, "no_trend_forecast"] = (
            no_trend_model.predict(subset).clip(lower=0)
        )

        beta_t = no_trend_model.params.get("temp_high_c", 0)

        beta_t2 = no_trend_model.params.get(
            "temperature_squared", 0
        )

        typical_temp = subset["typical_temperature"]

        scenario_temp = subset["temp_high_c"]

        future.loc[mask, "scenario_adjustment"] = (
            beta_t * (scenario_temp - typical_temp)
            + beta_t2 * (
                scenario_temp ** 2 - typical_temp ** 2
            )
        )

    # Previous-year forecasts

    reference = production_history[[
        "date",
        "store_id",
        "total_sales"
    ]].copy()

    reference["date"] += pd.Timedelta(weeks=52)

    reference = reference.rename(columns={
        "total_sales": "previous_year_forecast"
    })

    future = future.merge(
        reference,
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
        .fillna(future["no_trend_forecast"])
        .clip(lower=0)
    )

    # Adjust seasonal averages for weather scenarios

    future["baseline_forecast"] = (
        future["baseline_forecast"]
        + future["scenario_adjustment"]
    ).clip(lower=0)

    # Ensemble forecast

    future["ensemble_forecast"] = (
        future["baseline_forecast"]
        + future["no_trend_forecast"]
        + future["previous_year_forecast"]
    ) / 3

    # Weather-normalized forecast

    future = weather_normalized_predictions(
        future,
        production_history,
        production_no_trend_models
    )

    # Machine learning forecasts

    for model_name, model in production_ml_models.items():

        forecast_column = ml_forecast_columns[model_name]

        future[forecast_column] = 0.0

        open_mask = future["open"] == 1

        future.loc[open_mask, forecast_column] = np.maximum(
            model.predict(
                future.loc[open_mask, feature_columns]
            ),
            0
        )

    # Apply selected model to each location

    future["selected_model"] = (
        future["store_name"].map(selected_models)
    )

    future["forecast_total_sales"] = np.nan

    for model_name, forecast_column in final_model_columns.items():

        mask = future["selected_model"] == model_name

        if not mask.any():
            continue

        future.loc[mask, "forecast_total_sales"] = (
            future.loc[mask, forecast_column]
        )

    # Scheduled 3% price increase

    price_mask = future["date"] >= pd.Timestamp("2026-04-01")

    future.loc[price_mask, "forecast_total_sales"] *= 1.03

    # Closed locations generate no sales

    future.loc[
        future["open"] == 0,
        "forecast_total_sales"
    ] = 0.0

    future["forecast_total_sales"] = (
        future["forecast_total_sales"].clip(lower=0)
    )

    return future


# -----------------------------------
# 22. Generate baseline forecast
# -----------------------------------

forecast_2026 = generate_2026_forecast(
    temperature_shift=0
)

print("\n2026 FORECAST SUMMARY")

print(
    forecast_2026.groupby("store_name")
    ["forecast_total_sales"]
    .sum()
    .round(2)
)

print(
    "\nTotal forecast sales:",
    round(forecast_2026["forecast_total_sales"].sum(), 2)
)

print("\n2026 FORECAST VALIDATION")

assert len(forecast_2026) == 1825

assert not forecast_2026.duplicated(
    subset=["date", "store_id"]
).any()

assert forecast_2026["forecast_total_sales"].notna().all()

assert np.isfinite(
    forecast_2026["forecast_total_sales"]
).all()

assert (
    forecast_2026["forecast_total_sales"] >= 0
).all()

assert (
    forecast_2026.loc[
        forecast_2026["open"] == 0,
        "forecast_total_sales"
    ] == 0
).all()

assert forecast_2026["date"].min() == pd.Timestamp(
    "2026-01-01"
)

assert forecast_2026["date"].max() == pd.Timestamp(
    "2026-12-31"
)

print("All forecast validation checks passed.")


# -----------------------------------
# 23. Historical fit of selected models
# -----------------------------------

fit_summary = []

fit_history = prepare_features(
    production_history
)

for store_name, selected_model in selected_models.items():

    subset = fit_history[
        fit_history["store_name"] == store_name
    ].copy()

    if selected_model == "Seasonal":

        fitted = subset.groupby(
            ["month", "weekday_num"]
        )["total_sales"].transform("mean")

        fit_r2 = r2_score(
            subset["total_sales"],
            fitted
        )

        fit_observations = len(subset)

    elif selected_model in production_ml_models:

        subset = subset.dropna(
            subset=feature_columns
        )

        fitted = production_ml_models[
            selected_model
        ].predict(subset[feature_columns])

        fit_r2 = r2_score(
            subset["total_sales"],
            fitted
        )

        fit_observations = len(subset)

    elif selected_model in ["Full regression", "No-trend"]:

        if selected_model == "Full regression":

            model = production_full_models[store_name]

        else:

            model = production_no_trend_models[store_name]

        fit_r2 = model.rsquared

        fit_observations = int(model.nobs)

    else:

        # Evaluate lag-based methods on historical
        # observations with an available prior-year reference.

        reference = production_history[[
            "date",
            "store_id",
            "total_sales",
            "temp_high_c",
            "precip_mm"
        ]].copy()

        reference["date"] += pd.Timedelta(weeks=52)

        reference = reference.rename(columns={
            "total_sales": "reference_sales",
            "temp_high_c": "reference_temperature",
            "precip_mm": "reference_precipitation"
        })

        matched = subset.merge(
            reference,
            on=["date", "store_id"],
            how="inner"
        )

        matched = matched.dropna(
            subset=["reference_sales"]
        )

        fitted = matched["reference_sales"].copy()

        if selected_model == "Weather normalized":

            matched = matched.dropna(subset=[
                "temp_high_c",
                "precip_mm",
                "reference_temperature",
                "reference_precipitation"
            ])

            model = production_no_trend_models[store_name]

            fitted = (
                matched["reference_sales"]
                + model.params.get("temp_high_c", 0)
                * (
                    matched["temp_high_c"]
                    - matched["reference_temperature"]
                )
                + model.params.get("temperature_squared", 0)
                * (
                    matched["temp_high_c"] ** 2
                    - matched["reference_temperature"] ** 2
                )
                + model.params.get("precip_mm", 0)
                * (
                    matched["precip_mm"]
                    - matched["reference_precipitation"]
                )
            ).clip(lower=0)

        elif selected_model == "Ensemble":

            matched = matched.dropna(subset=[
                "temp_high_c",
                "precip_mm"
            ])

            seasonal_fit = (
                subset.groupby(["month", "weekday_num"])
                ["total_sales"]
                .mean()
                .reset_index(name="seasonal_fit")
            )

            matched = matched.merge(
                seasonal_fit,
                on=["month", "weekday_num"],
                how="left"
            )

            regression_fit = (
                production_no_trend_models[store_name]
                .predict(matched)
                .clip(lower=0)
            )

            fitted = (
                matched["reference_sales"]
                + matched["seasonal_fit"]
                + regression_fit
            ) / 3

        fit_observations = len(matched)

        fit_r2 = (
            r2_score(matched["total_sales"], fitted)
            if fit_observations >= 2
            else np.nan
        )

    fit_summary.append({
        "Store": store_name,
        "Selected model": selected_model,
        "Historical R-squared": fit_r2,
        "Fit observations": fit_observations
    })

production_fit_summary = pd.DataFrame(fit_summary)

print("\nFINAL HISTORICAL FIT")

print(
    production_fit_summary.round(4)
    .to_string(index=False)
)


# -----------------------------------
# 24. Test weather scenarios
# -----------------------------------

cooler_forecast = generate_2026_forecast(
    temperature_shift=-3
)

warmer_forecast = generate_2026_forecast(
    temperature_shift=3
)

scenario_summary = pd.DataFrame({
    "Cooler (-3 C)": cooler_forecast.groupby(
        "store_name"
    )["forecast_total_sales"].sum(),

    "Typical": forecast_2026.groupby(
        "store_name"
    )["forecast_total_sales"].sum(),

    "Warmer (+3 C)": warmer_forecast.groupby(
        "store_name"
    )["forecast_total_sales"].sum()
})

print("\nWEATHER SCENARIO COMPARISON")

print(scenario_summary.round(2).to_string())


# -----------------------------------
# 25. Export submission CSV
# -----------------------------------

output = forecast_2026[[
    "date",
    "store_id",
    "forecast_total_sales"
]].copy()

output["date"] = output["date"].dt.strftime(
    "%Y-%m-%d"
)

output["forecast_total_sales"] = (
    output["forecast_total_sales"].round(2)
)

output = output.sort_values(
    ["date", "store_id"]
)

output_path = (
    Path(__file__).resolve().parent
    / "forecast_2026.csv"
)

output.to_csv(
    output_path,
    index=False
)

print("\nFORECAST FILE EXPORTED")

print(output_path)

print("\nExported rows:", len(output))

print("\nFirst ten predictions:")

print(output.head(10).to_string(index=False))

