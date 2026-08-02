"""Train and evaluate a simple next-day streamflow prediction model."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------------------------------------------------------
# 1. Project paths
# -----------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "potomac_daily_streamflow_2015_2024.csv"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"

OUTPUTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# -----------------------------------------------------------------------------
# 2. Read and inspect the data
# -----------------------------------------------------------------------------

data = pd.read_csv(DATA_FILE, parse_dates=["date"])
data = data.sort_values("date").reset_index(drop=True)

print("\nFirst five rows:")
print(data.head())
print(f"\nRows: {len(data)}")
print(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")
print(f"Missing flow values: {data['streamflow_m3s'].isna().sum()}")
print(f"Duplicate dates: {data['date'].duplicated().sum()}")
print(f"Negative flows: {(data['streamflow_m3s'] < 0).sum()}")
print("\nStreamflow summary:")
print(data["streamflow_m3s"].describe())


# -----------------------------------------------------------------------------
# 3. Plot the original hydrograph
# -----------------------------------------------------------------------------

plt.figure(figsize=(12, 4))
plt.plot(data["date"], data["streamflow_m3s"], color="#16697a", linewidth=0.8)
plt.title("Daily Streamflow at USGS Station 01646500")
plt.xlabel("Date")
plt.ylabel("Streamflow (m³/s)")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "01_daily_streamflow.png", dpi=200)
plt.close()


# -----------------------------------------------------------------------------
# 4. Create time-lagged input features and next-day target
# -----------------------------------------------------------------------------

feature_columns = ["flow_today"]
data["flow_today"] = data["streamflow_m3s"]

for day in range(1, 7):
    column_name = f"flow_{day}_day_ago"
    data[column_name] = data["streamflow_m3s"].shift(day)
    feature_columns.append(column_name)

data["target_tomorrow"] = data["streamflow_m3s"].shift(-1)
data["forecast_date"] = data["date"] + pd.Timedelta(days=1)

model_data = data.dropna(
    subset=feature_columns + ["target_tomorrow"]
).copy()

print(f"\nRows available for modelling: {len(model_data)}")
print("Features:", feature_columns)


# -----------------------------------------------------------------------------
# 5. Chronological train/test split
# -----------------------------------------------------------------------------

split_date = pd.Timestamp("2023-01-01")
train_data = model_data[model_data["forecast_date"] < split_date].copy()
test_data = model_data[model_data["forecast_date"] >= split_date].copy()

X_train = train_data[feature_columns]
y_train = train_data["target_tomorrow"]
X_test = test_data[feature_columns]
y_test = test_data["target_tomorrow"]

print(f"Training samples: {len(train_data)}")
print(f"Testing samples:  {len(test_data)}")
print(
    "Training target period: "
    f"{train_data['forecast_date'].min().date()} to "
    f"{train_data['forecast_date'].max().date()}"
)
print(
    "Testing target period:  "
    f"{test_data['forecast_date'].min().date()} to "
    f"{test_data['forecast_date'].max().date()}"
)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)


# -----------------------------------------------------------------------------
# 6. Persistence baseline and Random Forest
# -----------------------------------------------------------------------------

baseline_prediction = test_data["flow_today"].to_numpy()

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)
ml_prediction = model.predict(X_test)


# -----------------------------------------------------------------------------
# 7. Evaluation
# -----------------------------------------------------------------------------

def calculate_metrics(observed, predicted):
    """Return MAE, RMSE, R-squared, and Nash-Sutcliffe efficiency."""
    observed = np.asarray(observed)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(observed, predicted)
    rmse = np.sqrt(mean_squared_error(observed, predicted))
    r2 = r2_score(observed, predicted)
    nse = 1 - np.sum((observed - predicted) ** 2) / np.sum(
        (observed - observed.mean()) ** 2
    )
    return mae, rmse, r2, nse


ml_metrics = calculate_metrics(y_test, ml_prediction)
baseline_metrics = calculate_metrics(y_test, baseline_prediction)

metrics = pd.DataFrame(
    [
        ["Random Forest", *ml_metrics],
        ["Persistence baseline", *baseline_metrics],
    ],
    columns=["model", "MAE_m3s", "RMSE_m3s", "R2", "NSE"],
)

metrics.to_csv(OUTPUTS_DIR / "metrics.csv", index=False, float_format="%.3f")
print("\nTest-set metrics:")
print(metrics.round(3).to_string(index=False))


# -----------------------------------------------------------------------------
# 8. Prediction table
# -----------------------------------------------------------------------------

predictions = pd.DataFrame(
    {
        "input_date": test_data["date"].dt.strftime("%Y-%m-%d"),
        "forecast_date": test_data["forecast_date"].dt.strftime("%Y-%m-%d"),
        "observed_streamflow_m3s": y_test.to_numpy(),
        "random_forest_prediction_m3s": ml_prediction,
        "persistence_prediction_m3s": baseline_prediction,
    }
)

predictions.to_csv(
    OUTPUTS_DIR / "test_predictions.csv",
    index=False,
    float_format="%.3f",
)


# -----------------------------------------------------------------------------
# 9. Diagnostic figures
# -----------------------------------------------------------------------------

forecast_dates = test_data["forecast_date"]

plt.figure(figsize=(12, 5))
plt.plot(forecast_dates, y_test, label="Observed", color="black", linewidth=1.0)
plt.plot(
    forecast_dates,
    ml_prediction,
    label="Random Forest prediction",
    color="#2a9d8f",
    linewidth=1.0,
)
plt.title("Observed and Predicted Next-Day Streamflow (Test Period)")
plt.xlabel("Forecast date")
plt.ylabel("Streamflow (m³/s)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_observed_vs_predicted.png", dpi=200)
plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(y_test, ml_prediction, alpha=0.45, s=18, color="#2a9d8f")
limit = max(float(y_test.max()), float(ml_prediction.max()))
plt.plot([0, limit], [0, limit], "--", color="black", label="1:1 line")
plt.title("Observed vs Predicted Streamflow")
plt.xlabel("Observed streamflow (m³/s)")
plt.ylabel("Predicted streamflow (m³/s)")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_scatter_plot.png", dpi=200)
plt.close()

importance = pd.Series(
    model.feature_importances_,
    index=feature_columns,
).sort_values()

plt.figure(figsize=(8, 4.5))
importance.plot(kind="barh", color="#e76f51")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Input feature")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "04_feature_importance.png", dpi=200)
plt.close()


# -----------------------------------------------------------------------------
# 10. Save, load, and verify the trained model
# -----------------------------------------------------------------------------

model_file = MODELS_DIR / "random_forest_streamflow.joblib"
joblib.dump(model, model_file)

loaded_model = joblib.load(model_file)
loaded_prediction = loaded_model.predict(X_test)
same_predictions = np.allclose(ml_prediction, loaded_prediction)

print(f"\nReloaded model gives identical predictions: {same_predictions}")
print(f"Outputs saved under: {OUTPUTS_DIR}")
