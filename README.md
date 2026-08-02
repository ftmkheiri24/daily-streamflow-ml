# Machine-Learning Prediction of Daily Streamflow

A beginner-friendly machine-learning project for predicting next-day mean streamflow from antecedent daily discharge observations. The project uses a Random Forest regression model and ten years of real streamflow data from the U.S. Geological Survey (USGS).

## Project Overview

The objective is to predict the mean streamflow for the next day using the streamflow observed today and during the previous six days.

- **Problem type:** Supervised regression
- **Target:** Next-day mean streamflow
- **Predictors:** Streamflow lags from the current day to six days earlier
- **Machine-learning model:** Random Forest Regressor
- **Baseline model:** Persistence forecast, which assumes that tomorrow's streamflow will equal today's streamflow
- **Study site:** Potomac River at Little Falls near Washington, DC (USGS station 01646500)
- **Data period:** January 1, 2015–December 31, 2024
- **Streamflow unit:** Cubic metres per second (m³/s)

## Data Source

The dataset was obtained from the official USGS Water Data services:

- [USGS monitoring location 01646500](https://waterdata.usgs.gov/monitoring-location/01646500/)
- [USGS Daily Values service documentation](https://waterservices.usgs.gov/docs/dv-service/daily-values-service-details/)

The repository already includes the processed daily streamflow dataset, so the project can be run without downloading additional data.

## Project Structure

```text
streamflow_ml_github/
├── README.md
├── streamflow_ml_project.ipynb
├── train_model.py
├── requirements.txt
├── data/
│   └── potomac_daily_streamflow_2015_2024.csv
└── outputs/
    ├── metrics.csv
    ├── test_predictions.csv
    └── figures/
        ├── 01_daily_streamflow.png
        ├── 02_observed_vs_predicted.png
        ├── 03_scatter_plot.png
        └── 04_feature_importance.png
```

The Jupyter notebook contains step-by-step Persian explanations for learning purposes. Code, variable names, output files, and this README are in English.

## Installation

### Ubuntu or WSL

Open a terminal in the project directory and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

Open PowerShell in the project directory and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## How to Run the Project

### Option 1: Educational notebook

Start Jupyter Lab:

```bash
jupyter lab
```

Open `streamflow_ml_project.ipynb` and run its cells in order. This is the recommended option for beginners because the notebook explains each stage of the workflow.

### Option 2: Complete Python script

Run the entire workflow with one command:

```bash
python train_model.py
```

The script validates the data, creates lagged predictors, trains and evaluates the model, and writes the model results and figures to the `outputs` directory.

## Methodology

1. Read and inspect the daily streamflow dataset.
2. Check missing values, duplicate dates, and negative streamflow values.
3. Create seven predictors: `flow_lag_0` through `flow_lag_6`.
4. Define the following day's streamflow as the prediction target.
5. Use observations before 2023 for training.
6. Use observations from 2023 and 2024 for testing.
7. Train a Random Forest Regressor.
8. Compare its predictions with a persistence baseline.
9. Evaluate both approaches using MAE, RMSE, R², and NSE.

The split is chronological rather than random. This preserves the temporal order of the observations and prevents future data from leaking into model training.

## Results

The processed modelling dataset contains 2,915 training samples and 731 test samples.

| Model | MAE (m³/s) | RMSE (m³/s) | R² | NSE |
|---|---:|---:|---:|---:|
| Random Forest | 40.654 | 107.504 | 0.854 | 0.854 |
| Persistence baseline | 44.756 | 122.253 | 0.811 | 0.811 |

Lower MAE and RMSE values indicate smaller prediction errors, while higher R² and NSE values indicate better predictive performance. For this test period, the Random Forest model outperformed the persistence baseline for all four metrics.

![Observed and predicted daily streamflow](outputs/figures/02_observed_vs_predicted.png)

## Concepts Demonstrated

- Reading and inspecting CSV data with `pandas`
- Working with dates and time-series data
- Checking data quality
- Visualizing a hydrograph with `matplotlib`
- Distinguishing predictors from a prediction target
- Creating antecedent variables with `shift()`
- Performing a chronological train/test split
- Avoiding temporal data leakage
- Building a persistence baseline
- Training a Random Forest regression model
- Evaluating predictions with MAE, RMSE, R², and NSE
- Interpreting feature importance
- Saving and loading a trained model with `joblib`

## Scientific Limitations

This model uses only antecedent streamflow. It does not include precipitation, temperature, snow conditions, soil moisture, weather forecasts, reservoir operations, or other physical controls on river discharge. It is therefore intended as an educational machine-learning project and not as an operational flood-warning or forecasting system.

## Reproducibility

The dataset, dependency list, source code, test predictions, evaluation metrics, and figures are included in the repository. The Random Forest model uses a fixed random seed, allowing the reported results to be reproduced by running either the notebook or `train_model.py`.

## License and Data Use

USGS-authored data are generally considered public-domain material in the United States. Users should still review the applicable USGS terms and cite the monitoring station and data service when reusing the dataset.

## Author

Fatemeh Kheiri  
M.Sc. in Water Resources Engineering
