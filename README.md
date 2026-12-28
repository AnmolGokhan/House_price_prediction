# House Price Prediction

An end-to-end machine learning project for predicting residential property prices. It includes deep exploratory analysis, regression baselines and regularized models, cross-validation and residual diagnostics, automated tests, a FastAPI prediction service, a Streamlit front end, and Docker deployment.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-teal.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

## Project Overview

The goal is to estimate a property's sale price from structural, location, quality, renovation, and accessibility features. The project follows a reproducible modelling workflow and demonstrates production-facing concerns such as train/test isolation, pipeline-based preprocessing, model export, API validation, tests, and containerized deployment.

### Dataset

- Source file: `data/raw/House Price India.csv`
- Observations: 14,620
- Features: 22 predictors
- Target: `Price`
- Current audit: no duplicate rows and no missing values in the supplied dataset

Clean data is not equivalent to analysis-ready data. The deep EDA notebook investigates skew, outliers, redundant area measurements, feature correlations, geographic structure, renovation effects, postal-code segments, and temporal patterns rather than stopping at missing-value checks.

## Key Features

- Deep EDA with distributions, log transforms, IQR outlier profiling, box plots, correlations, scatter plots, VIF, renovation analysis, geographic plots, temporal plots, and postal-code segments
- Statistical baselines (mean, median, and training-derived postal-code mean)
- Simple and multiple linear regression
- Ridge, Lasso, and ElasticNet regularization with hyperparameter tuning
- K-fold, LOOCV demonstration, and TimeSeriesSplit evaluation
- Residual distribution, fitted-value, and ECDF diagnostics
- Leakage-aware preprocessing inside modelling pipelines
- Champion model export and test predictions
- FastAPI prediction contract with request validation
- Streamlit user interface with local-model fallback
- Automated data, modelling, and API tests
- Docker and Docker Compose support

## Modelling Results

The executed modelling workflow reports the following held-out test metrics for the candidate models:

| Model | RMSE | MAE | R² | MAPE |
|---|---:|---:|---:|---:|
| SLR (`living area`) | ≈259,221 | ≈172,727 | ≈0.523 | ≈35.40% |
| MLR | ≈198,100 | ≈123,858 | ≈0.719 | ≈24.70% |
| Ridge | ≈198,987 | ≈123,813 | ≈0.719 | ≈24.68% |
| Lasso | ≈198,990 | ≈123,824 | ≈0.719 | ≈24.68% |
| ElasticNet | ≈198,931 | ≈123,598 | ≈0.719 | ≈24.62% |

ElasticNet was the lowest-RMSE candidate in this run and is exported as the champion artifact. Exact results may vary if the notebook or training environment is changed.

> The held-out test set should be used once for final reporting. Hyperparameters and champion selection should be based on training/CV results in a production workflow.

## Project Structure

```text
House_price_prediction/
├── api/
│   └── main.py                 # FastAPI application
├── app/
│   └── streamlit_app.py        # Streamlit frontend
├── artifacts/
│   ├── champion_house_price_model.joblib
│   ├── champion_test_predictions.csv
│   ├── model_metrics.csv
│   └── model_environment.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebook/
│   ├── deep_eda.ipynb
│   ├── eda_and_cleaning.ipynb
│   └── house_price_regression_workflow.ipynb
├── src/house_price_prediction/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   └── modeling.py
├── tests/
├── Dockerfile
├── Dockerfile.streamlit
└── docker-compose.yml
```

## Setup

From the project root:

```powershell
uv sync
```

Or, with standard Python tooling:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

## Run Tests

```powershell
uv run pytest -q
```

The suite covers data loading and quality assumptions, modelling utilities, and API validation/prediction behavior.

## Run the API

```powershell
uv run uvicorn api.main:app --reload --port 8000
```

- API: `http://localhost:8000`
- Interactive documentation: `http://localhost:8000/docs`
- Health endpoint: `http://localhost:8000/health`

Example prediction request:

```json
{
  "number_of_bedrooms": 3,
  "number_of_bathrooms": 2,
  "living_area": 2000,
  "lot_area": 8000,
  "number_of_floors": 1.5,
  "waterfront_present": 0,
  "number_of_views": 0,
  "condition_of_the_house": 3,
  "grade_of_the_house": 7,
  "built_year": 1990,
  "renovation_year": 0,
  "lattitude": 52.8,
  "longitude": -114.5,
  "number_of_schools_nearby": 2,
  "distance_from_the_airport": 55
}
```

## Run Streamlit

Start the API first, then run:

```powershell
uv run streamlit run app/streamlit_app.py --server.port 8501
```

Open `http://localhost:8501`.

If the API is unavailable, the Streamlit app attempts to use the exported model locally.

## Docker Deployment

```powershell
docker compose up --build
```

- API: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`

Stop the containers:

```powershell
docker compose down
```

## Engineering and Data Notes

- Preprocessing and imputation are encapsulated in pipelines so statistics are learned from training folds.
- `Renovation Year = 0` is retained as a meaningful "not renovated" sentinel.
- Identifier-like fields such as `id`, raw `Date`, and `Postal Code` are not automatically treated as ordinary numeric predictors.
- IQR flags are retained for review rather than silently deleting potentially valid observations.
- VIF is used as a diagnostic for multicollinearity; high VIF is not automatically considered model failure.
- The saved artifact should be retrained and revalidated after environment or data changes. Environment metadata is stored in `artifacts/model_environment.txt`.

## Future Improvements

- Train and log experiments with MLflow or Weights & Biases
- Add nonlinear/tree ensembles and calibrated model comparisons
- Engineer renovation age and property age
- Decode/engineer date and postal-code/location features
- Add prediction intervals and model drift monitoring
- Add CI/CD, linting, type checking, and container health checks
- Add authentication and rate limiting to the API

## Resume Summary

Built an end-to-end residential house-price prediction system with deep EDA, regression baselines, regularized modelling, cross-validation, FastAPI, Streamlit, automated tests, Docker deployment, and exported production artifacts.

## License

Add a license appropriate for this repository before publishing the project for external reuse.
