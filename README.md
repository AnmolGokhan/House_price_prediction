# House Price Prediction

An end-to-end house-price modelling project with deep EDA, reusable Python modules, automated tests,
a FastAPI prediction service, a Streamlit interface, and Docker deployment.

## Project layout

- `notebook/deep_eda.ipynb` - deep exploratory analysis
- `notebook/house_price_regression_workflow.ipynb` - modelling workflow
- `src/house_price_prediction/` - reusable data, feature, and modelling utilities
- `api/` - FastAPI prediction service
- `app/streamlit_app.py` - Streamlit front end
- `tests/` - data, modelling, and API tests
- `artifacts/` - exported champion model, predictions, metrics, and environment metadata

## Setup

```powershell
uv sync
```

## Test

```powershell
uv run pytest -q
```

## Run API

```powershell
uv run uvicorn api.main:app --reload --port 8000
```

API documentation: `http://localhost:8000/docs`

## Run Streamlit

In another terminal:

```powershell
uv run streamlit run app/streamlit_app.py --server.port 8501
```

Open `http://localhost:8501`.

## Docker

```powershell
docker compose up --build
```

- API: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`

## Engineering notes

The workflow holds out test data, learns preprocessing inside training folds, avoids using test data for
model selection, and retains renovation-year 0 as a meaningful sentinel. The exported artifact should be
retrained and validated whenever the project environment or data changes; the saved model environment
metadata is in `artifacts/model_environment.txt`.
