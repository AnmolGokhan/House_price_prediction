from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from house_price_prediction.config import MODEL_PATH


app = FastAPI(
    title="House Price Prediction API",
    version="1.0.0",
    description="Predict house prices from property characteristics.",
)


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number_of_bedrooms: float = Field(ge=0)
    number_of_bathrooms: float = Field(ge=0)
    living_area: float = Field(gt=0)
    lot_area: float = Field(gt=0)
    number_of_floors: float = Field(gt=0)
    waterfront_present: int = Field(ge=0, le=1)
    number_of_views: float = Field(ge=0)
    condition_of_the_house: float = Field(ge=1, le=5)
    grade_of_the_house: float = Field(ge=1)
    built_year: float = Field(ge=1800)
    renovation_year: float = Field(ge=0)
    lattitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    number_of_schools_nearby: float = Field(ge=0)
    distance_from_the_airport: float = Field(ge=0)


DATASET_COLUMNS = {
    "number_of_bedrooms": "number of bedrooms",
    "number_of_bathrooms": "number of bathrooms",
    "living_area": "living area",
    "lot_area": "lot area",
    "number_of_floors": "number of floors",
    "waterfront_present": "waterfront present",
    "number_of_views": "number of views",
    "condition_of_the_house": "condition of the house",
    "grade_of_the_house": "grade of the house",
    "built_year": "Built Year",
    "renovation_year": "Renovation Year",
    "lattitude": "Lattitude",
    "longitude": "Longitude",
    "number_of_schools_nearby": "Number of schools nearby",
    "distance_from_the_airport": "Distance from the airport",
}


@lru_cache
def get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_artifact": str(MODEL_PATH)}


@app.post("/predict")
def predict(features: HouseFeatures):
    try:
        model = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = features.model_dump()
    row = {DATASET_COLUMNS[name]: value for name, value in payload.items()}
    prediction = float(model.predict(pd.DataFrame([row]))[0])
    return {
        "predicted_price": prediction,
        "currency": "dataset_currency",
        "model": "champion_house_price_model",
    }
