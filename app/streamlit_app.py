import json
import os

import joblib
import pandas as pd
import requests
import streamlit as st

from house_price_prediction.config import MODEL_PATH

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
st.title("House Price Predictor")
st.caption("Interactive property valuation demo using the exported champion model")

with st.sidebar:
    st.header("Property details")
    bedrooms = st.number_input("Bedrooms", 0, 33, 3)
    bathrooms = st.number_input("Bathrooms", 0.0, 10.0, 2.0, 0.25)
    living_area = st.number_input("Living area", 100.0, 30000.0, 2000.0, 50.0)
    lot_area = st.number_input("Lot area", 100.0, 1500000.0, 8000.0, 100.0)
    floors = st.number_input("Floors", 1.0, 5.0, 1.5, 0.5)
    waterfront = st.selectbox("Waterfront", [0, 1], format_func=lambda x: "Yes" if x else "No")
    views = st.number_input("Number of views", 0, 4, 0)
    condition = st.slider("Condition", 1, 5, 3)
    grade = st.slider("Grade", 1, 13, 7)
    built_year = st.number_input("Built year", 1800, 2026, 1990)
    renovation_year = st.number_input("Renovation year (0 = none)", 0, 2026, 0)
    latitude = st.number_input("Latitude", -90.0, 90.0, 52.8)
    longitude = st.number_input("Longitude", -180.0, 180.0, -114.5)
    schools = st.number_input("Schools nearby", 0, 20, 2)
    airport_distance = st.number_input("Airport distance", 0.0, 500.0, 55.0)

payload = {
    "number_of_bedrooms": bedrooms,
    "number_of_bathrooms": bathrooms,
    "living_area": living_area,
    "lot_area": lot_area,
    "number_of_floors": floors,
    "waterfront_present": waterfront,
    "number_of_views": views,
    "condition_of_the_house": condition,
    "grade_of_the_house": grade,
    "built_year": built_year,
    "renovation_year": renovation_year,
    "lattitude": latitude,
    "longitude": longitude,
    "number_of_schools_nearby": schools,
    "distance_from_the_airport": airport_distance,
}

col1, col2 = st.columns([1, 2])
with col1:
    predict = st.button("Predict price", type="primary")

if predict:
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.success(f"Estimated price: {result['predicted_price']:,.2f}")
    except (requests.RequestException, requests.HTTPError) as exc:
        st.warning(f"API unavailable ({exc}); using exported model locally.")
        dataset_names = {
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
        row = {dataset_names[k]: v for k, v in payload.items()}
        model = joblib.load(MODEL_PATH)
        price = float(model.predict(pd.DataFrame([row]))[0])
        st.success(f"Estimated price: {price:,.2f}")

with col2:
    st.subcaption("API contract")
    st.code(json.dumps(payload, indent=2))
