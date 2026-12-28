from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def valid_payload():
    return {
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
        "distance_from_the_airport": 55,
    }


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_prediction_contract():
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


def test_invalid_payload_is_rejected():
    payload = valid_payload()
    payload["living_area"] = -1
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
