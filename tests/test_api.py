"""Tests for the churn prediction API.

Run from the project root:
    pytest
"""

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)

NEW_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_valid_probability():
    response = client.post("/predict", json=NEW_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"Low", "Medium", "High"}


def test_new_month_to_month_customer_is_high_risk():
    body = client.post("/predict", json=NEW_CUSTOMER).json()
    assert body["will_churn"] is True
    assert body["risk_level"] == "High"


def test_long_contract_lowers_churn_risk():
    loyal = {**NEW_CUSTOMER, "tenure": 60, "Contract": "Two year",
             "PaymentMethod": "Credit card (automatic)", "TotalCharges": 1791.0}
    new_prob = client.post("/predict", json=NEW_CUSTOMER).json()["churn_probability"]
    loyal_prob = client.post("/predict", json=loyal).json()["churn_probability"]
    assert loyal_prob < new_prob


def test_invalid_contract_is_rejected():
    bad = {**NEW_CUSTOMER, "Contract": "Weekly"}
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_is_rejected():
    incomplete = {k: v for k, v in NEW_CUSTOMER.items() if k != "tenure"}
    assert client.post("/predict", json=incomplete).status_code == 422
