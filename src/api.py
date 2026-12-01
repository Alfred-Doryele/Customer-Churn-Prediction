"""
REST API that serves the churn model.

Run locally (from the project root):
    uvicorn src.api:app --reload

Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

model = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text())
THRESHOLD = metrics.get("threshold", 0.5)

YesNo = Literal["Yes", "No"]
InternetOption = Literal["Yes", "No", "No internet service"]

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts the probability that a telecom customer will churn.",
    version="1.0.0",
)


class Customer(BaseModel):
    """One customer's details, in the same format as the original Telco dataset."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 1, "PhoneService": "No",
                "MultipleLines": "No phone service", "InternetService": "DSL",
                "OnlineSecurity": "No", "OnlineBackup": "Yes",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85, "TotalCharges": 29.85,
            }
        }
    }


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_level: Literal["Low", "Medium", "High"]


def risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


@app.get("/health")
def health() -> dict:
    """Quick check that the API is running and the model is loaded."""
    return {"status": "ok", "model_metrics": metrics}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    """Return the churn probability for one customer."""
    row = pd.DataFrame([customer.model_dump()])
    prob = float(model.predict_proba(row)[0, 1])
    return Prediction(
        churn_probability=round(prob, 3),
        will_churn=prob >= THRESHOLD,
        risk_level=risk_level(prob),
    )
