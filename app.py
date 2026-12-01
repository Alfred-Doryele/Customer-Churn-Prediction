"""
Streamlit web app for the Customer Churn Prediction model.

Run locally (from the project root):
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.train import DATA_PATH, FEATURE_COLS, build_pipeline

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    """Load the saved model. If it can't be loaded (e.g. a different scikit-learn
    version on the server), retrain it from the cleaned data, which takes a second."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        df = pd.read_csv(DATA_PATH)
        model = build_pipeline()
        model.fit(df[FEATURE_COLS], (df["Churn"] == "Yes").astype(int))
        return model


def risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


def retention_actions(c: dict) -> list[str]:
    """Turn the analysis findings into concrete actions for this customer."""
    actions = []
    if c["Contract"] == "Month-to-month":
        actions.append("Offer a discount to move to a one- or two-year contract.")
    if c["tenure"] <= 12:
        actions.append("Enrol in the new-customer onboarding and check-in programme.")
    if c["PaymentMethod"] == "Electronic check":
        actions.append("Encourage switching to automatic payment (bank transfer or card).")
    if c["InternetService"] != "No" and c["TechSupport"] == "No":
        actions.append("Offer a free trial of Tech Support.")
    if c["InternetService"] != "No" and c["OnlineSecurity"] == "No":
        actions.append("Bundle Online Security at a reduced price.")
    if c["InternetService"] == "Fiber optic":
        actions.append("Check service quality and pricing for this fiber customer.")
    return actions


model = load_model()
metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

# ---------- Sidebar ----------
with st.sidebar:
    st.header("About this model")
    st.write(
        "Class-weighted Logistic Regression trained on the "
        "[Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) "
        "(7,043 customers). Recall is prioritised, because missing a customer "
        "who is about to leave costs more than a false alarm."
    )
    if metrics:
        st.subheader("Test-set performance")
        c1, c2 = st.columns(2)
        c1.metric("Recall", f"{metrics['recall']:.0%}")
        c2.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")
        c1.metric("Precision", f"{metrics['precision']:.0%}")
        c2.metric("F1", f"{metrics['f1']:.2f}")
    st.markdown(
        "**Built by Alfred Doryele**  \n"
        "[GitHub repo](https://github.com/Alfred-Doryele/Customer-Churn-Prediction)"
    )

# ---------- Main ----------
st.title("📉 Customer Churn Predictor")
st.write("Enter a customer's details to estimate how likely they are to leave, and what to do about it.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 0, 72, 1)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
        monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=0.5)
        total = st.number_input("Total charges ($)", 0.0, 10000.0, float(monthly * max(tenure, 1)), step=10.0)

    with col2:
        st.subheader("Services")
        phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
        multiple = st.selectbox(
            "Multiple lines", ["No", "Yes"] if phone == "Yes" else ["No phone service"]
        )
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        options = ["No", "Yes"] if internet != "No" else ["No internet service"]
        security = st.selectbox("Online security", options)
        backup = st.selectbox("Online backup", options)
        protection = st.selectbox("Device protection", options)
        support = st.selectbox("Tech support", options)
        tv = st.selectbox("Streaming TV", options)
        movies = st.selectbox("Streaming movies", options)

    with col3:
        st.subheader("Customer")
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
        partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
        dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)

    submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

if submitted:
    customer = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    prob = float(model.predict_proba(pd.DataFrame([customer])[FEATURE_COLS])[0, 1])
    level = risk_level(prob)

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Churn probability", f"{prob:.0%}")
        badge = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[level]
        st.markdown(f"### {badge} {level} risk")
        st.progress(prob)
    with r2:
        actions = retention_actions(customer)
        if level == "Low":
            st.subheader("No urgent action needed")
            st.success("This customer is unlikely to leave. Keep up normal engagement.")
            if actions:
                with st.expander("Optional improvements"):
                    for a in actions:
                        st.markdown(f"- {a}")
        else:
            st.subheader("Recommended retention actions")
            if actions:
                for a in actions:
                    st.markdown(f"- {a}")
            else:
                st.info("No specific risk drivers found. Monitor this customer closely.")
