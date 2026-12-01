# 📉 Customer Churn Prediction: End-to-End ML System

[![Tests](https://github.com/Alfred-Doryele/Customer-Churn-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Alfred-Doryele/Customer-Churn-Prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

### 🔗 [**Live demo →**](https://alfred-churn-predictor.streamlit.app/)

Predicts which telecom customers are likely to leave, and recommends what to do about it.
The project goes beyond a notebook: the model is packaged as a **reusable pipeline**, served through a **REST API**, wrapped in a **web app**, **containerised with Docker**, and checked by **automated tests on every push**.

> Started as my capstone for the NexAfrica Machine Learning Internship, then extended into a production-style system.

---

## The business problem

Keeping an existing customer is cheaper than winning a new one. If the business can spot customers who are about to churn, the retention team can step in with offers or support before they leave.

**Goal:** catch as many future churners as possible (**high recall**), while keeping false alarms reasonable.

## Results

Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 features, 26.5% churn rate. Evaluated on a stratified 20% hold-out test set (1,409 customers).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.735 | 0.500 | 0.492 | 0.496 | 0.657 |
| Random Forest | 0.787 | 0.629 | 0.481 | 0.545 | 0.822 |
| Logistic Regression | 0.803 | 0.659 | 0.532 | 0.589 | 0.842 |
| **Logistic Regression, class-weighted (final)** | 0.736 | 0.502 | **0.794** | **0.615** | **0.842** |

**Why the final model?** Class weighting raised recall from 53% to **79%**: the model now catches about 4 in 5 customers who actually leave. Accuracy dropped, which is the right trade-off here. Missing a churner (lost revenue) costs more than contacting a customer who would have stayed (a cheap retention offer).

## Architecture

```mermaid
flowchart LR
    A[Raw customer data] --> B[src/features.py<br/>cleaning + tenure groups]
    B --> C[src/train.py<br/>scikit-learn Pipeline]
    C --> D[(models/churn_model.joblib)]
    D --> E[FastAPI<br/>src/api.py]
    D --> F[Streamlit app<br/>app.py]
    E --> G[Docker container]
    H[GitHub Actions] -->|on every push| I[Retrain + 9 tests<br/>+ Docker build check]
```

## Engineering decisions

- **Fixed data leakage.** In my first notebook version the `StandardScaler` was fitted on the full dataset *before* the train/test split, so test data influenced training. I moved all preprocessing into a single scikit-learn `Pipeline` that is fitted on the training split only. Results held up (ROC-AUC 0.842), confirming the model's performance is genuine.
- **One pipeline, used everywhere.** The saved model takes raw customer data (e.g. `"Contract": "Month-to-month"`), so the API, the web app and the tests all share exactly the same preprocessing. No encoding logic is duplicated.
- **Input validation.** The API only accepts values that exist in the data. Invalid input (e.g. `"Contract": "Weekly"`) returns a clear `422` error instead of a silent wrong prediction.
- **Actionable output.** Predictions come with a risk level (Low / Medium / High) and retention actions drawn from the analysis, so the output is something a retention team can act on directly.

## Key findings from the analysis

1. **Contract type is the strongest churn driver.** Month-to-month customers churn far more than those on one- or two-year contracts.
2. **New customers are the highest-risk group.** Churn spikes in the first months of tenure.
3. **Fiber optic customers churn more** than DSL or no-internet customers.
4. **Electronic check payers churn more** than customers on automatic payments.
5. **Customers without tech support or online security** are more likely to leave.

## Business recommendations

1. Incentivise longer contracts with discounts or loyalty perks.
2. Run a structured onboarding and check-in programme for customers in their first 3–12 months.
3. Investigate fiber optic pricing and reliability.
4. Encourage automatic payment methods.
5. Bundle or discount tech support and online security.

## Project structure

```
Customer-Churn-Prediction/
├── app.py                     # Streamlit web app (live demo)
├── src/
│   ├── features.py            # Feature engineering shared by all components
│   ├── train.py               # Trains the pipeline, saves model + metrics
│   └── api.py                 # FastAPI prediction service
├── models/
│   ├── churn_model.joblib     # Trained pipeline
│   └── metrics.json           # Test-set metrics
├── tests/                     # 9 automated tests (pytest)
├── notebooks/                 # Original EDA and model comparison
├── visuals/                   # Charts from the analysis
├── data/processed_data/       # Cleaned dataset
├── Dockerfile
├── .github/workflows/tests.yml  # CI: tests + Docker build on every push
└── requirements.txt
```

## How to run it

```bash
git clone https://github.com/Alfred-Doryele/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt

python -m src.train            # train the model and print metrics
streamlit run app.py           # web app at http://localhost:8501
uvicorn src.api:app --reload   # API at http://127.0.0.1:8000/docs
pytest -v                      # run the tests
```

**With Docker:**

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

### Example API request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":1,
       "PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL",
       "OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No",
       "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
       "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
       "MonthlyCharges":29.85,"TotalCharges":29.85}'
```

Response:

```json
{"churn_probability": 0.815, "will_churn": true, "risk_level": "High"}
```

## Limitations and next steps

- **Precision is 50%:** about half of flagged customers would have stayed anyway. Next step: choose the decision threshold by the real cost of a retention offer versus a lost customer.
- **The model misses some long-tenure churners.** Adding usage trends or support-ticket history would help.
- **The dataset is a static snapshot.** In production I would monitor prediction drift and retrain on fresh data.
- Try gradient boosting (XGBoost / LightGBM) and SHAP explanations for per-customer reasons.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · FastAPI · Pydantic · Streamlit · pytest · Docker · GitHub Actions

---

**Alfred Doryele**, Computer Engineering student, University of Energy and Natural Resources (UENR), Ghana
[LinkedIn](https://www.linkedin.com/in/alfred-doryelle-ba04ab3b9) · [GitHub](https://github.com/Alfred-Doryele) · doryelealfred4@gmail.com
