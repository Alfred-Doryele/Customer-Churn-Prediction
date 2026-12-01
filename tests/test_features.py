"""Tests for the feature engineering step."""

import pandas as pd

from src.features import add_features


def test_blank_total_charges_become_zero():
    df = pd.DataFrame({"tenure": [0], "TotalCharges": [" "], "SeniorCitizen": [0]})
    assert add_features(df)["TotalCharges"].iloc[0] == 0


def test_tenure_groups():
    df = pd.DataFrame({"tenure": [5, 24, 60], "TotalCharges": [1, 2, 3], "SeniorCitizen": [0, 1, 0]})
    groups = add_features(df)["tenure_group"].tolist()
    assert groups == ["New (0-1yr)", "Established (1-3yr)", "Loyal (3yr+)"]


def test_original_data_is_not_modified():
    df = pd.DataFrame({"tenure": [5], "TotalCharges": ["10"], "SeniorCitizen": [0]})
    add_features(df)
    assert "tenure_group" not in df.columns
