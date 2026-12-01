"""Feature engineering shared by training, the API and the app."""

import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean TotalCharges and add the tenure_group feature (same logic as the notebook)."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 36, float("inf")],
        labels=["New (0-1yr)", "Established (1-3yr)", "Loyal (3yr+)"],
    ).astype(str)
    return df
