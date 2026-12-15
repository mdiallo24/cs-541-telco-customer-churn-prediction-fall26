"""Load, validate, and clean the raw IBM Telco Customer Churn CSV."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve(
).parents[1] / "data/raw/telco-customer-churn.csv"
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
CHURN_LABELS = {"No": 0, "Yes": 1}
NUMERIC_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
)
EXPECTED_COLUMNS = {ID_COLUMN, TARGET_COLUMN,
                    *NUMERIC_FEATURES, *CATEGORICAL_FEATURES}

# ======================= Load and validate the raw IBM Telco Customer Churn CSV. =======================


def load_churn_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Return validated records with observed TotalCharges and raw churn labels."""
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = EXPECTED_COLUMNS - set(data.columns)
    extra_columns = set(data.columns) - EXPECTED_COLUMNS
    if missing_columns or extra_columns:
        raise ValueError(
            f"Unexpected CSV columns. Missing: {sorted(missing_columns)}. "
            f"Unexpected: {sorted(extra_columns)}."
        )
    if data.empty:
        raise ValueError("The churn CSV contains no customer records.")
    if not isinstance(data.index, pd.RangeIndex):
        raise ValueError(
            "CSV rows must have the same number of fields as the header.")

    for column in data.columns:
        data[column] = data[column].str.strip()

    ids = data[ID_COLUMN]
    if ids.eq("").any():
        raise ValueError("customerID must be present for every record.")
    if ids.duplicated().any():
        raise ValueError("Duplicate customerID values found in the churn CSV.")

    labels = data[TARGET_COLUMN]
    if not labels.isin(CHURN_LABELS).all():
        raise ValueError("Churn must be Yes or No for every customer.")
    if not data["SeniorCitizen"].isin(["", "0", "1"]).all():
        raise ValueError("SeniorCitizen must be 0, 1, or blank.")

    for column in NUMERIC_FEATURES:
        values = data[column]
        numeric = pd.to_numeric(values.replace("", np.nan), errors="coerce")
        if (values.ne("") & (~np.isfinite(numeric) | numeric.lt(0))).any():
            raise ValueError(
                f"{column} must contain finite, non-negative numbers or blanks.")
        data[column] = numeric

    if data["tenure"].dropna().mod(1).ne(0).any():
        raise ValueError("tenure must be a whole number of months.")

    for column in CATEGORICAL_FEATURES:
        values = data[column].astype(object)
        data[column] = values.mask(values.eq(""), np.nan)

    return data.dropna(subset=["TotalCharges"]).reset_index(drop=True)
