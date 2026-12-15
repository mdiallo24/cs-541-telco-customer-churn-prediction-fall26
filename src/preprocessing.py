"""Create stratified data partitions and unfitted preprocessing pipelines."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import CATEGORICAL_FEATURES, CHURN_LABELS, NUMERIC_FEATURES, TARGET_COLUMN

TEST_SIZE = 0.20
RANDOM_STATE = 42

# ======================== Create stratified data partitions and unfitted preprocessing pipelines. ========================


def split_churn_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return X_train, X_test, y_train and y_test from validated customer records."""
    features = data.loc[:, [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]]
    target = data[TARGET_COLUMN].map(CHURN_LABELS).astype("int64")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )
    return X_train, X_test, y_train, y_test

# ======================== Build a preprocessing pipeline. ========================


def build_preprocessor(*, scale_numeric: bool) -> ColumnTransformer:
    """Return a fresh preprocessor to fit inside a model pipeline's training fold."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ]
    )
