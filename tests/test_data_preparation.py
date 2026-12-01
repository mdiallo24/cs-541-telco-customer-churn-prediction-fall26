import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.data_loader import DATA_PATH, load_churn_data
from src.preprocessing import build_preprocessor, split_churn_data


@pytest.fixture(scope="module")
def data():
    return load_churn_data()


def test_cleaned_bundled_data(data):
    assert data.shape == (7032, 21)
    assert data["Churn"].value_counts().to_dict() == {"No": 5163, "Yes": 1869}
    assert data["customerID"].is_unique
    assert not data.duplicated().any()
    assert data["TotalCharges"].notna().all()
    assert pd.api.types.is_numeric_dtype(data["TotalCharges"])
    assert "No internet service" in data["OnlineSecurity"].values
    assert "No phone service" in data["MultipleLines"].values


def test_loader_drops_blank_total_charges_and_preserves_valid_records(tmp_path):
    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False, nrows=4)
    raw["TotalCharges"] = ["", " ", "0", "42.5"]
    raw.at[2, "MonthlyCharges"] = ""
    raw.at[3, "Contract"] = ""
    csv_path = tmp_path / "churn.csv"
    raw.to_csv(csv_path, index=False)

    cleaned = load_churn_data(csv_path)

    assert cleaned["customerID"].tolist() == raw["customerID"].iloc[2:].tolist()
    assert cleaned["TotalCharges"].tolist() == [0, 42.5]
    assert pd.isna(cleaned.at[0, "MonthlyCharges"])
    assert pd.isna(cleaned.at[1, "Contract"])


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing column", "Unexpected CSV columns"),
        ("extra column", "Unexpected CSV columns"),
        ("empty file", "contains no customer records"),
        ("blank ID", "customerID must be present"),
        ("duplicate ID", "Duplicate customerID"),
        ("invalid target", "Churn must be Yes or No"),
        ("invalid flag", "SeniorCitizen must be 0, 1, or blank"),
        ("invalid charges", "TotalCharges must contain finite"),
        ("infinite charges", "MonthlyCharges must contain finite"),
        ("negative charges", "MonthlyCharges must contain finite"),
        ("fractional tenure", "tenure must be a whole number"),
    ],
)
def test_loader_rejects_invalid_records(tmp_path, problem, message):
    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False, nrows=3)
    if problem == "missing column":
        raw = raw.drop(columns="Contract")
    elif problem == "extra column":
        raw["future_outcome"] = "Yes"
    elif problem == "empty file":
        raw = raw.iloc[:0]
    else:
        column, value = {
            "blank ID": ("customerID", " "),
            "duplicate ID": ("customerID", raw.at[0, "customerID"]),
            "invalid target": ("Churn", "Maybe"),
            "invalid flag": ("SeniorCitizen", "2"),
            "invalid charges": ("TotalCharges", "invalid"),
            "infinite charges": ("MonthlyCharges", "inf"),
            "negative charges": ("MonthlyCharges", "-1"),
            "fractional tenure": ("tenure", "1.5"),
        }[problem]
        raw.at[1, column] = value
        if column != "TotalCharges":
            raw.at[1, "TotalCharges"] = " "
    csv_path = tmp_path / "churn.csv"
    raw.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match=message):
        load_churn_data(csv_path)


def test_stratified_split_is_reproducible_and_excludes_target_and_id(data):
    split = split_churn_data(data)
    X_train, X_test, y_train, y_test = split
    for first, second in zip(split, split_churn_data(data)):
        assert first.equals(second)

    assert (len(X_train), len(X_test)) == (5625, 1407)
    assert X_train.index.intersection(X_test.index).empty
    assert X_train.index.union(X_test.index).equals(data.index)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    assert {"Churn", "customerID"}.isdisjoint(X_train.columns)
    assert y_train.value_counts().to_dict() == {0: 4130, 1: 1495}
    assert y_test.value_counts().to_dict() == {0: 1033, 1: 374}
    assert y_train.equals(data.loc[X_train.index, "Churn"].map({"No": 0, "Yes": 1}))


@pytest.mark.parametrize("scale_numeric", [False, True])
def test_preprocessor_learns_only_from_fitting_rows(data, scale_numeric):
    X_train, X_test, _, _ = split_churn_data(data)
    fit_rows = X_train.iloc[:100].copy()
    unseen = X_test.iloc[:5].copy()
    unseen.loc[:, "Contract"] = "New contract"
    unseen.loc[:, "TotalCharges"] = 1_000_000
    unseen.loc[:, "MonthlyCharges"] = float("nan")

    preprocessor = build_preprocessor(scale_numeric=scale_numeric)
    with pytest.raises(NotFittedError):
        preprocessor.transform(unseen)

    preprocessor.fit(fit_rows)
    transformed = preprocessor.transform(unseen)
    assert transformed.shape == (len(unseen), len(preprocessor.get_feature_names_out()))

    numeric = preprocessor.named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_[-1] == pytest.approx(
        fit_rows["TotalCharges"].median()
    )
    assert ("scale" in numeric.named_steps) is scale_numeric
    if scale_numeric:
        assert numeric.named_steps["scale"].mean_[0] == pytest.approx(
            fit_rows["tenure"].mean()
        )
    assert "categorical__Contract_New contract" not in preprocessor.get_feature_names_out()
    assert preprocessor.transform(X_test).shape[1] == transformed.shape[1]
