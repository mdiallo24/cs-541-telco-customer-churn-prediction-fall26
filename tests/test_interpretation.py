import json
from math import exp

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import CATEGORICAL_FEATURES
from src.interpret import logistic_interpretation, transformed_features, tree_interpretation, write_interpretation
from src.preprocessing import build_preprocessor


@pytest.fixture
def example():
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    features = pd.DataFrame({column: ["a"] * len(labels) for column in CATEGORICAL_FEATURES})
    features["Contract"] = ["Two year"] * 4 + ["Month-to-month"] * 4
    features["tenure"] = [0, 1, 2, 3, 11, 12, 13, 14]
    features["MonthlyCharges"] = np.arange(8) * 10 + 25
    features["TotalCharges"] = features["tenure"] * 30
    return features, labels


def test_coefficients_scaling_and_categorical_contrast(example):
    features, labels = example
    model = LogisticRegression(C=100)
    preprocessor = build_preprocessor(scale_numeric=True)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)]).fit(features, labels)
    reported = logistic_interpretation(pipeline)
    rows = reported["coefficients"]
    assert [row["transformed_feature"] for row in rows] == preprocessor.get_feature_names_out().tolist()
    assert [row["coefficient"] for row in rows] == model.coef_[0].tolist()
    assert reported["intercept"] == model.intercept_[0]
    for row in rows:
        assert row["magnitude"] == abs(row["coefficient"])
        assert row["exp_coefficient"] == pytest.approx(exp(row["coefficient"]))

    scale = next(row for row in reported["numeric_scaling"] if row["feature"] == "tenure")
    coefficient = next(row["coefficient"] for row in rows if row["source_feature"] == "tenure")
    expected_sd = features["tenure"].std(ddof=0)
    assert scale["fitted_mean"] == features["tenure"].mean()
    assert scale["fitted_standard_deviation"] == pytest.approx(expected_sd)
    assert scale["odds_ratio_per_standard_deviation"] == pytest.approx(exp(coefficient))
    assert scale["odds_ratio_for_original_unit_change"] == pytest.approx(exp(coefficient * 12 / expected_sd))
    contrast, = reported["categorical_contrasts"]
    assert (contrast["feature"], contrast["category"], contrast["reference_category"]) == (
        "Contract", "Month-to-month", "Two year"
    )
    matched = pd.concat([features.iloc[[0]], features.iloc[[0]]], ignore_index=True)
    matched.loc[1, "Contract"] = "Month-to-month"
    difference = float(np.diff(pipeline.decision_function(matched))[0])
    assert contrast["coefficient_difference"] == pytest.approx(difference)
    assert contrast["odds_ratio"] == pytest.approx(exp(difference))


def test_tree_paths_probabilities_and_aggregated_importance(example):
    features, labels = example
    features[["tenure", "MonthlyCharges", "TotalCharges"]] = 1
    preprocessor = build_preprocessor(scale_numeric=False)
    model = DecisionTreeClassifier(max_depth=1, random_state=42)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)]).fit(features, labels)
    reported = tree_interpretation(pipeline)
    assert (reported["depth"], reported["leaf_count"], reported["node_count"]) == (1, 2, 3)
    root = reported["nodes"][0]
    assert root["training_samples"] == 8
    split = root["split"]
    assert split["source_feature"] == "Contract"
    assert split["category"] in {"Two year", "Month-to-month"}
    assert split["threshold"] == 0.5
    assert split["left_condition"] == f"Contract ≠ {split['category']}"
    assert split["right_condition"] == f"Contract = {split['category']}"
    assert {leaf["estimated_churn_probability"] for leaf in reported["leaves"]} == {0.25, 0.75}
    for leaf in reported["leaves"]:
        condition = split["left_condition"] if leaf["node_id"] == split["left_node"] else split["right_condition"]
        assert leaf["training_samples"] == 4
        assert leaf["path"] == [condition]
    assert reported["aggregated_importance"]["Contract"] == 1.0
    assert sum(reported["aggregated_importance"].values()) == 1.0
    rows = transformed_features(preprocessor)
    assert {row["category"] for row in rows if row["source_feature"] == "Contract"} == {"Two year", "Month-to-month"}
    assert [row["importance"] for row in reported["transformed_importance"]] == model.feature_importances_.tolist()


def test_tree_numeric_paths_use_original_units(example):
    features, _ = example
    features["Contract"] = "Two year"
    features[["MonthlyCharges", "TotalCharges"]] = 1
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),
        ("model", DecisionTreeClassifier(max_depth=1)),
    ]).fit(features, features["tenure"] >= 11)
    reported = tree_interpretation(pipeline)
    assert reported["highest_risk_leaf"]["path"] == ["tenure > 7"]
    assert reported["lowest_risk_leaf"]["path"] == ["tenure ≤ 7"]
    assert reported["nodes"][0]["split"]["threshold"] == 7.0


def test_interpretation_writes_json_and_vector_figures_without_fitting(example, tmp_path, monkeypatch):
    features, labels = example
    logistic = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=True)),
        ("model", LogisticRegression(C=100)),
    ]).fit(features, labels)
    tree = Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),
        ("model", DecisionTreeClassifier(max_depth=2)),
    ]).fit(features, labels)

    def forbid_fit(*args, **kwargs):
        pytest.fail("Interpretation attempted to fit or tune a model.")

    for component in (Pipeline, ColumnTransformer, LogisticRegression, DecisionTreeClassifier):
        monkeypatch.setattr(component, "fit", forbid_fit)
    results = {"logistic_regression": logistic_interpretation(logistic), "decision_tree": tree_interpretation(tree)}
    path = write_interpretation(results, tmp_path / "results", tmp_path / "figures")
    saved = json.loads(path.read_bytes())
    assert saved == results
    assert len(saved["figures"]) == 4
    for files in saved["figures"].values():
        assert (tmp_path / "figures" / files["png"]).read_bytes().startswith(b"\x89PNG")
        pdf = (tmp_path / "figures" / files["pdf"]).read_bytes()
        assert pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf
