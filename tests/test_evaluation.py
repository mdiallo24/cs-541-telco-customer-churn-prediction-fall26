import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from src.baselines import contract_outreach_scores, expected_random_outreach, random_outreach_scores
from src.evaluate import (
    SELECTED_PARAMS, calibration_metrics, classification_metrics, evaluate_holdout,
    load_training_artifacts, training_settings, write_outputs,
)
from src.evaluation_figures import gains_figure
from src.outreach import outreach_metrics


class FrozenPipeline(BaseEstimator):
    """A fitted test double with the positive class in the first column."""

    classes_ = np.array([1, 0])

    def __init__(self, params):
        self.params = params

    def __sklearn_is_fitted__(self):
        return True

    def get_params(self):
        return self.params

    def fit(self, *args):
        pytest.fail("Evaluation attempted to fit a model.")

    def predict_proba(self, features):
        scores = features["score"].to_numpy()
        return np.column_stack([scores, 1 - scores])

    def predict(self, features):
        return (features["score"].to_numpy() > 0.5).astype(int)


def test_classification_metrics_from_known_counts():
    result = classification_metrics([0, 0, 0, 1, 1], [0, 0, 1, 0, 1], [.1, .2, .6, .3, .7])
    assert result["confusion_matrix"] == [[2, 1], [1, 1]]
    assert {key: value for key, value in result.items() if key != "confusion_matrix"} == pytest.approx({
        "accuracy": 0.6, "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "false_positive_rate": 1 / 3, "contacts": 2, "roc_auc": 5 / 6,
    })


def test_calibration_counts_boundary_scores_and_brier_loss():
    result = calibration_metrics([0, 1, 0, 1, 0], [0, 0.1, 0.15, 0.9, 1])
    assert result["brier_score"] == pytest.approx((0.9**2 + 0.15**2 + 0.1**2 + 1) / 5)
    assert [row["count"] for row in result["bins"]] == [1, 2, 2]
    assert [row["lower"] for row in result["bins"]] == [0, 0.1, 0.9]
    assert [row["mean_probability"] for row in result["bins"]] == pytest.approx([0, 0.125, 0.95])
    assert [row["observed_churn_rate"] for row in result["bins"]] == [0, 0.5, 0.5]


@pytest.fixture
def held_out_example():
    index = [15, 9, 8, 11, 5, 42, 3, 2, 7, 12, 4, 6]
    features = pd.DataFrame({
        "Contract": ["Two year", "Month-to-month", "Month-to-month"] + ["One year"] * 9,
        "score": [0.8, 0.8, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1, 0, 0.1, 0.3, 0.2],
    }, index=index)
    labels = pd.Series([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0], index=index)
    return features, labels


def test_evaluation_uses_shared_scoring_and_frozen_thresholds(held_out_example):
    features, labels = held_out_example
    pipelines = {name: FrozenPipeline(params) for name, params in SELECTED_PARAMS.items()}
    thresholds = {"logistic_regression": 0.5, "decision_tree": 0.8}
    results, curves = evaluate_holdout(pipelines, thresholds, features, labels)
    outreach = results["outreach"]
    scores = {
        "logistic_regression": features["score"],
        "decision_tree": features["score"],
        "contract_rule": contract_outreach_scores(features),
        "seeded_random": random_outreach_scores(len(labels)),
    }
    for name, row in outreach["realized"].items():
        expected = outreach_metrics(labels, scores[name])
        assert {key: row[key] for key in expected} == expected
        assert row["customers_selected"] == 2
        if name in curves["gains"]:
            assert curves["gains"][name][2] == row["recall"]
    assert outreach["realized"]["logistic_regression"]["cutoff"] == {
        "score": 0.8, "customers_tied": 3, "tied_customers_selected": 2,
    }
    assert outreach["theoretical_random"] == expected_random_outreach(12, 3)
    assert outreach["theoretical_maximum_recall"] == 2 / 3
    assert results["default_classification"]["logistic_regression"]["contacts"] == 3
    assert results["default_classification"]["majority_class"]["roc_auc"] == 0.5
    assert results["frozen_thresholds"]["logistic_regression"]["confusion_matrix"] == [[7, 2], [1, 2]]
    assert results["frozen_thresholds"]["decision_tree"]["contacts"] == 3
    assert results["frozen_thresholds"]["logistic_regression"]["false_positive_rate"] == 2 / 9
    assert results["frozen_thresholds"]["logistic_regression"]["threshold"] == 0.5
    assert results["frozen_thresholds"]["decision_tree"]["threshold"] == 0.8
    with pytest.raises(ValueError, match="same ordered index"):
        evaluate_holdout(pipelines, thresholds, features, labels.iloc[::-1])


@pytest.fixture
def training_artifacts(tmp_path):
    report_path = tmp_path / "training.json"
    report = {
        **training_settings(), "dataset_sha256": "synthetic-hash",
        "cleaned_records": 60, "training_records": 48, "test_records": 12,
        "model_bundle": "frozen.joblib", "models": {},
    }
    pipelines = {}
    for name, params in SELECTED_PARAMS.items():
        pipelines[name] = FrozenPipeline(params)
        candidate = {"params": params, "mean_recall_at_20": 0.4, "mean_f1": 0.3, "mean_roc_auc": 0.6}
        report["models"][name] = {
            "selected_params": params, "mean_cv_recall_at_20": 0.4,
            "mean_cv_f1": 0.3, "mean_cv_roc_auc": 0.6,
            "candidates": [candidate], "threshold": 0.4,
            "oof_false_alert_rate": 0.18, "oof_churn_recall": 0.5,
        }
    bundle_path = tmp_path / report["model_bundle"]
    report_path.write_text(json.dumps(report), encoding="utf-8")
    joblib.dump({"report": report, "pipelines": pipelines}, bundle_path)
    return report_path, bundle_path, report


@pytest.mark.parametrize(("field", "value"), [
    ("dataset_sha256", "wrong"), ("cleaning_policy", "old"),
    ("random_state", 10), ("test_size", 0.25), ("training_records", 49),
    ("cleaned_records", 61), ("outreach_tie_seed", 10), ("scikit_learn_version", "old"),
])
def test_stale_metadata_is_rejected(training_artifacts, field, value):
    path, _, report = training_artifacts
    report[field] = value
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_training_artifacts(path, path.parent, "synthetic-hash", 48, 12)


def test_bundle_matches_report_and_selected_configuration(training_artifacts):
    path, bundle_path, report = training_artifacts
    loaded, digest, pipelines, thresholds = load_training_artifacts(path, path.parent, "synthetic-hash", 48, 12)
    assert loaded == report
    assert len(digest) == 64
    assert thresholds == dict.fromkeys(pipelines, 0.4)
    bundle = joblib.load(bundle_path)
    bundle["pipelines"]["logistic_regression"] = FrozenPipeline({"model__C": 1})
    joblib.dump(bundle, bundle_path)
    with pytest.raises(ValueError, match="Selected settings"):
        load_training_artifacts(path, path.parent, "synthetic-hash", 48, 12)
    bundle["report"]["models"]["logistic_regression"]["threshold"] = 0.3
    joblib.dump(bundle, bundle_path)
    with pytest.raises(ValueError, match="does not match"):
        load_training_artifacts(path, path.parent, "synthetic-hash", 48, 12)


def test_writes_json_and_both_figure_formats_with_exact_gains_markers(tmp_path, held_out_example):
    features, labels = held_out_example
    pipelines = {name: FrozenPipeline(params) for name, params in SELECTED_PARAMS.items()}
    results, curves = evaluate_holdout(pipelines, dict.fromkeys(pipelines, 0.4), features, labels)
    figure = gains_figure(results, curves["gains"])
    for name, marker in zip(curves["gains"], figure.axes[0].collections):
        row = results["outreach"]["realized"][name]
        np.testing.assert_array_equal(marker.get_offsets()[0], [row["contacted_fraction"], row["recall"]])

    figures_dir = tmp_path / "figures"
    path = write_outputs(results, curves, tmp_path / "results", figures_dir)
    saved = json.loads(path.read_bytes())
    assert saved == results
    assert len(saved["figures"]) == 5
    for filenames in saved["figures"].values():
        assert (figures_dir / filenames["png"]).read_bytes().startswith(b"\x89PNG")
        pdf = (figures_dir / filenames["pdf"]).read_bytes()
        assert pdf.startswith(b"%PDF-")
        assert b"/Subtype /Image" not in pdf
