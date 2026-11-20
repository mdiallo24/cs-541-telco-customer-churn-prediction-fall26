import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import evaluate, train
from src.report import build_report


def test_outreach_exact_budget_and_shared_label_blind_ties():
    tied = np.full(1409, 0.5)
    selected = evaluate.outreach_selection(tied)
    expected = np.random.default_rng(42).permutation(1409)[:281]
    assert selected.sum() == 281
    assert set(np.flatnonzero(selected)) == set(expected)
    np.testing.assert_array_equal(selected, evaluate.outreach_selection(tied.copy()))

    scores = np.array([0.7, 0.9, 0.9, 0.8, 0.1])
    assert evaluate.outreach_selection(scores, budget=0.6).tolist() == [False, True, True, True, False]
    assert evaluate.outreach_selection(scores, budget=0).sum() == 0
    assert evaluate.outreach_selection(scores, budget=1).all()


@pytest.mark.parametrize("scores,budget", [([np.nan], 0.2), ([1.1], 0.2), ([0.5], -0.1), ([[0.5]], 0.2)])
def test_invalid_outreach_inputs(scores, budget):
    with pytest.raises(ValueError):
        evaluate.outreach_selection(scores, budget=budget)


def test_metrics_use_probabilities_for_auc_and_actual_negatives_for_false_alerts():
    result = evaluate.classification_metrics(
        [0, 0, 0, 1, 1], [0, 1, 0, 1, 0], [0.1, 0.6, 0.2, 0.9, 0.4]
    )
    assert result["confusion_matrix"] == [[2, 1], [1, 1]]
    assert result["false_alert_rate"] == pytest.approx(1 / 3)
    assert result["recall"] == result["precision"] == result["f1"] == 0.5
    assert result["roc_auc"] == pytest.approx(5 / 6)
    assert result["brier_score"] == pytest.approx((0.01 + 0.36 + 0.04 + 0.01 + 0.36) / 5)


@pytest.fixture()
def frozen_run(tmp_path, monkeypatch):
    # Fast genuine fitted pipelines; CV tuning already has its own integration test.
    def fit_fixed_models(features, labels):
        pipelines, results = {}, {}
        for name, model, scaled in [
            ("logistic_regression", LogisticRegression(max_iter=1000), True),
            ("decision_tree", DecisionTreeClassifier(max_depth=2, random_state=42), False),
        ]:
            pipelines[name] = Pipeline([("preprocess", train.build_preprocessor(scale_numeric=scaled)), ("model", model)]).fit(features, labels)
            results[name] = {
                "threshold": 0.77, "oof_false_alert_rate": 0.1,
                "selected_params": ({"model__C": 1.0} if scaled else {"model__max_depth": 2, "model__min_samples_leaf": 1}),
            }
        return pipelines, results

    monkeypatch.setattr(train, "train_models", fit_fixed_models)
    models = tmp_path / "models"
    training_path, report = train.run_training(train.DATA_PATH, models, tmp_path / "training")
    return training_path, report, models


def test_evaluation_preserves_frozen_models_and_saved_metrics(tmp_path, monkeypatch, frozen_run):
    training_path, training, models = frozen_run
    bundle_path = models / training["model_bundle"]
    original_bundle = bundle_path.read_bytes()

    def forbid_fitting(*args, **kwargs):
        raise AssertionError("Evaluation must never fit a model or preprocessor")

    monkeypatch.setattr(Pipeline, "fit", forbid_fitting)
    results, figures = tmp_path / "results", tmp_path / "figures"
    report = evaluate.run_evaluation(train.DATA_PATH, training_path, models, results, figures)
    assert bundle_path.read_bytes() == original_bundle
    assert json.loads((results / "evaluation.json").read_text()) == report
    csv = pd.read_csv(results / "test_predictions.csv")
    _, X_test, _, y_test = train.split_churn_data(train.load_churn_data())
    assert csv.source_row.tolist() == X_test.index.tolist()
    assert csv.actual_churn.tolist() == y_test.tolist()
    assert csv.customerID.is_unique
    for name, result in report["models"].items():
        probabilities = csv[f"{name}_probability"].to_numpy()
        flagged = csv[f"{name}_flagged"].to_numpy()
        selected = csv[f"{name}_outreach"].astype(bool).to_numpy()
        for key, value in evaluate.classification_metrics(y_test, flagged, probabilities).items():
            assert result[key] == pytest.approx(value) if isinstance(value, float) else result[key] == value
        assert result["outreach"]["contacts"] == selected.sum() == 281
        assert result["outreach"]["churners_found"] == y_test.to_numpy()[selected].sum()
        assert sum(result["calibration"]["counts"]) == len(y_test)
        if name in evaluate.MODEL_NAMES:
            assert result["threshold"] == 0.77
            np.testing.assert_array_equal(flagged, probabilities >= 0.77)
    assert report["models"]["majority_baseline"]["recall"] == 0
    assert report["models"]["majority_baseline"]["roc_auc"] == 0.5
    assert len(list(figures.glob("*.png"))) == 6

    # Rebuilding artifacts with the same frozen run gives identical results.
    again = evaluate.run_evaluation(train.DATA_PATH, training_path, models, tmp_path / "again", figures)
    assert again == report
    assert (tmp_path / "again/test_predictions.csv").read_bytes() == (results / "test_predictions.csv").read_bytes()

    # Report claims must reflect this evaluated run, including non-default thresholds.
    report_path, outline_path = build_report(results / "evaluation.json", training_path, tmp_path / "report")
    for path in (report_path, outline_path):
        text = path.read_text()
        for result in report["models"].values():
            assert f"{result['outreach']['recall_at_20_percent']:.2%}" in text
            assert f"{result['brier_score']:.4f}" in text
        assert "0.770000" in text
        assert "https://doi.org/10.1509/jmkr.43.2.204" in text
        assert "https://doi.org/10.1016/j.ejor.2011.09.031" in text
    training_path.write_text(training_path.read_text() + "\n")
    with pytest.raises(ValueError, match="training run differ"):
        build_report(results / "evaluation.json", training_path, tmp_path / "stale")


def test_evaluation_rejects_changed_dataset_before_scoring(tmp_path, frozen_run):
    training_path, _, models = frozen_run
    changed = tmp_path / "changed.csv"
    changed.write_bytes(train.DATA_PATH.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        evaluate.run_evaluation(changed, training_path, models, tmp_path / "results", tmp_path / "figures")
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("problem", ["version", "split", "metadata"])
def test_evaluation_rejects_incompatible_training_metadata(tmp_path, frozen_run, problem):
    training_path, report, models = frozen_run
    if problem == "version":
        report["scikit_learn_version"] = "different"
    elif problem == "split":
        # Change both copies to isolate the split validation.
        import joblib
        report["random_state"] = 7
        bundle_path = models / report["model_bundle"]
        bundle = joblib.load(bundle_path)
        bundle["report"] = report
        joblib.dump(bundle, bundle_path)
    else:
        report["models"]["decision_tree"]["threshold"] = 0.1
    training_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        evaluate.load_frozen_models(training_path, models)
