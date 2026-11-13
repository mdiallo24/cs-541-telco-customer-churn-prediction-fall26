import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import train


def test_threshold_keeps_tied_scores_together_and_respects_cap():
    labels = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    probabilities = np.array([0.8, 0.6, 0.6, 0.1, 0.95, 0.7, 0.6, 0.3])

    result = train.select_threshold(labels, probabilities, false_alert_cap=0.25)

    assert result["threshold"] == 0.7
    assert result["oof_churn_recall"] == 0.5
    assert result["oof_false_alert_rate"] == 0.25


def test_threshold_can_flag_no_records_even_if_a_score_is_one():
    result = train.select_threshold(
        pd.Series([0, 1]), np.array([1.0, 0.5]), false_alert_cap=0.0
    )

    assert result["threshold"] > 1
    assert result["oof_churn_recall"] == result["oof_false_alert_rate"] == 0


def test_training_uses_only_training_rows_and_saves_reloadable_models(tmp_path, monkeypatch):
    X_train, X_test, y_train, _ = train.split_churn_data(train.load_churn_data())
    fit_models = train.train_models

    def check_training_input(features, labels):
        pd.testing.assert_frame_equal(features, X_train)
        pd.testing.assert_series_equal(labels, y_train)
        return fit_models(features, labels)

    monkeypatch.setattr(train, "train_models", check_training_input)
    models_dir = tmp_path / "models"
    report_path, report = train.run_training(train.DATA_PATH, models_dir, tmp_path / "results")
    assert json.loads(report_path.read_text()) == report
    assert report["training_records"] == len(X_train)
    assert report["cv_folds"] == 5

    bundle = joblib.load(models_dir / report["model_bundle"])
    assert bundle["report"] == report
    assert set(bundle["pipelines"]) == {"logistic_regression", "decision_tree"}
    for name, pipeline in bundle["pipelines"].items():
        result = report["models"][name]
        assert result["oof_false_alert_rate"] <= train.FALSE_ALERT_CAP
        assert result["mean_cv_f1"] == max(row["mean_f1"] for row in result["candidates"])
        assert set(pipeline.classes_) == {0, 1}
        assert all(pipeline.get_params()[key] == value for key, value in result["selected_params"].items())
        assert np.isfinite(pipeline.predict_proba(X_train.iloc[:5])).all()
        assert len(X_test.index.intersection(X_train.index)) == 0


def test_failed_report_publish_leaves_prior_run_usable(tmp_path, monkeypatch):
    models = tmp_path / "models"
    results = tmp_path / "results"
    models.mkdir()
    results.mkdir()
    previous_bundle = models / "previous.joblib"
    previous_bundle.write_bytes(b"previous model")
    report = results / "training_cv.json"
    report.write_text('{"model_bundle": "previous.joblib"}')
    monkeypatch.setattr(train, "train_models", lambda X, y: ({}, {"bad": float("nan")}))

    with pytest.raises(ValueError, match="Out of range float"):
        train.run_training(train.DATA_PATH, models, results)

    assert list(models.iterdir()) == [previous_bundle]
    assert list(results.iterdir()) == [report]
    assert json.loads(report.read_text()) == {"model_bundle": "previous.joblib"}
