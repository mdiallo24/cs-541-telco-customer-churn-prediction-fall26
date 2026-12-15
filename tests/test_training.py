import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold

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
    grid_search = train.GridSearchCV
    fit_transform = ColumnTransformer.fit_transform
    expected_folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                          .split(X_train, y_train))
    allowed_fit_indexes = [X_train.index, *(X_train.iloc[rows].index for rows, _ in expected_folds)]
    searches = []

    def check_training_input(features, labels):
        pd.testing.assert_frame_equal(features, X_train)
        pd.testing.assert_series_equal(labels, y_train)
        return fit_models(features, labels)

    def check_search(*args, **kwargs):
        assert kwargs["refit"] == "recall_at_20"
        assert len(kwargs["cv"]) == 5
        for (fit, validation), (expected_fit, expected_validation) in zip(kwargs["cv"], expected_folds):
            np.testing.assert_array_equal(fit, expected_fit)
            np.testing.assert_array_equal(validation, expected_validation)
        search = grid_search(*args, **kwargs)
        searches.append(search)
        return search

    def check_preprocessor_fit(self, features, *args, **kwargs):
        assert any(features.index.equals(index) for index in allowed_fit_indexes)
        return fit_transform(self, features, *args, **kwargs)

    monkeypatch.setattr(train, "train_models", check_training_input)
    monkeypatch.setattr(train, "GridSearchCV", check_search)
    monkeypatch.setattr(ColumnTransformer, "fit_transform", check_preprocessor_fit)
    models_dir = tmp_path / "models"
    report_path, report = train.run_training(train.DATA_PATH, models_dir, tmp_path / "results")
    assert json.loads(report_path.read_text()) == report
    assert report["training_records"] == len(X_train)
    assert report["test_records"] == len(X_test)
    assert report["cleaned_records"] == len(X_train) + len(X_test)
    assert "TotalCharges" in report["cleaning_policy"]
    assert report["cv_folds"] == 5
    assert report["selection_metric"] == "mean CV Recall@20%"
    assert report["outreach_budget"] == 0.20
    assert report["outreach_tie_seed"] == 42
    assert report["oof_false_alert_cap"] == 0.20

    bundle = joblib.load(models_dir / report["model_bundle"])
    assert bundle["report"] == report
    assert set(bundle["pipelines"]) == {"logistic_regression", "decision_tree"}
    candidates = report["models"]["logistic_regression"]["candidates"]
    assert [row["params"]["model__C"] for row in candidates] == [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    assert len(searches) == len(bundle["pipelines"])
    for (name, pipeline), search in zip(bundle["pipelines"].items(), searches):
        result = report["models"][name]
        assert result["oof_false_alert_rate"] <= train.FALSE_ALERT_CAP
        candidates = result["candidates"]
        assert len(candidates) == len(search.cv_results_["params"])
        for i, row in enumerate(candidates):
            assert row["params"] == search.cv_results_["params"][i]
            for metric in ("recall_at_20", "f1", "roc_auc"):
                for stat in ("mean", "std"):
                    assert row[f"{stat}_{metric}"] == search.cv_results_[f"{stat}_test_{metric}"][i]
        selected = max(candidates, key=lambda row: row["mean_recall_at_20"])
        assert result["selected_params"] == selected["params"]
        for metric in ("recall_at_20", "f1", "roc_auc"):
            assert result[f"mean_cv_{metric}"] == selected[f"mean_{metric}"]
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
