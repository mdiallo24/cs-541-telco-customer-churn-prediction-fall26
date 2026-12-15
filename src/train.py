"""Tune and save both churn classifiers using the training partition."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import NamedTemporaryFile
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import CHURN_LABELS, DATA_PATH, load_churn_data
from src.outreach import make_outreach_recall_scorer
from src.preprocessing import RANDOM_STATE, TEST_SIZE, build_preprocessor, split_churn_data

CV_FOLDS = 5
OUTREACH_BUDGET = 0.20
OUTREACH_TIE_SEED = 42
PRIMARY_SCORER = "recall_at_20"
FALSE_ALERT_CAP = 0.20
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ========= Select the optimal threshold for a given false alert cap. =========

def select_threshold(
    labels: pd.Series, probabilities: np.ndarray, *, false_alert_cap: float
) -> dict[str, float]:
    """Maximize recall within the false-alert cap for flags scored >= threshold."""
    false_alert_rates, recalls, thresholds = roc_curve(
        labels, probabilities, drop_intermediate=False
    )
    eligible = np.flatnonzero(false_alert_rates <= false_alert_cap)
    # Break recall ties by choosing fewer false alerts, then the higher threshold.
    index = max(eligible, key=lambda i: (
        recalls[i], -false_alert_rates[i], thresholds[i]))
    threshold = thresholds[index]
    if np.isposinf(threshold):
        threshold = np.nextafter(1.0, np.inf)
    return {
        "threshold": float(threshold),
        "oof_churn_recall": float(recalls[index]),
        "oof_false_alert_rate": float(false_alert_rates[index]),
    }


# ========= Train both classifiers and return the fitted pipelines and cross-validation results. =========

def train_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[dict[str, Pipeline], dict]:
    """Tune, choose flagging thresholds and refit on the supplied training rows."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)
    folds = list(cv.split(X_train, y_train))
    specifications = {
        "logistic_regression": (
            LogisticRegression(solver="lbfgs", max_iter=1000,
                               random_state=RANDOM_STATE),
            True,
            {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            False,
            {"model__max_depth": [2, 3, 4, 5],
                "model__min_samples_leaf": [25, 50, 100]},
        ),
    }

    scoring = {
        PRIMARY_SCORER: make_outreach_recall_scorer(budget=OUTREACH_BUDGET, seed=OUTREACH_TIE_SEED),
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    pipelines = {}
    results = {}
    for name, (model, scale_numeric, grid) in specifications.items():
        pipeline = Pipeline(
            [("preprocess", build_preprocessor(
                scale_numeric=scale_numeric)), ("model", model)]
        )
        search = GridSearchCV(
            pipeline, grid, cv=folds,
            scoring=scoring, refit=PRIMARY_SCORER, error_score="raise",
        )
        search.fit(X_train, y_train)
        selected = search.best_estimator_
        oof_probabilities = cross_val_predict(
            clone(selected), X_train, y_train, cv=folds, method="predict_proba"
        )[:, list(selected.classes_).index(CHURN_LABELS["Yes"])]
        cv_results = search.cv_results_
        candidates = [
            {
                "params": params,
                **{
                    f"{stat}_{metric}": float(cv_results[f"{stat}_test_{metric}"][i])
                    for metric in scoring for stat in ("mean", "std")
                },
            }
            for i, params in enumerate(cv_results["params"])
        ]
        selected_scores = candidates[search.best_index_]
        pipelines[name] = selected
        results[name] = {
            "selected_params": search.best_params_,
            "mean_cv_recall_at_20": selected_scores["mean_recall_at_20"],
            "mean_cv_f1": selected_scores["mean_f1"],
            "mean_cv_roc_auc": selected_scores["mean_roc_auc"],
            **select_threshold(y_train, oof_probabilities, false_alert_cap=FALSE_ALERT_CAP),
            "candidates": candidates,
        }

    return pipelines, results


# ======== Run the training and save a uniquely named model bundle and report. =========

def run_training(
    data_path: Path, models_dir: Path, results_dir: Path
) -> tuple[Path, dict]:
    """Publish a report referencing a complete, uniquely named model bundle."""
    with data_path.open("rb") as dataset:
        dataset_hash = hashlib.file_digest(dataset, "sha256").hexdigest()
    data = load_churn_data(data_path)
    X_train, _, y_train, y_test = split_churn_data(data)
    with data_path.open("rb") as dataset:
        if hashlib.file_digest(dataset, "sha256").hexdigest() != dataset_hash:
            raise ValueError(
                "The dataset changed while it was being read. Run training again.")
    pipelines, model_results = train_models(X_train, y_train)

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / f"churn_training_{uuid4().hex}.joblib"
    report_path = results_dir / "training_cv.json"
    report = {
        "model_bundle": bundle_path.name,
        "dataset_sha256": dataset_hash,
        "cleaning_policy": "Exclude records with blank TotalCharges after validation and before splitting.",
        "cleaned_records": len(data),
        "python_version": python_version(),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "pandas", "scipy", "joblib")
        },
        "scikit_learn_version": sklearn.__version__,
        "training_records": len(y_train),
        "test_records": len(y_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "positive_class": CHURN_LABELS["Yes"],
        "selection_metric": "mean CV Recall@20%",
        "selection_tie_policy": "First candidate in GridSearchCV order among exact ties.",
        "outreach_budget": OUTREACH_BUDGET,
        "outreach_tie_seed": OUTREACH_TIE_SEED,
        "oof_false_alert_cap": FALSE_ALERT_CAP,
        "models": model_results,
    }
    staged_report = None
    try:
        joblib.dump({"report": report, "pipelines": pipelines},
                    bundle_path, compress=3)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=results_dir, delete=False) as file:
            staged_report = Path(file.name)
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        staged_report.replace(report_path)
    except Exception:
        bundle_path.unlink(missing_ok=True)
        if staged_report is not None:
            staged_report.unlink(missing_ok=True)
        raise

    return report_path, report


# ======================== Command-line interface to run the training. ========================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--models-dir", type=Path,
                        default=PROJECT_ROOT / "models")
    parser.add_argument("--results-dir", type=Path,
                        default=PROJECT_ROOT / "reports/results")
    args = parser.parse_args()
    report_path, report = run_training(
        args.data, args.models_dir, args.results_dir)
    print(f"Training rows: {report['training_records']:,}")
    print(f"Primary selection: {report['selection_metric']} "
          f"(per-fold budget {report['outreach_budget']:.0%}, tie seed {report['outreach_tie_seed']})")
    print(f"Secondary threshold analysis: {report['oof_false_alert_cap']:.0%} false-positive rate cap")
    for name, result in report["models"].items():
        print(
            f"{name}: selected {result['selected_params']}, "
            f"CV Recall@20% {result['mean_cv_recall_at_20']:.4f}, "
            f"F1 {result['mean_cv_f1']:.4f}, ROC-AUC {result['mean_cv_roc_auc']:.4f}"
        )
        for candidate in result["candidates"]:
            print(
                f"  {candidate['params']}: "
                f"Recall@20% {candidate['mean_recall_at_20']:.4f} +/- {candidate['std_recall_at_20']:.4f}, "
                f"F1 {candidate['mean_f1']:.4f} +/- {candidate['std_f1']:.4f}, "
                f"ROC-AUC {candidate['mean_roc_auc']:.4f} +/- {candidate['std_roc_auc']:.4f}"
            )
        print(
            f"  Secondary out-of-fold results: threshold {result['threshold']:.6f}, "
            f"recall {result['oof_churn_recall']:.2%}, "
            f"false-positive rate {result['oof_false_alert_rate']:.2%}"
        )
    print(f"Saved model bundle: {args.models_dir / report['model_bundle']}")
    print(f"Saved cross-validation report: {report_path}")


if __name__ == "__main__":
    main()
