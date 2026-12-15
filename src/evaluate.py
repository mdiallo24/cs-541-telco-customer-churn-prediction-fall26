"""Evaluate the frozen churn pipelines on the reserved customer partition."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.utils.validation import check_is_fitted

from src.baselines import (
    contract_outreach_scores, expected_random_outreach, majority_class_baseline,
    random_outreach_scores,
)
from src.data_loader import CHURN_LABELS, DATA_PATH, load_churn_data
from src.evaluation_figures import save_figures
from src.outreach import outreach_metrics, rank_customers
from src.preprocessing import RANDOM_STATE, TEST_SIZE, split_churn_data
from src.train import CV_FOLDS, FALSE_ALERT_CAP, OUTREACH_BUDGET, OUTREACH_TIE_SEED, PROJECT_ROOT

POSITIVE_CLASS = CHURN_LABELS["Yes"]
CLEANING_POLICY = "Exclude records with blank TotalCharges after validation and before splitting."
SELECTED_PARAMS = {
    "logistic_regression": {"model__C": 100.0},
    "decision_tree": {"model__max_depth": 4, "model__min_samples_leaf": 25},
}
CALIBRATION_EDGES = np.arange(11) / 10


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def training_settings():
    """Return metadata required by the frozen experiment and local runtime."""
    return {
        "cleaning_policy": CLEANING_POLICY,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "positive_class": POSITIVE_CLASS,
        "selection_metric": "mean CV Recall@20%",
        "selection_tie_policy": "First candidate in GridSearchCV order among exact ties.",
        "outreach_budget": OUTREACH_BUDGET,
        "outreach_tie_seed": OUTREACH_TIE_SEED,
        "oof_false_alert_cap": FALSE_ALERT_CAP,
        "python_version": python_version(),
        "scikit_learn_version": version("scikit-learn"),
        "dependency_versions": {
            package: version(package) for package in ("numpy", "pandas", "scipy", "joblib")
        },
    }


def load_training_artifacts(report_path, models_dir, dataset_hash, training_count, test_count):
    """Validate metadata before loading a trusted local joblib bundle."""
    report = json.loads(report_path.read_bytes())
    expected = {
        **training_settings(),
        "dataset_sha256": dataset_hash,
        "cleaned_records": training_count + test_count,
        "training_records": training_count,
        "test_records": test_count,
    }
    if not isinstance(report, dict):
        raise ValueError("Training report must be a JSON object.")
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Incompatible training report field {key!r}.")

    bundle_name = report.get("model_bundle")
    if (not isinstance(bundle_name, str) or Path(bundle_name).name != bundle_name
            or not bundle_name.endswith(".joblib")):
        raise ValueError("Training report must reference a local .joblib filename.")
    bundle_path = models_dir / bundle_name
    bundle_hash = sha256(bundle_path)
    bundle = joblib.load(bundle_path)
    if sha256(bundle_path) != bundle_hash:
        raise ValueError("Model bundle changed while it was being read.")
    if not isinstance(bundle, dict) or bundle.get("report") != report:
        raise ValueError("Training report does not match the model bundle.")

    pipelines = bundle.get("pipelines")
    models = report.get("models")
    if (not isinstance(pipelines, dict) or not isinstance(models, dict)
            or pipelines.keys() != SELECTED_PARAMS.keys() or models.keys() != pipelines.keys()):
        raise ValueError("Training report and bundle must contain both frozen models.")
    thresholds = {}
    for name, expected_params in SELECTED_PARAMS.items():
        pipeline = pipelines[name]
        model = models[name]
        winner = max(model["candidates"], key=lambda row: row["mean_recall_at_20"])
        params = pipeline.get_params()
        if (model["selected_params"] != expected_params or winner["params"] != expected_params
                or any(params.get(key) != value for key, value in expected_params.items())
                or any(model[f"mean_cv_{metric}"] != winner[f"mean_{metric}"]
                       for metric in ("recall_at_20", "f1", "roc_auc"))):
            raise ValueError(f"Selected settings or scores disagree for {name}.")
        check_is_fitted(pipeline)
        if set(pipeline.classes_) != {0, POSITIVE_CLASS}:
            raise ValueError(f"Unexpected class labels for {name}.")
        threshold = model["threshold"]
        if (not 0 <= threshold <= np.nextafter(1.0, np.inf)
                or not 0 <= model["oof_false_alert_rate"] <= FALSE_ALERT_CAP
                or not 0 <= model["oof_churn_recall"] <= 1):
            raise ValueError(f"Invalid frozen threshold metadata for {name}.")
        thresholds[name] = threshold
    return report, bundle_hash, pipelines, thresholds


def classification_metrics(labels, predictions, scores=None):
    """Score binary decisions and optionally compute ROC-AUC from scores."""
    matrix = confusion_matrix(labels, predictions, labels=[0, POSITIVE_CLASS])
    tn, fp, _, _ = matrix.ravel().tolist()
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
        "contacts": int(np.count_nonzero(np.asarray(predictions) == POSITIVE_CLASS)),
        "confusion_matrix": matrix.tolist(),
    }
    if scores is not None:
        metrics["roc_auc"] = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None
    return metrics


def calibration_metrics(labels, scores):
    """Use ten equal-width bins, including 1.0 in the final bin."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    assignments = np.searchsorted(CALIBRATION_EDGES[1:-1], scores, side="right")
    bins = []
    for i, (lower, upper) in enumerate(zip(CALIBRATION_EDGES, CALIBRATION_EDGES[1:])):
        mask = assignments == i
        if mask.any():
            bins.append({
                "lower": float(lower),
                "upper": float(upper),
                "count": int(mask.sum()),
                "mean_probability": float(scores[mask].mean()),
                "observed_churn_rate": float(labels[mask].mean()),
            })
    return {"brier_score": float(brier_score_loss(labels, scores)), "bins": bins}


def evaluate_holdout(pipelines, thresholds, features, labels):
    """Score fitted pipelines and baseline strategies on the same ordered rows."""
    if not features.index.equals(labels.index):
        raise ValueError("Held-out feature and label rows must have the same ordered index.")
    scores = {}
    default, frozen, calibration, roc = {}, {}, {}, {}
    for name, pipeline in pipelines.items():
        positive_column = list(pipeline.classes_).index(POSITIVE_CLASS)
        probability = pipeline.predict_proba(features)[:, positive_column]
        scores[name] = probability
        default[name] = classification_metrics(labels, pipeline.predict(features), probability)
        threshold = thresholds[name]
        frozen[name] = {
            "threshold": float(threshold),
            **classification_metrics(labels, probability >= threshold),
        }
        calibration[name] = calibration_metrics(labels, probability)
        fpr, tpr, _ = roc_curve(labels, probability, pos_label=POSITIVE_CLASS)
        roc[name] = (fpr, tpr)

    count = len(labels)
    churners = int(np.count_nonzero(labels == POSITIVE_CLASS))
    predictions, majority_scores = majority_class_baseline(count)
    default["majority_class"] = classification_metrics(labels, predictions, majority_scores)
    scores["contract_rule"] = contract_outreach_scores(features)
    scores["seeded_random"] = random_outreach_scores(count)

    outreach, gains = {}, {}
    for name, values in scores.items():
        metrics = outreach_metrics(labels, values, budget=OUTREACH_BUDGET, seed=OUTREACH_TIE_SEED)
        outreach[name] = metrics
        if name == "seeded_random":
            continue
        ranking = rank_customers(values, seed=OUTREACH_TIE_SEED)
        selected = metrics["customers_selected"]
        values = np.asarray(values)
        cutoff = float(values[ranking[selected - 1]]) if selected else None
        tied = values == cutoff
        metrics["cutoff"] = {
            "score": cutoff,
            "customers_tied": int(tied.sum()),
            "tied_customers_selected": int(tied[ranking[:selected]].sum()),
        }
        found = np.r_[0, np.cumsum(labels.to_numpy()[ranking] == POSITIVE_CLASS)]
        gains[name] = found / churners if churners else np.zeros(count + 1)

    random_expectation = expected_random_outreach(count, churners, budget=OUTREACH_BUDGET)
    return {
        "held_out": {"customers": count, "churners": churners, "non_churners": count - churners},
        "outreach": {
            "realized": outreach,
            "theoretical_random": random_expectation,
            "theoretical_maximum_recall": min(random_expectation["customers_selected"], churners) / churners
            if churners else 0.0,
        },
        "default_classification": default,
        "frozen_thresholds": frozen,
        "calibration": calibration,
    }, {"gains": gains, "roc": roc}


def write_outputs(results, curves, results_dir, figures_dir):
    """Save plot pairs and their corresponding machine-readable metrics."""
    results["figures"] = save_figures(results, curves, figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "evaluation.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--training-report", type=Path,
                        default=PROJECT_ROOT / "reports/results/training_cv.json")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "reports/results")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports/figures")
    args = parser.parse_args()

    dataset_hash = sha256(args.data)
    training_hash = sha256(args.training_report)
    X_train, X_test, _, y_test = split_churn_data(load_churn_data(args.data))
    if sha256(args.data) != dataset_hash:
        raise ValueError("Dataset changed while it was being read.")
    if (len(X_train), len(X_test), int(y_test.sum())) != (5625, 1407, 374):
        raise ValueError("Unexpected partition size or held-out churn count.")
    report, bundle_hash, pipelines, thresholds = load_training_artifacts(
        args.training_report, args.models_dir, dataset_hash, len(X_train), len(X_test)
    )
    if sha256(args.training_report) != training_hash:
        raise ValueError("Training report changed while it was being read.")
    results, curves = evaluate_holdout(pipelines, thresholds, X_test, y_test)
    results["training_artifacts"] = {
        "training_report": args.training_report.name,
        "training_report_sha256": training_hash,
        "model_bundle": report["model_bundle"],
        "model_bundle_sha256": bundle_hash,
        "selected_params": {name: model["selected_params"] for name, model in report["models"].items()},
    }
    results["experiment"] = {
        **training_settings(),
        **{key: report[key] for key in ("dataset_sha256", "cleaned_records", "training_records", "test_records")},
        "matplotlib_version": version("matplotlib"),
        "calibration_bin_edges": CALIBRATION_EDGES.tolist(),
        "calibration_bin_rule": "Left-inclusive, right-exclusive, with 1.0 included in the final bin.",
        "confusion_matrix_labels": [0, POSITIVE_CLASS],
    }
    path = write_outputs(results, curves, args.results_dir, args.figures_dir)
    print(f"Held-out customers: {len(y_test):,} ({int(y_test.sum())} churners)")
    for section in ("outreach", "default_classification", "frozen_thresholds", "calibration"):
        print(f"\n{section.replace('_', ' ').title()}")
        print(json.dumps(results[section], indent=2))
    print(f"\nSaved results to {path} and figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
