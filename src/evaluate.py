"""Evaluate frozen classifiers without fitting or tuning on the held-out rows."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.tree import export_text

from src.data_loader import DATA_PATH, ID_COLUMN, load_churn_data
from src.preprocessing import RANDOM_STATE, TEST_SIZE, split_churn_data
from src.train import PROJECT_ROOT

OUTREACH_BUDGET = 0.20
MODEL_NAMES = ("logistic_regression", "decision_tree")
DISPLAY_NAMES = {
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "majority_baseline": "Majority baseline",
}


def outreach_selection(probabilities, *, budget=OUTREACH_BUDGET, seed=RANDOM_STATE):
    """Rank scores, breaking ties with one seed-defined, label-blind row ordering."""
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite one-dimensional array.")
    if not 0 <= budget <= 1 or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Budget and probabilities must be between zero and one.")
    ordering = np.random.default_rng(seed).permutation(len(scores))
    ranks = np.empty(len(scores), dtype=int)
    ranks[ordering] = np.arange(len(scores))
    ranked = np.lexsort((ranks, -scores))
    selected = np.zeros(len(scores), dtype=bool)
    selected[ranked[:int(np.floor(budget * len(scores)))]] = True
    return selected


def classification_metrics(labels, predictions, probabilities):
    """Use fixed class ordering and churn=1 throughout."""
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_alert_rate": float(fp / (tn + fp)),
        "contact_count": int(tp + fp),
        "churners_found": int(tp),
    }


def load_frozen_models(training_report_path, models_dir):
    """Only load locally trusted joblib bundles with matching run metadata."""
    report = json.loads(Path(training_report_path).read_text())
    if report["scikit_learn_version"] != sklearn.__version__:
        raise ValueError("scikit-learn version differs from training. Install requirements.txt.")
    bundle_name = report["model_bundle"]
    if Path(bundle_name).name != bundle_name:
        raise ValueError("model_bundle must be a filename inside models-dir.")
    bundle = joblib.load(Path(models_dir) / bundle_name)
    if bundle["report"] != report:
        raise ValueError("Training report does not match the saved model bundle.")
    if set(bundle["pipelines"]) != set(MODEL_NAMES) or set(report["models"]) != set(MODEL_NAMES):
        raise ValueError("Expected both trained classifiers.")
    if (report["random_state"], report["test_size"], report["positive_class"]) != (RANDOM_STATE, TEST_SIZE, 1):
        raise ValueError("Training split settings or positive class do not match evaluation.")
    for name in MODEL_NAMES:
        if not np.isfinite(report["models"][name]["threshold"]):
            raise ValueError("Frozen thresholds must be finite.")
    return report, bundle["pipelines"]


def save_figures(labels, scores, results, pipelines, figures_dir):
    """Render noninteractive figures, including calibration bin support counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    figures_dir.mkdir(parents=True, exist_ok=True)
    colors = {"logistic_regression": "#187b8d", "decision_tree": "#dc7633", "majority_baseline": "#666666"}
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"}):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        for name, probabilities in scores.items():
            fpr, tpr, _ = roc_curve(labels, probabilities)
            ax.plot(fpr, tpr, color=colors[name], label=f"{DISPLAY_NAMES[name]} (AUC {results[name]['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], "k:", alpha=0.4)
        ax.set(xlabel="False-alert rate", ylabel="Churn recall", title="Held-out ROC curves")
        ax.legend(loc="lower right")
        fig.savefig(figures_dir / "roc_curves.png", dpi=160)
        plt.close(fig)

        fig, (ax, hist) = plt.subplots(2, 1, figsize=(7, 7), height_ratios=[2, 1], layout="constrained")
        ax.plot([0, 1], [0, 1], "k:", label="Perfect calibration")
        for name, probabilities in scores.items():
            bins = results[name]["calibration"]
            ax.plot(bins["mean_predicted_probability"], bins["observed_churn_rate"], "o-", color=colors[name], label=f"{DISPLAY_NAMES[name]} (Brier {results[name]['brier_score']:.3f})")
            hist.hist(probabilities, bins=np.linspace(0, 1, 11), histtype="step", color=colors[name], label=DISPLAY_NAMES[name])
        ax.set(xlabel="Mean predicted probability", ylabel="Observed churn rate", xlim=(0, 1), ylim=(0, 1), title="Held-out calibration (10 equal-width bins)")
        ax.legend(fontsize=9)
        hist.set(xlabel="Predicted churn probability", ylabel="Customers per bin")
        fig.savefig(figures_dir / "calibration.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
        for ax, (name, result) in zip(axes, results.items()):
            matrix = np.array(result["confusion_matrix"])
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(labels))
            for row in range(2):
                for col in range(2):
                    ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], xlabel="Predicted", ylabel="Actual", title=DISPLAY_NAMES[name])
        fig.suptitle("Frozen-threshold confusion matrices")
        fig.savefig(figures_dir / "confusion_matrices.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        names = list(results)
        found = [results[name]["outreach"]["churners_found"] for name in names]
        bars = ax.bar([DISPLAY_NAMES[name] for name in names], found, color=[colors[name] for name in names])
        ax.bar_label(bars, labels=[f"{n} ({n / np.sum(labels):.1%} recall)" for n in found], padding=4)
        contacts = results[names[0]]["outreach"]["contacts"]
        ax.set(ylabel="Actual churners identified", ylim=(0, max(found) * 1.25), title=f"Same 20% outreach budget: {contacts} contacts per model")
        fig.savefig(figures_dir / "outreach_comparison.png", dpi=160)
        plt.close(fig)

        pipeline = pipelines["logistic_regression"]
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
        coefficients = pipeline.named_steps["model"].coef_[0]
        indices = np.argsort(np.abs(coefficients))[-12:]
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        ax.barh(names[indices], coefficients[indices], color=[colors["logistic_regression"] if c > 0 else "#777777" for c in coefficients[indices]])
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(xlabel="Regularized coefficient (numeric features standardized)", title="Largest fitted coefficients: predictive associations")
        fig.savefig(figures_dir / "logistic_coefficients.png", dpi=160)
        plt.close(fig)

        tree = pipelines["decision_tree"]
        fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
        plot_tree(tree.named_steps["model"], feature_names=tree.named_steps["preprocess"].get_feature_names_out(), class_names=["Stay", "Churn"], filled=True, rounded=True, fontsize=10, ax=ax)
        ax.set_title("Training-fitted tree: predictive associations, no intervention effects")
        fig.savefig(figures_dir / "decision_tree.png", dpi=160)
        plt.close(fig)


def run_evaluation(data_path, training_report_path, models_dir, results_dir, figures_dir):
    """Score the reserved partition with the already frozen experiment settings."""
    data_path, results_dir, figures_dir = Path(data_path), Path(results_dir), Path(figures_dir)
    training, pipelines = load_frozen_models(training_report_path, models_dir)
    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if dataset_hash != training["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from training. Restore the original CSV.")
    data = load_churn_data(data_path)
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != dataset_hash:
        raise ValueError("Dataset changed while being read.")
    X_train, X_test, y_train, y_test = split_churn_data(data)
    if len(X_train) != training["training_records"]:
        raise ValueError("Training partition size differs from the saved report.")
    scores = {}
    thresholds = {}
    for name, pipeline in pipelines.items():
        positive_index = list(pipeline.classes_).index(1)
        scores[name] = pipeline.predict_proba(X_test)[:, positive_index]
        thresholds[name] = training["models"][name]["threshold"]
    # A prior-probability baseline predicts the majority class at threshold 0.5.
    scores["majority_baseline"] = np.full(len(y_test), float(y_train.mean()))
    thresholds["majority_baseline"] = 0.5
    predictions = pd.DataFrame({"source_row": X_test.index, ID_COLUMN: data.loc[X_test.index, ID_COLUMN].to_numpy(), "actual_churn": y_test.to_numpy()})
    results = {}
    for name, probabilities in scores.items():
        selected = outreach_selection(probabilities)
        flagged = probabilities >= thresholds[name]
        result = classification_metrics(y_test, flagged, probabilities)
        found = int(y_test.to_numpy()[selected].sum())
        contacts = int(selected.sum())
        observed, predicted = calibration_curve(y_test, probabilities, n_bins=10, strategy="uniform")
        # Match sklearn's interval convention: a boundary belongs to the lower bin.
        bin_ids = np.searchsorted(np.linspace(0, 1, 11)[1:-1], probabilities)
        counts = np.bincount(bin_ids, minlength=10)
        result.update({
            "threshold": float(thresholds[name]),
            "outreach": {"contacts": contacts, "churners_found": found, "recall_at_20_percent": found / int(y_test.sum()), "precision_at_20_percent": found / contacts if contacts else 0.0},
            "calibration": {"strategy": "uniform", "n_bins": 10, "nonempty_bin_ids": np.flatnonzero(counts).tolist(), "counts": counts[counts > 0].tolist(), "mean_predicted_probability": predicted.tolist(), "observed_churn_rate": observed.tolist()},
        })
        results[name] = result
        predictions[f"{name}_probability"] = probabilities
        predictions[f"{name}_flagged"] = flagged.astype(int)
        predictions[f"{name}_outreach"] = selected.astype(int)

    lr = pipelines["logistic_regression"]
    coefficients = [{"feature": str(feature), "coefficient": float(coefficient)} for feature, coefficient in zip(lr.named_steps["preprocess"].get_feature_names_out(), lr.named_steps["model"].coef_[0])]
    tree = pipelines["decision_tree"]
    report = {
        "training_report_sha256": hashlib.sha256(Path(training_report_path).read_bytes()).hexdigest(),
        "model_bundle": training["model_bundle"], "dataset_sha256": dataset_hash,
        "scikit_learn_version": sklearn.__version__, "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE, "test_records": len(y_test), "test_churners": int(y_test.sum()),
        "positive_class": 1, "outreach_budget": OUTREACH_BUDGET,
        "tie_rule": "Descending score, then rank in numpy default_rng(42).permutation of fixed test-row positions; identical ordering for every model; no labels used.",
        "confusion_matrix_order": "Rows actual [0, 1]; columns predicted [0, 1]",
        "baseline": "Training churn prevalence as probability, majority (stay) prediction at 0.5; outreach uses label-blind tie ordering.",
        "models": results, "logistic_coefficients": coefficients,
        "decision_tree_rules": export_text(tree.named_steps["model"], feature_names=list(tree.named_steps["preprocess"].get_feature_names_out()), decimals=4),
    }
    save_figures(y_test, scores, results, pipelines, figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(results_dir / "test_predictions.csv", index=False, float_format="%.17g")
    (results_dir / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--training-report", type=Path, default=PROJECT_ROOT / "reports/results/training_cv.json")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "reports/results")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports/figures")
    args = parser.parse_args()
    report = run_evaluation(args.data, args.training_report, args.models_dir, args.results_dir, args.figures_dir)
    print(f"Held-out customers: {report['test_records']:,}; actual churners: {report['test_churners']}")
    for name, result in report["models"].items():
        outreach = result["outreach"]
        print(f"{name}: {outreach['churners_found']}/{report['test_churners']} churners found among {outreach['contacts']} contacts; recall {outreach['recall_at_20_percent']:.2%}; Brier {result['brier_score']:.4f}")


if __name__ == "__main__":
    main()
