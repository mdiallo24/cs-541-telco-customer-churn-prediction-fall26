"""Describe the fitted churn models using their saved training artifacts."""

import argparse
import json
from math import exp
from pathlib import Path

import numpy as np

from src.data_loader import DATA_PATH
from src.evaluate import POSITIVE_CLASS, load_training_artifacts, sha256
from src.interpretation_figures import save_figures
from src.train import PROJECT_ROOT

CONTRASTS = {
    "Contract": [("Month-to-month", "Two year"), ("One year", "Two year")],
    "InternetService": [("Fiber optic", "DSL")],
    "PaymentMethod": [
        ("Electronic check", "Mailed check"),
        ("Electronic check", "Bank transfer (automatic)"),
        ("Electronic check", "Credit card (automatic)"),
    ],
    "OnlineSecurity": [("Yes", "No")],
    "TechSupport": [("Yes", "No")],
}
NUMERIC_CHANGES = {"tenure": (12, "months"), "MonthlyCharges": (10, "USD"), "TotalCharges": (100, "USD")}


def transformed_features(preprocessor):
    """Pair fitted output names with source columns and one-hot categories."""
    names = preprocessor.get_feature_names_out()
    columns = {name: columns for name, _, columns in preprocessor.transformers_}
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encode"]
    if encoder.drop is not None or encoder.min_frequency is not None or encoder.max_categories is not None:
        raise ValueError("Interpretation requires the project's full one-hot encoding.")
    features = [None] * len(names)
    numeric = [{"source_feature": name, "category": None} for name in columns["numeric"]]
    categorical = [
        {"source_feature": name, "category": str(category)}
        for name, categories in zip(columns["categorical"], encoder.categories_, strict=True)
        for category in categories
    ]
    for group, rows in (("numeric", numeric), ("categorical", categorical)):
        indices = range(*preprocessor.output_indices_[group].indices(len(names)))
        for index, row in zip(indices, rows, strict=True):
            features[index] = {"transformed_feature": str(names[index]), **row}
    if any(row is None for row in features):
        raise ValueError("Transformed features do not match the fitted preprocessing groups.")
    return features


def logistic_interpretation(pipeline):
    """Extract coefficients and compute model-implied odds ratios."""
    preprocessor, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    features = transformed_features(preprocessor)
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
    if list(model.classes_) != [0, POSITIVE_CLASS] or model.coef_.shape != (1, len(features)):
        raise ValueError("Unexpected logistic regression classes or coefficient dimensions.")
    coefficients = []
    by_category = {}
    for feature, value in zip(features, model.coef_[0], strict=True):
        value = float(value)
        coefficients.append({
            **feature, "coefficient": value, "magnitude": abs(value),
            "direction": "positive" if value > 0 else "negative" if value < 0 else "zero",
            "exp_coefficient": exp(value),
        })
        by_category[feature["source_feature"], feature["category"]] = value

    scaling = []
    numeric = [row for row in coefficients if row["category"] is None]
    for row, mean, variance, scale in zip(numeric, scaler.mean_, scaler.var_, scaler.scale_, strict=True):
        name, coefficient = row["source_feature"], row["coefficient"]
        sd = float(np.sqrt(variance))
        scaling_row = {
            "feature": name, "fitted_mean": float(mean), "fitted_standard_deviation": sd,
            "scaler_divisor": float(scale),
            "odds_ratio_per_standard_deviation": exp(coefficient * sd / scale) if sd else None,
        }
        if name in NUMERIC_CHANGES:
            change, units = NUMERIC_CHANGES[name]
            scaling_row.update(original_unit_change=change, units=units,
                               odds_ratio_for_original_unit_change=exp(coefficient * change / scale))
        scaling.append(scaling_row)

    contrasts = []
    for feature, pairs in CONTRASTS.items():
        for category, reference in pairs:
            if (feature, category) in by_category and (feature, reference) in by_category:
                difference = by_category[feature, category] - by_category[feature, reference]
                contrasts.append({
                    "feature": feature, "category": category, "reference_category": reference,
                    "coefficient_difference": difference, "odds_ratio": exp(difference),
                    "comparison": "All other model inputs held constant.",
                    **({"scope": "Customers with internet service."}
                       if feature in {"OnlineSecurity", "TechSupport"} else {}),
                })
    positive = sorted((row for row in coefficients if row["coefficient"] > 0),
                      key=lambda row: -row["coefficient"])[:6]
    negative = sorted((row for row in coefficients if row["coefficient"] < 0),
                      key=lambda row: row["coefficient"])[:6]
    return {
        "intercept": float(model.intercept_[0]), "coefficients": coefficients,
        "numeric_scaling": scaling, "categorical_contrasts": contrasts,
        "strongest_positive": positive, "strongest_negative": negative,
    }


def tree_interpretation(pipeline):
    """Read every fitted node and express branch conditions in original units."""
    preprocessor, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    features = transformed_features(preprocessor)
    numeric = preprocessor.named_transformers_["numeric"].named_steps
    if "scale" in numeric:
        raise ValueError("This interpretation expects the project's unscaled tree features.")
    tree = model.tree_
    positive = list(model.classes_).index(POSITIVE_CLASS)
    nodes, leaves = [], []

    def visit(node_id, path):
        values = tree.value[node_id, 0]
        left, right = int(tree.children_left[node_id]), int(tree.children_right[node_id])
        node = {
            "node_id": node_id, "training_samples": int(tree.n_node_samples[node_id]),
            "estimated_churn_probability": float(values[positive] / values.sum()),
        }
        nodes.append(node)
        if left == right:
            leaves.append({**node, "path": path})
            return

        feature = features[tree.feature[node_id]]
        name, category = feature["source_feature"], feature["category"]
        threshold = float(tree.threshold[node_id])
        if category is not None and 0 <= threshold < 1:
            left_condition, right_condition = f"{name} ≠ {category}", f"{name} = {category}"
        else:
            label = name if category is None else feature["transformed_feature"]
            left_condition = f"{label} ≤ {threshold:.6g}"
            right_condition = f"{label} > {threshold:.6g}"
        node["split"] = {
            **feature, "threshold": threshold, "left_node": left, "right_node": right,
            "units": NUMERIC_CHANGES[name][1] if category is None and name in NUMERIC_CHANGES else None,
            "left_condition": left_condition, "right_condition": right_condition,
        }
        visit(left, [*path, left_condition])
        visit(right, [*path, right_condition])

    visit(0, [])
    transformed, aggregated = [], {}
    for feature, importance in zip(features, model.feature_importances_, strict=True):
        importance = float(importance)
        transformed.append({**feature, "importance": importance})
        name = feature["source_feature"]
        aggregated[name] = aggregated.get(name, 0.0) + importance
    return {
        "depth": int(model.get_depth()), "leaf_count": int(model.get_n_leaves()),
        "node_count": int(tree.node_count),
        "nodes": nodes, "leaves": leaves,
        "highest_risk_leaf": max(leaves, key=lambda leaf: leaf["estimated_churn_probability"]),
        "lowest_risk_leaf": min(leaves, key=lambda leaf: leaf["estimated_churn_probability"]),
        "transformed_importance": transformed,
        "aggregated_importance": dict(sorted(aggregated.items(), key=lambda row: -row[1])),
    }


def write_interpretation(results, results_dir, figures_dir):
    """Write the interpretation and the matching figures."""
    results["figures"] = save_figures(results, figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "interpretation.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--training-report", type=Path, default=PROJECT_ROOT / "reports/results/training_cv.json")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "reports/results")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports/figures")
    args = parser.parse_args()
    report_hash = sha256(args.training_report)
    report, bundle_hash, pipelines, _ = load_training_artifacts(
        args.training_report, args.models_dir, sha256(args.data), 5625, 1407
    )
    if sha256(args.training_report) != report_hash:
        raise ValueError("Training report changed while it was being read.")
    results = {
        "training_artifacts": {
            "training_report": args.training_report.name, "training_report_sha256": report_hash,
            "model_bundle": report["model_bundle"], "model_bundle_sha256": bundle_hash,
            "dataset_sha256": report["dataset_sha256"],
        },
        "logistic_regression": logistic_interpretation(pipelines["logistic_regression"]),
        "decision_tree": tree_interpretation(pipelines["decision_tree"]),
        "interpretation_notes": [
            "Coefficients and rules describe predictive associations. Intervention effectiveness requires intervention data.",
            "Numerical scaling is fitted after median imputation; tenure and both charge features may be correlated.",
            "Categorical contrasts replace one fitted category with another within the same feature, holding other inputs constant.",
            "Tree numeric splits use original units after median imputation. Categorical split conditions refer to encoded category membership.",
            "Leaf probabilities are training-leaf churn frequencies. Impurity importance has no direction and may favor features with more possible splits.",
        ],
    }
    path = write_interpretation(results, args.results_dir, args.figures_dir)
    for label in ("highest_risk_leaf", "lowest_risk_leaf"):
        leaf = results["decision_tree"][label]
        print(f"{label.replace('_', ' ').title()} (node {leaf['node_id']}, "
              f"{leaf['training_samples']} training records, {leaf['estimated_churn_probability']:.2%} churn)")
        for condition in leaf["path"]:
            print("  " + condition.replace("≤", "<=").replace("≠", "!="))
    print(f"Saved interpretation to {path} and figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
