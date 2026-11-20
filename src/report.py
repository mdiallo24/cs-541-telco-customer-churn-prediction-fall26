"""Build the report and slide outline from saved evaluation results."""

import argparse
import hashlib
import json
from pathlib import Path

from src.evaluate import DISPLAY_NAMES
from src.train import PROJECT_ROOT

RELATED_WORK = """Neslin et al. (2006) studied an academic and practitioner churn-model tournament with two validation databases. Their comparison motivates evaluating our two methods on identical held-out customers. Our experiment uses one public dataset and one random holdout, so it cannot assess temporal stability as their study does. [Defection Detection, *Journal of Marketing Research*, 43(2), 204–211](https://doi.org/10.1509/jmkr.43.2.204).

Verbeke et al. (2012) compared classifiers on 11 telecom datasets and introduced a profit-based criterion for choosing the fraction of customers contacted. We use a predeclared capacity of 20% and measure churners identified, without estimating profit because outreach effectiveness and costs are unavailable. Our model comparison is narrower than their benchmark. [New insights into churn prediction in the telecommunication sector, *European Journal of Operational Research*, 218(1), 211–229](https://doi.org/10.1016/j.ejor.2011.09.031)."""

LIMITATIONS = """These are results from one stratified random split of one public dataset. The observed difference does not establish statistical significance or performance at a different provider or future time. Customer histories and deployment-time feature availability need a temporal audit before operational use.

Hyperparameters optimize cross-validation F1 at the default classifier rule, whereas the primary test comparison uses outreach ranking. Out-of-fold threshold scores follow hyperparameter selection on the same training partition, so those development scores are not a nested-CV estimate. We froze those choices before test scoring and made no calibration or threshold adjustments from test outcomes.

Tree leaves assign identical probabilities to many customers. The fixed tie ordering makes contact counts comparable, but different label-blind orderings could change the tree's recall. The selected ordering was fixed before examining outcomes. Calibration bins, especially sparse bins, are noisy. The Brier score measures overall probability error and reflects both calibration and discrimination.

Coefficients and tree splits describe predictive associations in the observed data. They do not show that changing a contract, charge, or service would prevent churn. Estimating the effect of an offer requires intervention data, such as a randomized outreach trial with an untreated control, a fixed follow-up window, and measured offer costs and retention outcomes. High churn risk alone does not identify the customers most likely to benefit from contact."""


def metric_tables(evaluation):
    outreach = ["| Model | Contacts | Churners found | Recall at 20% | Precision at 20% |", "| --- | ---: | ---: | ---: | ---: |"]
    secondary = ["| Model | Frozen threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | False-alert rate | Contacts |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    calibration = ["| Model | Brier score (lower is better) |", "| --- | ---: |"]
    for name, result in evaluation["models"].items():
        point = result["outreach"]
        outreach.append(f"| {DISPLAY_NAMES[name]} | {point['contacts']} | {point['churners_found']} | {point['recall_at_20_percent']:.2%} | {point['precision_at_20_percent']:.2%} |")
        secondary.append(f"| {DISPLAY_NAMES[name]} | {result['threshold']:.6f} | {result['accuracy']:.2%} | {result['precision']:.2%} | {result['recall']:.2%} | {result['f1']:.4f} | {result['roc_auc']:.4f} | {result['false_alert_rate']:.2%} | {result['contact_count']} |")
        calibration.append(f"| {DISPLAY_NAMES[name]} | {result['brier_score']:.4f} |")
    return "\n".join(outreach), "\n".join(secondary), "\n".join(calibration)


def build_report(evaluation_path, training_path, output_dir):
    """Use saved numbers only, and reject a stale report/training-run pairing."""
    evaluation_path, training_path, output_dir = Path(evaluation_path), Path(training_path), Path(output_dir)
    evaluation = json.loads(evaluation_path.read_text())
    training = json.loads(training_path.read_text())
    if (evaluation["training_report_sha256"] != hashlib.sha256(training_path.read_bytes()).hexdigest()
            or evaluation["model_bundle"] != training["model_bundle"]):
        raise ValueError("Evaluation and training run differ. Rebuild evaluation for this frozen run.")
    primary, secondary, calibration = metric_tables(evaluation)
    lr, tree = (evaluation["models"][name] for name in ("logistic_regression", "decision_tree"))
    lr_point, tree_point = lr["outreach"], tree["outreach"]
    difference = lr_point["churners_found"] - tree_point["churners_found"]
    recall_difference = 100 * (lr_point["recall_at_20_percent"] - tree_point["recall_at_20_percent"])
    conclusion = (f"At {lr_point['contacts']} contacts per model, logistic regression identified "
                  f"{lr_point['churners_found']} of {evaluation['test_churners']} churners "
                  f"({lr_point['recall_at_20_percent']:.2%} recall), compared with "
                  f"{tree_point['churners_found']} ({tree_point['recall_at_20_percent']:.2%}) for the decision tree. "
                  f"The observed difference is {difference:+d} churners and {recall_difference:+.2f} recall percentage points for logistic regression.")
    ranking_summary = (
        f"{DISPLAY_NAMES['logistic_regression' if difference > 0 else 'decision_tree']} has the stronger observed ranking performance on this holdout."
        if difference else "The two models identify the same number of churners at this outreach budget."
    )
    brier_difference = lr["brier_score"] - tree["brier_score"]
    calibration_summary = (
        f"{DISPLAY_NAMES['logistic_regression' if brier_difference < 0 else 'decision_tree']} has the lower overall probability error on this holdout."
        if brier_difference else "The two models have the same Brier score on this holdout."
    )
    coefficient_rows = "\n".join(f"| `{row['feature']}` | {row['coefficient']:+.4f} |" for row in sorted(evaluation["logistic_coefficients"], key=lambda row: abs(row["coefficient"]), reverse=True)[:8])
    error_rows = []
    for name, result in evaluation["models"].items():
        ((tn, fp), (fn, tp)) = result["confusion_matrix"]
        error_rows.append(f"| {DISPLAY_NAMES[name]} | {tn} | {fp} | {fn} | {tp} |")
    tree_rules = evaluation["decision_tree_rules"]
    report = f"""# Telco Customer Churn Evaluation Report

CS 541 Artificial Intelligence, Stevens Institute of Technology, Fall 2026

Team: Mamadou Diallo and Joshua Welt

Professor: Zining Zhu

Status: generated analysis draft for team review

## Research question and result

Which of regularized logistic regression and a shallow decision tree identifies more actual churners when a retention team can contact at most 20% of customers?

{conclusion} {ranking_summary} The 20% capacity is an experimental assumption, and the selected customers have not received an intervention in this study.

## Related approaches

{RELATED_WORK}

## Data and reproducible pipeline

The public [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) contains 7,043 customer records and 21 raw columns. There are 1,869 churners, 11 blank TotalCharges values, and no duplicate customer IDs. The loader converts blank numeric fields to missing values. We exclude customerID and encode Churn as No=0 and Yes=1.

A stratified 80/20 split with seed 42 reserves 1,409 customers, including 374 churners and 1,035 non-churners. All model development uses the other 5,634 customers. Each cross-validation pipeline imputes numeric values using its training-fold medians, encodes categorical inputs, and standardizes numeric inputs for logistic regression. Both models use the same five stratified folds. Hyperparameters maximize mean churn F1 at the classifier's default rule.

The selected logistic model uses C={training['models']['logistic_regression']['selected_params']['model__C']}. The tree uses maximum depth {training['models']['decision_tree']['selected_params']['model__max_depth']} and minimum leaf size {training['models']['decision_tree']['selected_params']['model__min_samples_leaf']}. Out-of-fold training probabilities determine secondary thresholds under a 20% false-alert cap. Evaluation loads these frozen pipelines and thresholds and verifies the dataset hash, training metadata, and scikit-learn version. It never fits models or preprocessing on test rows.

## Primary comparison at the fixed outreach budget

Each method ranks the same held-out customers by predicted churn probability and selects floor(0.20 × 1,409) = 281 contacts (19.94% of the test set). Ties follow the ranks from `numpy.random.default_rng(42).permutation(1409)` applied to the fixed test-row positions. Every model uses that same ordering, without outcome labels. Recall is identified churners divided by all 374 actual churners. Precision is identified churners divided by 281 contacts.

{primary}

The baseline assigns every customer the training churn prevalence. Its primary outreach list therefore follows only the fixed tie ordering, providing one reproducible random-ranking reference. Its observed outreach recall can differ from 20% through sampling variation. At its classification threshold, this baseline always predicts stay and makes zero contacts.

![Actual churners found at equal outreach capacity](figures/outreach_comparison.png)

## Secondary comparison using frozen training thresholds

False-alert rate means false positives divided by the 1,035 actual non-churners. The training cap does not guarantee a 20% test false-alert rate. The contact counts below are separate from the fixed 281-contact primary comparison.

{secondary}

At its frozen threshold of {lr['threshold']:.6f}, logistic regression has a test false-alert rate of {lr['false_alert_rate']:.2%}, versus {training['models']['logistic_regression']['oof_false_alert_rate']:.2%} in training OOF predictions. The tree's test false-alert rate is {tree['false_alert_rate']:.2%}, versus {training['models']['decision_tree']['oof_false_alert_rate']:.2%} in OOF predictions. The evaluation preserves these thresholds even when held-out rates exceed the development cap. ROC-AUC uses probabilities, independently of those thresholds.

### Error counts at frozen thresholds

| Model | True stays | False alerts | Missed churners | Found churners |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(error_rows)}

At these different contact counts, logistic regression misses {lr['confusion_matrix'][1][0]} churners and the tree misses {tree['confusion_matrix'][1][0]}. False alerts consume outreach effort, while missed churners lose an opportunity to receive an offer. These counts measure prediction errors, without establishing the offer's effectiveness.

![Confusion matrices with actual and predicted labels](figures/confusion_matrices.png)

![ROC curves from held-out probabilities](figures/roc_curves.png)

## Probability calibration

{calibration}

The reliability diagram compares observed churn rates with average predictions in 10 equal-width probability bins. Empty bins are omitted. The lower panel shows support counts, and `results/evaluation.json` preserves counts and coordinates. Brier score is the mean squared difference between churn probability and the binary outcome. {calibration_summary} The prior baseline can match the overall churn rate while offering no useful ranking.

![Reliability curves and bin support counts](figures/calibration.png)

We evaluate the existing probabilities as fitted on training data. We do not fit a calibrator or select binning to improve test results. A future calibration model would require training-only validation or a new independent evaluation partition.

## Predictive associations and tree rules

### Logistic regression

| Transformed feature | Fitted coefficient |
| --- | ---: |
{coefficient_rows}

![Largest coefficients by absolute magnitude](figures/logistic_coefficients.png)

Positive coefficients raise the fitted churn log-odds conditional on the encoded inputs, and negative coefficients lower them. Numeric coefficients refer to one training-standard-deviation change. The encoder keeps every category, and several service indicators are redundant or correlated. Individual dummy coefficients therefore are not contrasts against an omitted reference group, and their magnitudes depend on regularization and the feature representation. The monthly-charge coefficient, for example, must be read jointly with service and total-charge variables. It does not estimate the effect of lowering a bill.

### Decision tree

```text
{tree_rules.rstrip()}
```

![Training-fitted shallow decision tree](figures/decision_tree.png)

The tree divides customers using contract type, monthly charges, and fiber-optic service. Leaf probabilities are training-set churn proportions; the class labels above use the estimator's default decision rule. The secondary evaluation applies its separately frozen threshold. These are readable predictive partitions. They do not estimate the effect of switching contracts or services.

## Limitations and intervention evidence

{LIMITATIONS}

The next substantive study would validate the frozen approach on later customers and test whether outreach changes retention. No financial return or retention lift is claimed from these prediction results.

## Professor feedback addressed

- Related work compares two published churn studies with this single-dataset experiment.
- The primary comparison fixes outreach at 281 customers and reports recall, precision, and actual churners found.
- Calibration includes Brier scores, reliability curves, and probability-bin support.
- Interpretation distinguishes feature associations from intervention effects and specifies the trial evidence needed for outreach claims.

## Reproduce and audit

From the project root after installing `requirements.txt` in Python 3.11:

```bash
python -m src.train
python -m src.evaluate
python -m src.report
python -m pytest -q
```

Training creates a new run and model bundle. To rebuild artifacts for the current frozen run, start at evaluation. Rebuilding the same saved predictions and figures does not create a fresh independent test sample. Further model choices informed by these test results need a new holdout for an unbiased final comparison.

Audit files: [evaluation metrics](results/evaluation.json), [per-customer test predictions](results/test_predictions.csv), and [training cross-validation results](results/training_cv.json). The evaluation records the exact model bundle and dataset fingerprint. Model files are local trusted joblib artifacts and are excluded from Git; a fresh checkout starts with training.

## AI assistance declaration

Codex assisted with implementation, evaluation, and generation of this report and slide outline. Mamadou and Joshua should review the analysis and adapt the submission wording before submitting it.
"""
    outline = f"""# Telco Customer Churn Presentation Outline

Draft slide content for team review. Figures and numbers come from the saved evaluation. This file is an outline, not a rendered slide deck.

## 1. Telco customer churn prediction

CS 541 Artificial Intelligence, Fall 2026. Mamadou Diallo and Joshua Welt. Professor Zining Zhu.

Research question: Which model finds more churners when retention teams can contact 20% of customers?

## 2. Retention teams have limited outreach capacity

- False alerts consume contact effort. Missed churners lose a chance to receive an offer.
- Fixed experimental budget: 281 of 1,409 held-out customers.
- Primary outcomes: actual churners found, recall at 20%, precision at 20%.

## 3. Existing churn studies inform the comparison

{RELATED_WORK}

Speaker note: The papers motivate the comparison design. Their results do not establish which model wins on our dataset or whether an offer works.

## 4. Training and evaluation use separate customers

- 7,043 records, 21 raw columns, 11 blank TotalCharges values, no duplicate IDs.
- Exclude customerID. Split 5,634 training and 1,409 test customers with stratification and seed 42.
- Impute, encode, and scale inside each training fold. Tune on the same five folds using F1.
- Freeze model configurations and OOF false-alert thresholds before test scoring.
- Interpret coefficients and splits as predictive associations. Intervention effects require randomized outreach data.

## 5. Churners identified at equal outreach capacity

{primary}

![Outreach results](figures/outreach_comparison.png)

Speaker note: {conclusion} Tie ordering uses the same fixed-seed row permutation without labels. The tree has large tied leaves, so within-leaf ranking depends on that ordering.

## 6. Frozen thresholds produce different contact counts

{secondary}

![Classification errors](figures/confusion_matrices.png)

Speaker note: This secondary view differs from the primary 281-contact budget. The 20% OOF false-alert cap does not guarantee a 20% test rate. Preserve the thresholds rather than tuning on test labels.

## 7. Ranking and probability quality on the held-out customers

![ROC comparison](figures/roc_curves.png)

{calibration}

![Reliability curves](figures/calibration.png)

Speaker note: Use the ROC and calibration figures on separate slides if needed for readability. Brier measures probability error, including calibration and discrimination. Sparse bins are uncertain. No test-set recalibration was performed.

## 8. Model explanations describe associations

![Fitted coefficients](figures/logistic_coefficients.png)

![Shallow tree](figures/decision_tree.png)

Speaker note: Numeric coefficients use standardized inputs. All category levels are encoded and some inputs overlap, so individual coefficients depend on the representation and regularization. Tree splits partition risk by contract, charges, and service. Changing those features does not have an established causal effect on churn.

## 9. Conclusions and limits

- {conclusion}
- One dataset and random holdout support an observed comparison, without establishing statistical significance or temporal generalization.
- A future study needs later-customer validation and a randomized outreach trial to estimate retention effects and costs.
- Saved metrics, customer predictions, and figure sources support reproduction.

## 10. References and AI assistance

Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Neslin et al. (2006): [Defection Detection](https://doi.org/10.1509/jmkr.43.2.204).

Verbeke et al. (2012): [New insights into churn prediction](https://doi.org/10.1016/j.ejor.2011.09.031).

Codex assisted with implementation, evaluation, and draft materials. Team review is pending.
"""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "final_report.md").write_text(report)
    (output_dir / "presentation_outline.md").write_text(outline)
    return output_dir / "final_report.md", output_dir / "presentation_outline.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=PROJECT_ROOT / "reports/results/evaluation.json")
    parser.add_argument("--training-report", type=Path, default=PROJECT_ROOT / "reports/results/training_cv.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    for path in build_report(args.evaluation, args.training_report, args.output_dir):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
