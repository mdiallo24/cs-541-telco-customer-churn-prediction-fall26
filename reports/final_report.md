# Telco Customer Churn Evaluation Report

CS 541 Artificial Intelligence, Stevens Institute of Technology, Fall 2026

Team: Mamadou Diallo and Joshua Welt

Professor: Zining Zhu

Status: generated analysis draft for team review

## Research question and result

Which of regularized logistic regression and a shallow decision tree identifies more actual churners when a retention team can contact at most 20% of customers?

At 281 contacts per model, logistic regression identified 185 of 374 churners (49.47% recall), compared with 146 (39.04%) for the decision tree. The observed difference is +39 churners and +10.43 recall percentage points for logistic regression. Logistic regression has the stronger observed ranking performance on this holdout. The 20% capacity is an experimental assumption, and the selected customers have not received an intervention in this study.

## Related approaches

Neslin et al. (2006) studied an academic and practitioner churn-model tournament with two validation databases. Their comparison motivates evaluating our two methods on identical held-out customers. Our experiment uses one public dataset and one random holdout, so it cannot assess temporal stability as their study does. [Defection Detection, *Journal of Marketing Research*, 43(2), 204–211](https://doi.org/10.1509/jmkr.43.2.204).

Verbeke et al. (2012) compared classifiers on 11 telecom datasets and introduced a profit-based criterion for choosing the fraction of customers contacted. We use a predeclared capacity of 20% and measure churners identified, without estimating profit because outreach effectiveness and costs are unavailable. Our model comparison is narrower than their benchmark. [New insights into churn prediction in the telecommunication sector, *European Journal of Operational Research*, 218(1), 211–229](https://doi.org/10.1016/j.ejor.2011.09.031).

## Data and reproducible pipeline

The public [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) contains 7,043 customer records and 21 raw columns. There are 1,869 churners, 11 blank TotalCharges values, and no duplicate customer IDs. The loader converts blank numeric fields to missing values. We exclude customerID and encode Churn as No=0 and Yes=1.

A stratified 80/20 split with seed 42 reserves 1,409 customers, including 374 churners and 1,035 non-churners. All model development uses the other 5,634 customers. Each cross-validation pipeline imputes numeric values using its training-fold medians, encodes categorical inputs, and standardizes numeric inputs for logistic regression. Both models use the same five stratified folds. Hyperparameters maximize mean churn F1 at the classifier's default rule.

The selected logistic model uses C=10.0. The tree uses maximum depth 2 and minimum leaf size 25. Out-of-fold training probabilities determine secondary thresholds under a 20% false-alert cap. Evaluation loads these frozen pipelines and thresholds and verifies the dataset hash, training metadata, and scikit-learn version. It never fits models or preprocessing on test rows.

## Primary comparison at the fixed outreach budget

Each method ranks the same held-out customers by predicted churn probability and selects floor(0.20 × 1,409) = 281 contacts (19.94% of the test set). Ties follow the ranks from `numpy.random.default_rng(42).permutation(1409)` applied to the fixed test-row positions. Every model uses that same ordering, without outcome labels. Recall is identified churners divided by all 374 actual churners. Precision is identified churners divided by 281 contacts.

| Model | Contacts | Churners found | Recall at 20% | Precision at 20% |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 281 | 185 | 49.47% | 65.84% |
| Decision tree | 281 | 146 | 39.04% | 51.96% |
| Majority baseline | 281 | 82 | 21.93% | 29.18% |

The baseline assigns every customer the training churn prevalence. Its primary outreach list therefore follows only the fixed tie ordering, providing one reproducible random-ranking reference. Its observed outreach recall can differ from 20% through sampling variation. At its classification threshold, this baseline always predicts stay and makes zero contacts.

![Actual churners found at equal outreach capacity](figures/outreach_comparison.png)

## Secondary comparison using frozen training thresholds

False-alert rate means false positives divided by the 1,035 actual non-churners. The training cap does not guarantee a 20% test false-alert rate. The contact counts below are separate from the fixed 281-contact primary comparison.

| Model | Frozen threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | False-alert rate | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.345274 | 76.51% | 54.40% | 71.12% | 0.6165 | 0.8411 | 21.55% | 489 |
| Decision tree | 0.542796 | 75.09% | 52.73% | 59.36% | 0.5585 | 0.7799 | 19.23% | 421 |
| Majority baseline | 0.500000 | 73.46% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.00% | 0 |

At its frozen threshold of 0.345274, logistic regression has a test false-alert rate of 21.55%, versus 19.96% in training OOF predictions. The tree's test false-alert rate is 19.23%, versus 18.53% in OOF predictions. The evaluation preserves these thresholds even when held-out rates exceed the development cap. ROC-AUC uses probabilities, independently of those thresholds.

### Error counts at frozen thresholds

| Model | True stays | False alerts | Missed churners | Found churners |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 812 | 223 | 108 | 266 |
| Decision tree | 836 | 199 | 152 | 222 |
| Majority baseline | 1035 | 0 | 374 | 0 |

At these different contact counts, logistic regression misses 108 churners and the tree misses 152. False alerts consume outreach effort, while missed churners lose an opportunity to receive an offer. These counts measure prediction errors, without establishing the offer's effectiveness.

![Confusion matrices with actual and predicted labels](figures/confusion_matrices.png)

![ROC curves from held-out probabilities](figures/roc_curves.png)

## Probability calibration

| Model | Brier score (lower is better) |
| --- | ---: |
| Logistic regression | 0.1386 |
| Decision tree | 0.1561 |
| Majority baseline | 0.1950 |

The reliability diagram compares observed churn rates with average predictions in 10 equal-width probability bins. Empty bins are omitted. The lower panel shows support counts, and `results/evaluation.json` preserves counts and coordinates. Brier score is the mean squared difference between churn probability and the binary outcome. Logistic regression has the lower overall probability error on this holdout. The prior baseline can match the overall churn rate while offering no useful ranking.

![Reliability curves and bin support counts](figures/calibration.png)

We evaluate the existing probabilities as fitted on training data. We do not fit a calibrator or select binning to improve test results. A future calibration model would require training-only validation or a new independent evaluation partition.

## Predictive associations and tree rules

### Logistic regression

| Transformed feature | Fitted coefficient |
| --- | ---: |
| `numeric__MonthlyCharges` | -2.0227 |
| `categorical__InternetService_Fiber optic` | +1.3279 |
| `numeric__tenure` | -1.2827 |
| `categorical__InternetService_DSL` | -1.1429 |
| `categorical__Contract_Two year` | -0.8173 |
| `categorical__InternetService_No` | -0.5893 |
| `categorical__OnlineSecurity_No internet service` | -0.5893 |
| `categorical__OnlineBackup_No internet service` | -0.5893 |

![Largest coefficients by absolute magnitude](figures/logistic_coefficients.png)

Positive coefficients raise the fitted churn log-odds conditional on the encoded inputs, and negative coefficients lower them. Numeric coefficients refer to one training-standard-deviation change. The encoder keeps every category, and several service indicators are redundant or correlated. Individual dummy coefficients therefore are not contrasts against an omitted reference group, and their magnitudes depend on regularization and the feature representation. The monthly-charge coefficient, for example, must be read jointly with service and total-charge variables. It does not estimate the effect of lowering a bill.

### Decision tree

```text
|--- categorical__Contract_Month-to-month <= 0.5000
|   |--- numeric__MonthlyCharges <= 93.6750
|   |   |--- class: 0
|   |--- numeric__MonthlyCharges >  93.6750
|   |   |--- class: 0
|--- categorical__Contract_Month-to-month >  0.5000
|   |--- categorical__InternetService_Fiber optic <= 0.5000
|   |   |--- class: 0
|   |--- categorical__InternetService_Fiber optic >  0.5000
|   |   |--- class: 1
```

![Training-fitted shallow decision tree](figures/decision_tree.png)

The tree divides customers using contract type, monthly charges, and fiber-optic service. Leaf probabilities are training-set churn proportions; the class labels above use the estimator's default decision rule. The secondary evaluation applies its separately frozen threshold. These are readable predictive partitions. They do not estimate the effect of switching contracts or services.

## Limitations and intervention evidence

These are results from one stratified random split of one public dataset. The observed difference does not establish statistical significance or performance at a different provider or future time. Customer histories and deployment-time feature availability need a temporal audit before operational use.

Hyperparameters optimize cross-validation F1 at the default classifier rule, whereas the primary test comparison uses outreach ranking. Out-of-fold threshold scores follow hyperparameter selection on the same training partition, so those development scores are not a nested-CV estimate. We froze those choices before test scoring and made no calibration or threshold adjustments from test outcomes.

Tree leaves assign identical probabilities to many customers. The fixed tie ordering makes contact counts comparable, but different label-blind orderings could change the tree's recall. The selected ordering was fixed before examining outcomes. Calibration bins, especially sparse bins, are noisy. The Brier score measures overall probability error and reflects both calibration and discrimination.

Coefficients and tree splits describe predictive associations in the observed data. They do not show that changing a contract, charge, or service would prevent churn. Estimating the effect of an offer requires intervention data, such as a randomized outreach trial with an untreated control, a fixed follow-up window, and measured offer costs and retention outcomes. High churn risk alone does not identify the customers most likely to benefit from contact.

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
