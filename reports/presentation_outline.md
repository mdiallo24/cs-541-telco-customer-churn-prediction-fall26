# Telco Customer Churn Presentation Outline

Draft slide content for team review. Figures and numbers come from the saved evaluation. This file is an outline, not a rendered slide deck.

## 1. Telco customer churn prediction

CS 541 Artificial Intelligence, Fall 2026. Mamadou Diallo and Joshua Welt. Professor Zining Zhu.

Research question: Which model finds more churners when retention teams can contact 20% of customers?

## 2. Retention teams have limited outreach capacity

- False alerts consume contact effort. Missed churners lose a chance to receive an offer.
- Fixed experimental budget: 281 of 1,409 held-out customers.
- Primary outcomes: actual churners found, recall at 20%, precision at 20%.

## 3. Existing churn studies inform the comparison

Neslin et al. (2006) studied an academic and practitioner churn-model tournament with two validation databases. Their comparison motivates evaluating our two methods on identical held-out customers. Our experiment uses one public dataset and one random holdout, so it cannot assess temporal stability as their study does. [Defection Detection, *Journal of Marketing Research*, 43(2), 204–211](https://doi.org/10.1509/jmkr.43.2.204).

Verbeke et al. (2012) compared classifiers on 11 telecom datasets and introduced a profit-based criterion for choosing the fraction of customers contacted. We use a predeclared capacity of 20% and measure churners identified, without estimating profit because outreach effectiveness and costs are unavailable. Our model comparison is narrower than their benchmark. [New insights into churn prediction in the telecommunication sector, *European Journal of Operational Research*, 218(1), 211–229](https://doi.org/10.1016/j.ejor.2011.09.031).

Speaker note: The papers motivate the comparison design. Their results do not establish which model wins on our dataset or whether an offer works.

## 4. Training and evaluation use separate customers

- 7,043 records, 21 raw columns, 11 blank TotalCharges values, no duplicate IDs.
- Exclude customerID. Split 5,634 training and 1,409 test customers with stratification and seed 42.
- Impute, encode, and scale inside each training fold. Tune on the same five folds using F1.
- Freeze model configurations and OOF false-alert thresholds before test scoring.
- Interpret coefficients and splits as predictive associations. Intervention effects require randomized outreach data.

## 5. Churners identified at equal outreach capacity

| Model | Contacts | Churners found | Recall at 20% | Precision at 20% |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 281 | 185 | 49.47% | 65.84% |
| Decision tree | 281 | 146 | 39.04% | 51.96% |
| Majority baseline | 281 | 82 | 21.93% | 29.18% |

![Outreach results](figures/outreach_comparison.png)

Speaker note: At 281 contacts per model, logistic regression identified 185 of 374 churners (49.47% recall), compared with 146 (39.04%) for the decision tree. The observed difference is +39 churners and +10.43 recall percentage points for logistic regression. Tie ordering uses the same fixed-seed row permutation without labels. The tree has large tied leaves, so within-leaf ranking depends on that ordering.

## 6. Frozen thresholds produce different contact counts

| Model | Frozen threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | False-alert rate | Contacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.345274 | 76.51% | 54.40% | 71.12% | 0.6165 | 0.8411 | 21.55% | 489 |
| Decision tree | 0.542796 | 75.09% | 52.73% | 59.36% | 0.5585 | 0.7799 | 19.23% | 421 |
| Majority baseline | 0.500000 | 73.46% | 0.00% | 0.00% | 0.0000 | 0.5000 | 0.00% | 0 |

![Classification errors](figures/confusion_matrices.png)

Speaker note: This secondary view differs from the primary 281-contact budget. The 20% OOF false-alert cap does not guarantee a 20% test rate. Preserve the thresholds rather than tuning on test labels.

## 7. Ranking and probability quality on the held-out customers

![ROC comparison](figures/roc_curves.png)

| Model | Brier score (lower is better) |
| --- | ---: |
| Logistic regression | 0.1386 |
| Decision tree | 0.1561 |
| Majority baseline | 0.1950 |

![Reliability curves](figures/calibration.png)

Speaker note: Use the ROC and calibration figures on separate slides if needed for readability. Brier measures probability error, including calibration and discrimination. Sparse bins are uncertain. No test-set recalibration was performed.

## 8. Model explanations describe associations

![Fitted coefficients](figures/logistic_coefficients.png)

![Shallow tree](figures/decision_tree.png)

Speaker note: Numeric coefficients use standardized inputs. All category levels are encoded and some inputs overlap, so individual coefficients depend on the representation and regularization. Tree splits partition risk by contract, charges, and service. Changing those features does not have an established causal effect on churn.

## 9. Conclusions and limits

- At 281 contacts per model, logistic regression identified 185 of 374 churners (49.47% recall), compared with 146 (39.04%) for the decision tree. The observed difference is +39 churners and +10.43 recall percentage points for logistic regression.
- One dataset and random holdout support an observed comparison, without establishing statistical significance or temporal generalization.
- A future study needs later-customer validation and a randomized outreach trial to estimate retention effects and costs.
- Saved metrics, customer predictions, and figure sources support reproduction.

## 10. References and AI assistance

Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

Neslin et al. (2006): [Defection Detection](https://doi.org/10.1509/jmkr.43.2.204).

Verbeke et al. (2012): [New insights into churn prediction](https://doi.org/10.1016/j.ejor.2011.09.031).

Codex assisted with implementation, evaluation, and draft materials. Team review is pending.
