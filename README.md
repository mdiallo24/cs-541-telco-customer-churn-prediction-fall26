# Telco Customer Churn Prediction

**CS 541 — Artificial Intelligence | Stevens Institute of Technology | Fall 2026**

**Team:** Mamadou Diallo and Joshua Welt

**Professor:** Zining Zhu

This project uses supervised learning to predict which telecommunications customers are likely to leave their service provider. It treats churn prediction as a binary classification problem: `Churn = Yes` indicates a customer who left, and `Churn = No` indicates a customer who stayed.

**Research question**

If a retention team can contact up to 20% of eligible customers, does regularized logistic regression or a shallow decision tree identify more actual churners? The 20% outreach budget is a proposed experimental assumption.

- **Regularized logistic regression** provides coefficients that can help explain how features relate to churn.
- **A shallow decision tree** can capture nonlinear relationships and interactions through readable decision rules.

Retention teams can use risk flags to prioritize outreach. Missed churners lose a chance to receive help or an offer, while false alerts consume staff time and can prompt unnecessary contact.

## Current status

Data preparation, model training, and Week 3 held-out evaluation are implemented. The evaluation saves standard classification metrics, a majority-class baseline, the fixed 20% outreach comparison, calibration results, and interpretation figures. A [report draft](reports/final_report.md) and [finished PowerPoint presentation](reports/presentation/CS_541_Telco_Customer_Churn_Final_Fixed.pptx) are available for team review. The deck uses the proposal's Stevens design and includes the saved figures, editable metric tables, and speaker notes. Final submission review remains.

On the reserved test set, logistic regression identifies **185 of 374 churners (49.47% recall)** at 281 contacts, compared with **146 (39.04%)** for the shallow tree. The comparison follows Professor Zhu's operating-point and calibration suggestions below. These are observed results on one holdout, not evidence that outreach prevents churn.

## How to run the project

Run these commands from the repository folder that contains `README.md` and `requirements.txt`. Use Python 3.11. Requirements pin the analysis dependencies, including scikit-learn 1.8.0 to match the saved training bundle.

### 1. Set up Python and install dependencies

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Setup is a one-time step. In a new terminal, return to the repository folder and run the activation command for your operating system before continuing.

#### Select the Python environment and notebook kernel

**Jupyter in your browser**

With `.venv` active, register a named kernel in the project environment and open the notebook:

```bash
python3 -m ipykernel install --sys-prefix --name cs541-telco --display-name "Python (CS 541 Telco)"
python3 -m notebook notebooks/01_exploratory_analysis.ipynb
```

Register the kernel once per environment. If Jupyter does not open automatically, use the local URL printed in the terminal. In the notebook, open **Kernel → Change Kernel** and choose **Python (CS 541 Telco)**.

**VS Code**

Open the project folder in VS Code with the Python and Jupyter extensions enabled. Open the Command Palette (`Cmd+Shift+P` on macOS or `Ctrl+Shift+P` on Windows and Linux), run **Python: Select Interpreter**, and choose the interpreter inside `.venv`.

Open `notebooks/01_exploratory_analysis.ipynb` and click **Select Kernel**. If `.venv` is missing from the first list, choose **Select Another Kernel → Python Environments**, then select the same interpreter. Its path ends in `.venv/bin/python` on macOS and Linux or `.venv\Scripts\python.exe` on Windows.

### 2. Validate the dataset

The CSV is included in the repository at `data/raw/telco-customer-churn.csv`. If you need to restore it, follow the download instructions in [Dataset](#dataset).

```bash
python -c "from src.data_loader import load_churn_data; data = load_churn_data(); print(data.shape); print(data['Churn'].value_counts())"
```

Expect `(7043, 21)`, with 5,174 `No` labels and 1,869 `Yes` labels.

### 3. Run the exploratory notebook

Before running all cells, you can verify the selected kernel by running this in a notebook cell:

```python
import sys
print(sys.executable)
```

The path should point inside the project's `.venv`. In the browser, choose **Run → Run All Cells**. In VS Code, click **Run All** in the notebook toolbar.

You should see the data audit, a training-set churn chart, and the stratified split of **5,634 training records** (1,495 churners) and **1,409 held-out records** (374 churners). The last cell checks preprocessing for logistic regression and the decision tree.

### 4. Train and tune both models

With `.venv` active, run from the project root:

```bash
python -m src.train
```

Both models use the same five stratified folds. The search chooses hyperparameters by mean churn F1 at the classifier's default decision rule. Preprocessing is fitted inside each fold. For each selected configuration, the training command uses out-of-fold probabilities to maximize churn recall subject to a **20% false-alert cap**. The cap is a shared experimental setting. Tree probabilities can tie, so the two models can end up below the cap by different amounts. The scores guide model development. Final performance will be measured on the reserved test set.

The command refits both selected pipelines on the full training partition and saves:

- `models/churn_training_<run-id>.joblib` with both fitted pipelines and their exact thresholds.
- `reports/results/training_cv.json` with the bundle name, dataset fingerprint, split settings, candidate scores, and out-of-fold threshold metrics.

Run the command again to regenerate the models. Each run writes a new bundle, and the report points to the latest completed run. Models are excluded from Git, so a fresh checkout must run training first. The checked-in training report alone does not contain fitted models.

### 5. Evaluate the frozen models

```bash
python -m src.evaluate
```

This command verifies the CSV fingerprint, split settings, scikit-learn version, and training report against the saved model bundle. It scores the same held-out rows for both models without fitting or tuning. If evaluation reports a version mismatch, install `requirements.txt` in the active environment. Only load locally trusted joblib bundles.

The primary comparison selects **281 of 1,409 customers (19.94%)** per model, rounding the 20% budget down. Ties use the ranks from `numpy.random.default_rng(42).permutation(1409)` of the fixed test-row positions, shared across models without using labels.

| Model | Contacts | Churners found | Recall at 20% | Precision at 20% | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 281 | 185 | 49.47% | 65.84% | 0.1386 |
| Decision tree | 281 | 146 | 39.04% | 51.96% | 0.1561 |
| Majority / prior baseline | 281 | 82 | 21.93% | 29.18% | 0.1950 |

The baseline always predicts stay at its classification threshold. For probability metrics it assigns the training churn prevalence to everyone. Its budgeted outreach list is one reproducible random-ranking reference from the shared tie rule.

The secondary comparison preserves the exact OOF-selected thresholds. Logistic regression flags 489 customers with a **21.55% held-out false-alert rate**, and the tree flags 421 with **19.23%**. A 20% training false-alert cap does not guarantee a 20% test rate and is separate from the 20% contact budget.

Outputs:

- `reports/results/evaluation.json`: accuracy, precision, recall, F1, ROC-AUC, confusion matrices, actual false-alert rates, outreach metrics, Brier scores, calibration bins and counts, coefficients, tree rules, and run provenance.
- `reports/results/test_predictions.csv`: the held-out source rows, customer IDs, outcomes, probabilities, frozen-threshold flags, and outreach selections for auditing.
- `reports/figures/`: outreach comparison, ROC curves, confusion matrices, calibration curves with bin support, logistic coefficients, and tree visualization.

Evaluation does not retune thresholds or fit a calibrator on test outcomes. Rebuilding artifacts from the same frozen run is reproducible computation, not a fresh independent evaluation. New model choices informed by these test results require a new holdout for an unbiased final comparison.

### 6. Generate the report and slide outline

```bash
python -m src.report
```

This writes [reports/final_report.md](reports/final_report.md) and [reports/presentation_outline.md](reports/presentation_outline.md) from the saved evaluation and matching training report. It rejects mismatched training runs. The report includes related studies, error counts, calibration, interpretation, and limitations. The presentation file contains draft slide content and figure links; it is not a rendered slide deck. Review both before submission.

The completed 16-slide deck is [CS_541_Telco_Customer_Churn_Final.pptx](reports/presentation/CS_541_Telco_Customer_Churn_Final_Fixed.pptx). It follows the attached proposal's design and includes the related-work comparison, fixed-budget outreach results, secondary threshold metrics, error counts, ROC and calibration plots, coefficient and tree interpretation, limitations, references, and AI-assistance acknowledgment. The report command regenerates the report and outline; update the PowerPoint separately if evaluation results change.

### 7. Run the tests

Stop Jupyter with `Ctrl+C`, or open a second terminal in the repository folder and activate `.venv` there. Then run:

```bash
python -m pytest -q
```

Verified on November 19, 2026 in a fresh Python 3.11 environment installed from `requirements.txt`: **30 tests passed**, dependency consistency checks passed, and a complete retraining/evaluation/report run reproduced all numerical results exactly. The regenerated per-customer predictions were byte-identical to the saved CSV.

## Dataset

Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

The local CSV contains **7,043 customer records and 21 columns**, including the customer identifier and target. Features cover customer demographics, subscribed services, account tenure, contract and payment details, and monthly and total charges.

If the bundled CSV is missing, download the Kaggle archive, extract `WA_Fn-UseC_-Telco-Customer-Churn.csv`, and save it at this location:

```text
data/raw/telco-customer-churn.csv
```

The target distribution in the local dataset is:

| Churn | Customers | Share |
| --- | ---: | ---: |
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

The CSV audit found 11 blank `TotalCharges` entries and zero duplicate rows or customer IDs. The loader converts blank numeric fields to missing values and preserves service categories such as `No internet service` and `No phone service`.

An always-stay majority-class baseline has **73.46% accuracy and 0% churn recall** on both the full dataset and held-out test set (rounded). The customer identifier is excluded from model inputs.

## Project structure

```text
.
├── data/raw/telco-customer-churn.csv     # Raw customer dataset
├── notebooks/
│   └── 01_exploratory_analysis.ipynb    # Data audit, training-set exploration, and preprocessing checks
├── src/
│   ├── data_loader.py                 # Load and validate data
│   ├── preprocessing.py               # Build feature preprocessing pipelines
│   ├── train.py                       # Train and tune both classifiers
│   ├── evaluate.py                    # Frozen-model held-out evaluation and figures
│   ├── report.py                      # Report and slide outline from saved metrics
│   └── predict.py                     # Planned customer scoring
├── models/                            # Saved model bundles
├── reports/
│   ├── figures/                       # Outreach, ROC, calibration, errors, and interpretation
│   ├── results/                       # Training/evaluation metrics and test predictions
│   ├── presentation/                  # Completed PowerPoint deck in the proposal's design
│   ├── final_report.md                # Generated report draft for team review
│   └── presentation_outline.md        # Generated slide content and figure links
├── tests/                             # Data, training, evaluation, and report validation
├── requirements.txt
└── README.md
```

## Related churn studies

- **Neslin et al. (2006)** compared churn models using submissions from researchers and practitioners on wireless-carrier data with two validation datasets. Their study motivates evaluating both classifiers on the same held-out customers. [*Journal of Marketing Research*](https://doi.org/10.1509/jmkr.43.2.204)
- **Verbeke et al. (2012)** benchmarked churn models across 11 telecom datasets using statistical and profit-based measures. Their study motivates evaluating which customers each model would prioritize under limited outreach capacity. [*European Journal of Operational Research*](https://doi.org/10.1016/j.ejor.2011.09.031)

The report draft and presentation outline compare those studies' data and evaluation methods with our single-dataset experiment, which compares regularized logistic regression and a shallow decision tree at a fixed outreach budget.

## Proposal feedback and Week 3 follow-up

**Proposal slides and write-up grade** · 9/10

**Feedback from Professor Zining Zhu** · November 13, 2026 at 4:31 p.m.

> The proposal defines a clear applied problem, identifies retention teams as stakeholders, and describes a reproducible model comparison. The slides and proposal explicitly supply a solution and standard predictive metrics. Existing approaches are mostly textbook descriptions though.
>
> **Recommendations to improve this project:**
>
> - Add related churn studies and choose a practical operating point, such as recall at an outreach budget.
> - Report calibration or cost tradeoffs and distinguish feature associations from causes or effective interventions.

### Implemented follow-up

- **Existing approaches.** The generated report and slide outline cite the studies above and compare their evaluation designs with ours.
- **Primary operating point.** The evaluation fixes the proposed 20% outreach budget and ranks customers by predicted churn probability, taking the top 281 of 1,409 held-out customers. Ties use the same fixed-seed ordering of customer rows for both models, without using outcome labels.
- **Outreach metrics.** Saved outputs include **recall at 20%** (churners found divided by all actual churners), **precision at 20%** (churners found divided by customers selected), and actual churners found. The secondary comparison uses frozen thresholds selected under the 20% cap on false alerts among non-churners in out-of-fold training predictions and reports actual held-out false-alert rates and contact counts.
- **Probability calibration.** The evaluation plots observed churn rates against mean predicted probabilities on the same held-out records and reports Brier scores. The report and slide outline include the plot and scores.
- **Optional cost sensitivity.** If included in the final report, label outreach cost, the assumed share of contacted churners who would stay because of the offer, and the value per retained customer as hypothetical inputs. Show how the estimated net value varies as those assumptions change.
- **Interpretation.** The report's model interpretation section and the slide outline describe coefficients and tree splits as predictive associations. Estimating the effect of a retention offer requires intervention data, such as a randomized outreach trial.

Calibration satisfies the professor's request for calibration or cost tradeoffs. The optional cost sensitivity analysis is not included because no intervention effects or financial inputs are observed. The report does not claim retention lift or profit.

## Modeling and evaluation workflow

1. Validate column names, customer IDs, data types, duplicates, and missing values. Convert `TotalCharges` to numeric and handle blank or invalid values explicitly.
2. Encode `Churn` as `No = 0` and `Yes = 1`, exclude `customerID`, and create a reproducible, stratified 80/20 train/test split using seed 42.
3. Use `build_preprocessor` to create an unfitted transformer for each model pipeline. It imputes numeric values using the training median, encodes categorical features, and scales numeric inputs for logistic regression. Fit all learned preprocessing inside each cross-validation training fold.
4. Use the same stratified five-fold cross-validation splits for both models. Tune the regularization strength for logistic regression and the maximum depth and minimum leaf size for the tree. Use out-of-fold training predictions to choose the highest-recall threshold for each model under the shared 20% false-alert cap. Freeze both thresholds before testing.
5. Evaluate once on the same held-out test set. Report accuracy, churn precision and recall, F1 score, ROC-AUC, confusion matrices, and ROC curves. Compare the models and the majority-class baseline, and report the actual false-alert rates for both models on the test set. The false-alert rate is the share of non-churners the model flags. Use the fixed outreach budget and tie rule above for the primary ranking comparison, and report calibration using held-out probabilities.
6. Inspect logistic regression coefficients and decision tree splits. Explain how the models trade off missed churners and false alerts, and document what the data can show about associations with churn.

## Three-week roadmap

| Week | Focus and tasks | Deliverables | Validation criteria |
| --- | --- | --- | --- |
| **01 — Prepare data** | Inspect the CSV, perform exploratory analysis, define cleaning rules, and create the split and preprocessing pipelines. | Completed exploration notebook, data loader, preprocessing module, and data quality summary. | Confirm 7,043 rows and 21 raw columns; document missing values and duplicates; exclude identifiers; verify preprocessing fits only on training data. |
| **02 — Develop models** | Implement Logistic Regression and Decision Tree training, cross-validation, parameter tuning, and threshold selection. | Reproducible training workflow, saved preprocessing/model pipelines, and cross-validation results. | Both models train on the same split; repeated runs with a fixed seed are reproducible; the test set is unused during tuning. |
| **03 — Evaluate, interpret, and report** | Evaluate both models, including recall, precision, and churners identified at the shared 20% outreach budget, plus probability calibration. Analyze errors, interpret feature associations, and add related churn studies to the final report and presentation. | Metric and outreach-budget comparisons, confusion matrices, ROC and calibration plots, interpretation figures, final report, presentation, and reproducible project artifacts. | Both models use the same held-out customers and positive-class definition. ROC-AUC uses prediction scores. Verify setup and execution in a clean environment, and check that reported metrics match saved outputs. |

### Suggested Codex prompts

**Week 01:** "Implement the data preparation stage in this repository. Inspect the actual CSV, complete the exploratory analysis notebook, and implement data loading and preprocessing. Handle blank TotalCharges values, exclude customerID, and create a reproducible stratified split. Fit preprocessing only on training data. Add meaningful data validation tests and document how to run this stage."

**Week 02:** "Implement reproducible Logistic Regression and Decision Tree training using the existing preprocessing pipelines and split. Tune parameters with stratified five-fold cross-validation. Choose flagging thresholds using out-of-fold training predictions. Save fitted pipelines and cross-validation results, add relevant tests, and update the README with verified commands."

**Week 03:** "Implement final evaluation of both trained classifiers on the held-out test set. Produce accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves, and a majority-class baseline. Apply the fixed outreach budget and tie rule above, keep the frozen false-alert thresholds for the secondary comparison, and report calibration plots and Brier scores. Save metrics and figures under reports, explain coefficients and tree splits, and document limitations. Verify reproducibility from a clean environment, update the README with verified commands, and prepare the final report and presentation from the saved results and cited churn studies. Describe feature associations and document what evidence would be needed to estimate the effect of outreach."

## AI-assistance declaration

ChatGPT & Codex helped draft the proposal but the content was reviewed by both Mamadou and Joshua. Codex also assisted with implementation, evaluation, and generation of the Week 3 report draft and presentation outline. Team review of those new materials is pending.
