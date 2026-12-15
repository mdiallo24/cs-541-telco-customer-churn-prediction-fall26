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

Data preparation, model training, held-out evaluation, and model interpretation are implemented. The evaluation command writes metrics and figures for the reserved partition. The interpretation command describes the fitted models using their saved training artifacts. [Held-out results](reports/results/evaluation.json) · [Model interpretation](reports/results/interpretation.json)

The saved cross-validation report was regenerated on the cleaned 5,625-row training partition using mean Recall@20%. The referenced fitted bundle is generated locally and ignored by Git. Run the training command to generate a bundle in a fresh checkout. [Saved cross-validation report](reports/results/training_cv.json)

Training uses the shared outreach scorer to select hyperparameters by mean Recall@20%. The held-out comparison uses the same scorer. [Outreach scorer](src/outreach.py)

## How to run the project

Run these commands from the repository folder that contains `README.md` and `requirements.txt`. Use Python 3.11.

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

Expect `(7032, 21)` after cleaning, with 5,163 `No` labels, 1,869 `Yes` labels, and zero missing `TotalCharges` values.

### 3. Run the exploratory notebook

Before running all cells, you can verify the selected kernel by running this in a notebook cell:

```python
import sys
print(sys.executable)
```

The path should point inside the project's `.venv`. In the browser, choose **Run → Run All Cells**. In VS Code, click **Run All** in the notebook toolbar.

You should see the raw and cleaned data audit, a training-set churn chart, and the stratified split of **5,625 training records** (1,495 churners) and **1,407 held-out records** (374 churners). The last cell checks preprocessing for logistic regression and the decision tree.

### 4. Train and tune both models

With `.venv` active, run from the project root:

```bash
python -m src.train
```

Both models use the same five stratified folds, with preprocessing fitted on each fold's training rows. The search maximizes **mean Recall@20%**. For each validation fold, it ranks customers by churn probability, breaks probability ties with seed 42 using only row positions, and measures the share of actual churners found among the top 20% of customers, rounding the contact count down. If candidates tie exactly on mean recall, GridSearchCV selects the first one in its candidate order. F1 at the default classification rule and ROC-AUC are reported as secondary metrics for every candidate.

Logistic regression searches `C` values of 0.01, 0.1, 1, 10, 100, and 1,000. The decision tree searches maximum depths of 2, 3, 4, and 5 and minimum leaf sizes of 25, 50, and 100.

After hyperparameter selection, the training command uses out-of-fold probabilities to pick a threshold that maximizes recall under a separate **20% false-positive rate cap**. That cap limits the share of non-churners flagged. The fixed outreach budget limits the share of all customers contacted. Threshold analysis happens after selection, and tied probabilities can leave a model below the false-positive cap. The evaluation command applies the saved thresholds as-is and reports the actual held-out false-positive rates.

The command refits both selected pipelines on the full training partition and saves:

- `models/churn_training_<run-id>.joblib` with both fitted pipelines and their exact thresholds.
- `reports/results/training_cv.json` with the bundle name, raw CSV fingerprint, cleaning policy, dataset and split sizes, software versions, the mean and standard deviation of all three CV metrics for each candidate, and secondary out-of-fold threshold metrics.

Run the command again to regenerate the models. Each run writes a new bundle, and the report points to the latest completed run.

### 5. Run the tests

Stop Jupyter with `Ctrl+C`, or open a second terminal in the repository folder and activate `.venv` there. Then run:

```bash
python -m pytest -q
```

### 6. Reproduce the held-out evaluation

After the tests pass, run this command from the project root with `.venv` active and the fitted bundle referenced by the training report available under `models/`.

```bash
python -m src.evaluate
```

Use a trusted local model bundle and the Python and package versions recorded by training. The evaluator checks the raw CSV hash, cleaning policy, split and partition sizes, and the report against the embedded bundle metadata and fitted model settings. The tracked reference run used Python 3.11.9, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, and joblib 1.6.0. A fresh checkout needs a local bundle from the training step because model binaries are ignored by Git.

The primary comparison uses 281 contacts among 1,407 customers, with seed 42 to resolve boundary ties. The default classification results and frozen-threshold results appear in separate sections. Confusion matrices use actual classes as rows and predicted classes as columns, ordered stay then churn. Calibration uses ten equal-width bins over 0–1. Bins include the lower edge and exclude the upper edge, with 1.0 included in the last bin. Only populated bins are reported, with their counts. Brier scores and reliability diagrams apply to the two fitted models.

The command writes `reports/results/evaluation.json` and five pairs of 300 dpi PNG and vector PDF figures under `reports/figures/`.

### 7. Reproduce the model interpretation

From the project root, use the same environment and trusted fitted bundle as for evaluation.

```bash
python -m src.interpret
```

The command checks the training report, bundle, and raw CSV fingerprint. It reads the fitted coefficients, preprocessing parameters, and tree structure without accessing held-out outcomes. It writes `reports/results/interpretation.json` and four pairs of 300 dpi PNG and vector PDF figures under `reports/figures/`. The complete tree figure is sized for zooming or large-format viewing. The terminal also prints the highest- and lowest-risk leaf paths.

Logistic regression coefficients for numeric features use the standard deviations fitted after median imputation. The results include odds ratios for defined changes in months or dollars. The encoder retains every fitted category, so category comparisons subtract the coefficient of a named alternative within the same feature while holding other model inputs constant. The coefficient chart describes the transformed model. Correlation among tenure, monthly charges, and total charges limits what individual coefficients can tell us, and the chart provides no statistical significance tests.

The tree uses unscaled numeric inputs after median imputation, with tenure measured in months and charges in dollars. Its leaf probabilities are churn frequencies among the **training** customers in each leaf. The separate held-out evaluation reports performance on independently reserved records. Impurity-based importance aggregates the contributions of all encoded categories within each original feature. It gives no direction of association and can favor features with more possible splits.

Both models describe **predictive associations**. Establishing causes or estimating the chance that outreach will retain a customer requires intervention data, such as a randomized outreach trial. The predicted probability of churn answers a different question from the probability that an offer would work.

## Dataset

Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

The local CSV contains **7,043 customer records and 21 columns**, including the customer identifier and target. Features cover customer demographics, subscribed services, account tenure, contract and payment details, and monthly and total charges.

If the bundled CSV is missing, download the Kaggle archive, extract `WA_Fn-UseC_-Telco-Customer-Churn.csv`, and save it at this location:

```text
data/raw/telco-customer-churn.csv
```

| Stage | Customers | Columns | Non-churners | Churners | Missing `TotalCharges` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw CSV | 7,043 | 21 | 5,174 | 1,869 | 11 |
| Cleaned dataset | 7,032 | 21 | 5,163 | 1,869 | 0 |

The raw CSV has zero duplicate rows or customer IDs. All 11 customers with blank `TotalCharges` (about 0.156% of raw records) have zero months of tenure. The loader validates every record, rejects malformed numeric values, and then excludes those with blank `TotalCharges` before partitioning. Exclusion avoids assigning an accumulated charge based on the median or assuming the actual charge was zero. This systematically excludes a small group of new customers, which limits what the analysis can say about that group. Other missing features still use the existing pipeline imputation, and service categories such as `No internet service` and `No phone service` are preserved.

An always-stay majority-class baseline has **73.42% accuracy and 0% churn recall** across the cleaned dataset. The customer identifier will be excluded from model inputs.

## Held-out evaluation baselines

The evaluator uses three baseline strategies on the reserved partition. [Baseline functions](src/baselines.py)

- **Majority class.** Predict no churn for every customer and return a positive-class score of zero. This reproduces the proposal's always-stay rule for traditional classification metrics.
- **Random outreach.** Give all customers the same score so the shared seeded tie order selects customers uniformly without replacement. This is the no-information outreach benchmark. Report the realized results for the seeded selection separately from the theoretical averages, which use the actual contacted fraction after rounding down.
- **Contract rule.** Give customers on a month-to-month contract priority over all others using the `Contract` feature before one-hot encoding. These binary scores represent outreach priority. Missing contracts receive the same priority as other non-month-to-month contracts. When slots remain after selecting all month-to-month customers, the shared tie order fills them from the remaining customers. This provides a comparison with a simple non-ML retention strategy.

Both outreach baselines use the same 20% budget and seed 42 defaults as the trained classifiers. Use the shared `outreach_metrics()` function for realized results. Undefined ratios are reported as zero.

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
│   ├── outreach.py                    # Shared fixed-budget ranking and scoring
│   ├── baselines.py                   # Classification and outreach benchmarks
│   ├── evaluate.py                    # Validate artifacts and score the held-out set
│   ├── evaluation_figures.py           # Render evaluation figures
│   ├── interpret.py                   # Read fitted coefficients and tree structure
│   ├── interpretation_figures.py      # Render interpretation figures
│   └── predict.py                     # Planned customer scoring
├── models/                            # Saved model bundles
├── reports/
│   ├── figures/                       # Evaluation and interpretation figures in PNG and PDF
│   └── results/                       # Training, held-out evaluation, and interpretation JSON
├── tests/                             # Data, training, scoring, evaluation, and interpretation tests
├── requirements.txt
└── README.md
```

## Related churn studies

- **Neslin et al. (2006)** compared churn models using submissions from researchers and practitioners on wireless-carrier data with two validation datasets. Their study motivates evaluating both classifiers on the same held-out customers. [*Journal of Marketing Research*](https://doi.org/10.1509/jmkr.43.2.204)
- **Verbeke et al. (2012)** benchmarked churn models across 11 telecom datasets using statistical and profit-based measures. Their study motivates evaluating which customers each model would prioritize under limited outreach capacity. [*European Journal of Operational Research*](https://doi.org/10.1016/j.ejor.2011.09.031)

The final report and presentation will compare those studies' data and evaluation methods with our single-dataset experiment, which compares regularized logistic regression and a shallow decision tree at a fixed outreach budget.

## Proposal feedback and Week 3 follow-up

**Proposal slides and write-up grade** · 9/10

**Feedback from Professor Zining Zhu** · November 13, 2026 at 4:31 p.m.

> The proposal defines a clear applied problem, identifies retention teams as stakeholders, and describes a reproducible model comparison. The slides and proposal explicitly supply a solution and standard predictive metrics. Existing approaches are mostly textbook descriptions though.
>
> **Recommendations to improve this project:**
>
> - Add related churn studies and choose a practical operating point, such as recall at an outreach budget.
> - Report calibration or cost tradeoffs and distinguish feature associations from causes or effective interventions.

### Planned follow-up

- **Existing approaches.** Cite the studies above in the final report's related-work section and on the presentation's existing-approaches slide.
- **Primary operating point.** Fix the proposed 20% outreach budget before scoring the held-out set. For each model, rank customers by predicted churn probability and take the top 281 of 1,407 held-out customers, rounding down to stay within budget. Break ties using the same fixed-seed ordering of customer rows for both models, without using outcome labels.
- **Outreach metrics.** Report **recall at 20%** (churners found divided by all actual churners), **precision at 20%** (churners found divided by customers selected), and the number of actual churners found. Include these in the evaluation section and slides. For the secondary comparison, use the thresholds selected under the 20% cap on false alerts among non-churners in out-of-fold training predictions. Report the actual held-out false-alert rates and contact counts at those thresholds.
- **Probability calibration.** On the same held-out records, plot observed churn rates against mean predicted probabilities and report the Brier score for each model. Include the plot and scores in the evaluation section and summarize them on the evaluation slide.
- **Optional cost sensitivity.** If included in the final report, label outreach cost, the assumed share of contacted churners who would stay because of the offer, and the value per retained customer as hypothetical inputs. Show how the estimated net value varies as those assumptions change.
- **Interpretation.** In the report's model interpretation section and on the pipeline slide, describe coefficients and tree splits as predictive associations. Estimating the effect of a retention offer requires intervention data, such as a randomized outreach trial.

## Modeling and evaluation workflow

1. Validate column names, customer IDs, data types, duplicates, and missing values. Reject malformed numeric values, then exclude records with blank `TotalCharges` before splitting.
2. Encode `Churn` as `No = 0` and `Yes = 1`, exclude `customerID`, and create a reproducible, stratified 80/20 train/test split using seed 42.
3. Use `build_preprocessor` to create an unfitted transformer for each model pipeline. It imputes numeric values using the training median, encodes categorical features, and scales numeric inputs for logistic regression. Fit all learned preprocessing inside each cross-validation training fold.
4. Use the same stratified five-fold cross-validation splits for both models. Tune logistic regression regularization and tree depth and leaf size by mean Recall@20%. Then use out-of-fold training predictions to choose the highest-recall threshold for each selected model under the secondary 20% false-positive rate cap. Freeze both thresholds before testing.
5. Evaluate once on the same held-out test set. Report accuracy, churn precision and recall, F1 score, ROC-AUC, confusion matrices, and ROC curves. Compare the models with the majority-class baseline on classification metrics and with random outreach and the contract rule at the fixed outreach budget. Report both models' actual false-alert rates and calibration on the held-out set. The false-alert rate is the share of non-churners the model flags.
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

ChatGPT & Codex helped draft the proposal, assisted with implementation and evaluation but the content was reviewed by both members, Mamadou and Joshua.
