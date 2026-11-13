# Telco Customer Churn Prediction

**CS 541 — Artificial Intelligence | Stevens Institute of Technology | Fall 2026**

**Team:** Mamadou Diallo and Joshua Welt

**Professor:** Zining Zhu

This project uses supervised learning to predict which telecommunications customers are likely to leave their service provider. It treats churn prediction as a binary classification problem: `Churn = Yes` indicates a customer who left, and `Churn = No` indicates a customer who stayed.

**Research question**

Can regularized logistic regression identify enough at-risk customers to support targeted retention outreach, or does a shallow decision tree catch more churners at a similar false-alert rate?

- **Regularized logistic regression** provides coefficients that can help explain how features relate to churn.
- **A shallow decision tree** can capture nonlinear relationships and interactions through readable decision rules.

Retention teams can use risk flags to prioritize outreach. Missed churners lose a chance to receive help or an offer, while false alerts consume staff time and can prompt unnecessary contact.

## Current status

The repository contains the raw dataset, an exploratory analysis notebook outline, and source module placeholders. Data preprocessing, model training, evaluation, prediction, and automated tests are planned work. The commands below set up the environment, verify the dataset, and open the notebook; there is no working training or prediction command yet.

## Dataset

Source: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

The local CSV contains **7,043 customer records and 21 columns**, including the customer identifier and target. Features cover customer demographics, subscribed services, account tenure, contract and payment details, and monthly and total charges.

Expected file location:

```text
data/raw/telco-customer-churn.csv
```

The target distribution in the local dataset is:

| Churn | Customers | Share |
| --- | ---: | ---: |
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

An always-stay majority-class baseline has **73.46% accuracy and 0% churn recall** on the full dataset. We will also evaluate it on the held-out test set. The customer identifier will be excluded from model inputs.

## Project structure

```text
.
├── data/raw/telco-customer-churn.csv     # Raw customer dataset
├── notebooks/
│   └── 01_exploratory_analysis.ipynb    # Starter outline for data exploration
├── src/                               # Planned implementations
│   ├── data_loader.py                 # Load and validate data
│   ├── preprocessing.py               # Build feature preprocessing pipelines
│   ├── train.py                       # Train and tune both classifiers
│   ├── evaluate.py                    # Compare held-out performance
│   └── predict.py                     # Score customer records
├── models/                            # Intended destination for saved models
├── reports/
│   ├── figures/                       # Intended destination for plots
│   └── results/                       # Intended destination for metrics
├── tests/                             # Intended destination for automated tests
├── requirements.txt
└── README.md
```

## Setup and how to run

Run these commands from the project root. Use Python 3.11 to match the environment used for the initial dataset check.

### 1. Create and activate a virtual environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements include pandas, NumPy, scikit-learn, Matplotlib, Jupyter Notebook, and pytest. A dedicated virtual environment keeps project dependencies separate from other Python applications.

### 3. Check the dataset location

The CSV is already present in this working copy. If it is missing from a fresh checkout, download the dataset from the Kaggle link above, extract `WA_Fn-UseC_-Telco-Customer-Churn.csv`, and save it as `data/raw/telco-customer-churn.csv`.

Run this check from the project root on macOS or Linux, or run the Python code inside the block in a notebook or Python session on Windows:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

csv_path = Path("data/raw/telco-customer-churn.csv")
df = pd.read_csv(csv_path)
print(f"Loaded {len(df):,} rows and {df.shape[1]} columns from {csv_path}")
print(df["Churn"].value_counts())
PY
```

Expected output:

```text
Loaded 7,043 rows and 21 columns from data/raw/telco-customer-churn.csv
Churn
No     5174
Yes    1869
Name: count, dtype: int64
```

The final label and dtype formatting may vary by pandas version; the dimensions and counts should match.

### 4. Open the exploratory analysis notebook

```bash
python -m notebook notebooks/01_exploratory_analysis.ipynb
```

Select the virtual environment's Python kernel. The notebook currently contains an outline and a data-loading TODO. Start by adding this code to its loading cell:

```python
from pathlib import Path
import pandas as pd

project_root = Path.cwd()
if not (project_root / "data").is_dir():
    project_root = project_root.parent

df = pd.read_csv(project_root / "data/raw/telco-customer-churn.csv")
df.head()
```

Continue with data quality checks, label balance, and comparisons of candidate predictors. Model execution instructions will be added when the source modules are implemented.

## Planned modeling and evaluation workflow

1. Validate column names, customer IDs, data types, duplicates, and missing values. Convert `TotalCharges` to numeric and handle blank or invalid values explicitly.
2. Encode `Churn` as `No = 0` and `Yes = 1`, exclude `customerID`, and create a reproducible, stratified train/test split using a fixed random seed.
3. Build scikit-learn pipelines that impute missing values and one-hot encode categorical features. Scale numeric inputs for logistic regression. Fit all learned preprocessing inside each cross-validation training fold.
4. Use the same stratified five-fold cross-validation splits for both models. Tune the regularization strength for logistic regression and the maximum depth and minimum leaf size for the tree. Use out-of-fold predictions from the training set to choose thresholds with comparable false-alert rates, then freeze both thresholds before testing.
5. Evaluate once on the same held-out test set. Report accuracy, churn precision and recall, F1 score, ROC-AUC, confusion matrices, and ROC curves. Compare the models and the majority-class baseline, and report the actual false-alert rates for both models on the test set. The false-alert rate is the share of non-churners the model flags.
6. Inspect logistic regression coefficients and decision tree splits. Explain how the models trade off missed churners and false alerts, and document what the data can show about associations with churn.

## Three-week roadmap

| Week | Focus and tasks | Deliverables | Validation criteria |
| --- | --- | --- | --- |
| **01 — Prepare data** | Inspect the CSV, perform exploratory analysis, define cleaning rules, and create the split and preprocessing pipelines. | Completed exploration notebook, data loader, preprocessing module, and data quality summary. | Confirm 7,043 rows and 21 raw columns; document missing values and duplicates; exclude identifiers; verify preprocessing fits only on training data. |
| **02 — Develop models** | Implement Logistic Regression and Decision Tree training, cross-validation, parameter tuning, and threshold selection. | Reproducible training workflow, saved preprocessing/model pipelines, and cross-validation results. | Both models train on the same split; repeated runs with a fixed seed are reproducible; the test set is unused during tuning. |
| **03 — Evaluate, interpret, and report** | Evaluate both models, analyze errors, and interpret key predictors. Complete the report and presentation, document limitations, and verify reproducibility instructions. | Metric comparison, confusion matrices, ROC curves, interpretation figures, final report, presentation, and reproducible project artifacts. | Both models use the same held-out customers and positive-class definition. ROC-AUC uses prediction scores. Verify setup and execution in a clean environment, and check that reported metrics match saved outputs. |

### Suggested Codex prompts

**Week 01:** "Implement the data preparation stage in this repository. Inspect the actual CSV, complete the exploratory analysis notebook, and implement data loading and preprocessing. Handle blank TotalCharges values, exclude customerID, and create a reproducible stratified split. Fit preprocessing only on training data. Add meaningful data validation tests and document how to run this stage."

**Week 02:** "Implement reproducible Logistic Regression and Decision Tree training using the existing preprocessing pipelines and split. Tune parameters with stratified five-fold cross-validation. Choose flagging thresholds using out-of-fold training predictions. Save fitted pipelines and cross-validation results, add relevant tests, and update the README with verified commands."

**Week 03:** "Implement final evaluation of both trained classifiers on the held-out test set. Produce accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves, and a majority-class baseline. Save metrics and figures under reports, explain coefficients and tree splits, and document limitations. Verify reproducibility from a clean environment, update the README with verified commands, and prepare the final report and presentation from the saved results."

## AI-assistance declaration

ChatGPT & Codex helped draft the proposal but the content was reviewed by both Mamadou and Joshua.
