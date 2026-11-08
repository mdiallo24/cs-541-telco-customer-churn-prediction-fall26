# Telco Customer Churn Prediction

**CS 541 — Artificial Intelligence | Stevens Institute of Technology | Fall 2026**

**Team:** Mamadou Diallo and Joshua Welt

**Professor:** Zining Zhu

This project uses supervised learning to predict which telecommunications customers are likely to leave their service provider. It treats churn prediction as a binary classification problem: `Churn = Yes` indicates a customer who left, and `Churn = No` indicates a customer who stayed.

We will compare two models:

- **Logistic Regression:** the primary, interpretable baseline for understanding how customer characteristics relate to churn.
- **Decision Tree:** a comparison model that can capture nonlinear relationships and interactions between features.

The goal is to compare predictive performance and explain which customer characteristics are associated with churn, providing insights that could inform customer retention efforts.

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

Because the labels are imbalanced, evaluation will include precision, recall, F1 score, ROC-AUC, and confusion matrices alongside accuracy. The customer identifier will be excluded from model inputs.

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
3. Build scikit-learn pipelines that impute missing values and encode categorical features. Scale numeric inputs for Logistic Regression where appropriate. Fit all learned preprocessing only on training data.
4. Train both classifiers using the same split. Tune parameters with stratified cross-validation within the training set, keeping the test set reserved for final evaluation.
5. Compare accuracy, precision, recall, F1 score, ROC-AUC, confusion matrices, and ROC curves, treating churn as the positive class. Include a majority-class baseline for context.
6. Interpret Logistic Regression coefficients and Decision Tree feature importance, documenting model limitations and the tradeoff between missed churners and false alarms.

## AI-assistance declaration

We have used AI-Codex to help understand some machine-learning concepts, assist in proofreading the codes and rewrite some of our analysis. The submitted implementation was fully reviewed, ran, and validated by Mamadou and Joshua.