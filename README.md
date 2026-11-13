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

Week 1 data preparation is implemented. The repository includes the raw dataset, a validated loader, a reproducible stratified split, model-specific preprocessing, and a runnable exploratory analysis notebook. Model training, evaluation, and prediction are planned for Weeks 2 and 3.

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

Expect `(7043, 21)`, with 5,174 `No` labels and 1,869 `Yes` labels.

### 3. Run the exploratory notebook

Before running all cells, you can verify the selected kernel by running this in a notebook cell:

```python
import sys
print(sys.executable)
```

The path should point inside the project's `.venv`. In the browser, choose **Run → Run All Cells**. In VS Code, click **Run All** in the notebook toolbar.

You should see the data audit, a training-set churn chart, and the stratified split of **5,634 training records** (1,495 churners) and **1,409 held-out records** (374 churners). The last cell checks preprocessing for logistic regression and the decision tree. This is the current runnable workflow. Model training and evaluation are planned for later stages.

### 4. Run the tests

Stop Jupyter with `Ctrl+C`, or open a second terminal in the repository folder and activate `.venv` there. Then run:

```bash
python -m pytest -q
```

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

An always-stay majority-class baseline has **73.46% accuracy and 0% churn recall** on the full dataset. We will also evaluate it on the held-out test set. The customer identifier will be excluded from model inputs.

## Project structure

```text
.
├── data/raw/telco-customer-churn.csv     # Raw customer dataset
├── notebooks/
│   └── 01_exploratory_analysis.ipynb    # Data audit, training-set exploration, and preprocessing checks
├── src/
│   ├── data_loader.py                 # Load and validate data
│   ├── preprocessing.py               # Build feature preprocessing pipelines
│   ├── train.py                       # Planned model training
│   ├── evaluate.py                    # Planned held-out evaluation
│   └── predict.py                     # Planned customer scoring
├── models/                            # Intended destination for saved models
├── reports/
│   ├── figures/                       # Intended destination for plots
│   └── results/                       # Intended destination for metrics
├── tests/                             # Data validation and preprocessing tests
├── requirements.txt
└── README.md
```

## Modeling and evaluation workflow

1. Validate column names, customer IDs, data types, duplicates, and missing values. Convert `TotalCharges` to numeric and handle blank or invalid values explicitly.
2. Encode `Churn` as `No = 0` and `Yes = 1`, exclude `customerID`, and create a reproducible, stratified 80/20 train/test split using seed 42.
3. Use `build_preprocessor` to create an unfitted transformer for each model pipeline. It imputes numeric values using the training median, encodes categorical features, and scales numeric inputs for logistic regression. Fit all learned preprocessing inside each cross-validation training fold.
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
