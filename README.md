# Employee Monthly Income Prediction

End-to-end supervised machine learning project predicting employee monthly salaries (in GHS) from demographic, educational, and workplace attributes—built in Python using `pandas`, `scikit-learn`, and `seaborn`.

This project covers the complete data science workflow: **data quality auditing → systematic cleaning → exploratory data analysis → feature engineering → model benchmarking → deployment interpretation.**

---

## The Question

*Can employee monthly compensation be accurately predicted from structured HR attributes—such as job level, years of experience, education, and department—and does a transparent linear model outperform complex tree-based ensembles on structured pay-grade data?*

---

## Data

The dataset (`employee_income.csv`) contains **712 raw observations** across **11 variables** (`700` unique employee records after deduplication) [0.1.1, 0.1.2]. Rather than starting from a clean table, the raw file contains realistic HR data-entry errors and anomalies that require explicit detection and treatment before modelling [0.1.2]:

| Category | Variables | Role |
| :--- | :--- | :--- |
| **Identifier** | `Employee_ID` | Dropped prior to modelling (non-predictive) [0.1.2] |
| **Demographics & Education** | `Age`, `Gender`, `Education` | Nominal (`Gender`) & Ordinal (`Education`) [0.1.2] |
| **Role & Tenure** | `Department`, `Job_Level`, `Years_Experience` | Core structural pay drivers [0.1.2] |
| **Workload & Performance** | `Hours_Per_Week`, `Performance_Score`, `Training_Hours` | Behavioral & output metrics [0.1.2] |
| **Target** | `Monthly_Income` | Continuous monthly salary in GHS [0.1.2] |

---

## Approach

### 1. Data Cleaning & Quality Audit
Every quality issue was isolated and quantified individually rather than applying a blanket drop [0.1.2]:
* **Deduplication:** Identified and removed **12 exact duplicate rows**, reducing the dataset from 712 to 700 unique employees [0.1.2].
* **Label Standardization:** Consolidated inconsistent text entries in `Gender` (`Male`, `M`, `female`, `F` → `Male`/`Female`) and `Department` (`Human Resources` → `HR`, `I.T.` → `IT`, `Mktg` → `Marketing`, `finance` → `Finance`) [0.1.2].
* **Impossible Values:** Flagged **5 biologically impossible ages** (`< 18` or `> 100`, including entries of `5` and `150`) and **4 impossible weekly hour entries** (`< 0` or `> 100`, including `-10` and `140`), recoding them to `NaN` so valid attributes on those rows were preserved [0.1.2].
* **Extreme Target Outliers:** Applied a conservative Q₃ + 3 × IQR cutoff (**GHS 27,878.40**) to flag **5 extreme salary entry errors** (ranging up to GHS 154,744.40) [0.1.1, 0.1.2]. Rather than dropping these rows and losing valid predictor data, they were recoded to `NaN` [0.1.2].
* **Imputation & Ordering:** Imputed missing numerical values with the **median** (robust to residual skew) and categorical values with the **mode** [0.1.2]. Cast `Education` as an ordered categorical variable (`High School < Diploma < Bachelor's < Master's < PhD`) [0.1.2].

### 2. Exploratory Data Analysis
Bivariate and distribution checks revealed clear structural patterns across the 700 cleaned records [0.1.2]:
* **Primary Pay Drivers:** `Job_Level` (r = 0.86), `Years_Experience` (r = 0.84), and `Age` (r = 0.82) show strong positive linear correlations with `Monthly_Income` [0.1.2]. Mean income steps up consistently at every grade from Level 1 to Level 5 [0.1.2].
* **Education Premium:** Median monthly income rises steadily with academic qualification, with `Master's` (mean: **GHS 13,140.66**) and `PhD` holders earning notably more than `High School` and `Diploma` staff [0.1.2].
* **Weak Predictors:** `Department` shows minimal variance across teams, while `Performance_Score` (r = 0.11) and `Hours_Per_Week` (r = 0.03) exhibit almost no linear association with monthly base pay [0.1.2].

![Exploratory Data Analysis Grid](outputs/eda_summary.png)

### 3. Preprocessing & Feature Engineering
To prevent data leakage, all transformations were encapsulated inside a `scikit-learn` `ColumnTransformer` and `Pipeline` fitted strictly on the 80% training split (n = 560) and evaluated on the 20% hold-out test set (n = 140) [0.1.2]:
* **Scaling & Encoding:** Applied `StandardScaler` to numerical predictors and `OneHotEncoder(drop='first')` to nominal/categorical features [0.1.2].
* **Engineered Features:**
  * `Experience_to_Age_Ratio` = \(\frac{\text{Years\_Experience}}{\text{Age} + 1}\) — distinguishes employees who entered the workforce early from peers of the same age who spent longer in academia [0.1.2].
  * `Performance_Training_Interaction` = Performance\_Score × Training\_Hours — captures compounding returns when high-performing staff receive additional training hours [0.1.2].

---

## Model Benchmarking & Results

Three regression architectures were trained and evaluated on the unseen test set (n = 140) [0.1.2]:

| Rank | Model | MAE (GHS) | RMSE (GHS) | R² Score |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **Linear Regression** | **687.22** | **877.10** | **0.9181** |
| 2 | Gradient Boosting Regressor | 787.78 | 1,040.61 | 0.8847 |
| 3 | Random Forest Regressor | 860.32 | 1,111.32 | 0.8685 |

### Key Takeaway: Why Linear Regression Won
While tree ensembles often dominate noisy, non-linear datasets, **Linear Regression outperformed both Gradient Boosting and Random Forest across every metric**—explaining **91.81% of variance** with a Mean Absolute Error of just **GHS 687.22** [0.1.2]. Because organizational salary bands follow structured, additive progressions tied to job grade, tenure, and degree level, a regularized linear framework captures the true underlying compensation formula without overfitting to sample noise [0.1.2].

---

## Sample Inference Check

Testing the deployed `LinearRegression` pipeline on a sample profile (**38-year-old Female, Master's degree, IT Department, Job Level 3, 10 years experience, 42 hrs/week, 4.2 performance score, 35 training hours**) [0.1.2]:

* **Predicted Monthly Income:** **GHS 13,423.25** [0.1.2]
* **Benchmark Validation:** Sits logically between the dataset median (**GHS 12,299.51**) and 75th percentile (**GHS 14,494.40**), and slightly above the overall Job Level 3 average (**GHS 12,675.17**)—accurately pricing in the Master's degree premium [0.1.2].

---

## Repository Structure

```text
├── data/
│   └── employee_income.csv          # Raw dataset (712 rows, 11 columns)
├── notebooks/
│   └── employee_income_model.ipynb  # Complete analysis, EDA plots, pipelines & evaluation
├── output/
│   └── eda_summary.png              
└── README.md
