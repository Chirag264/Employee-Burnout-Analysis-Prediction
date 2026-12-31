# Employee Burnout Analysis and Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-1A4E8A)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Regression%20Pipeline-29A399)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-2B7BB9)
![Program](https://img.shields.io/badge/VOIS%20for%20Tech-AICTE%20AI%2FML-3CA65B)

- **Program:** VOIS for Tech – AICTE Internship (Artificial Intelligence & Machine Learning)
- **GitHub Repository:** [https://github.com/Chirag264/Employee-Burnout-Analysis-Prediction](https://github.com/Chirag264/Employee-Burnout-Analysis-Prediction)
- **Live Streamlit App:** [https://employee-burnout-analysis-prediction-by-chirag-unagar.streamlit.app/](https://employee-burnout-analysis-prediction-by-chirag-unagar.streamlit.app/)

---

## Project Overview

This project analyzes real employee records from the **Workforce Wellness Analytics** Excel dataset (`22,750` rows × `9` columns), builds a beginner-friendly, leak-free **Machine Learning regression pipeline**, saves the complete trained pipeline to **`burnout_model.joblib`**, and deploys it inside an interactive 5-page **Streamlit web application (`app.py`)**.

---

## Problem Statement

HR teams often notice employee burnout only after exhaustion or resignations occur. This project builds a supervised regression model that estimates an employee's **Burn Rate** between `0` and `1`, highlights key factors associated with burnout, and provides practical, employee-supportive recommendations.

---

## Project Objectives

1. Inspect and validate the actual Excel dataset (shape, data types, missing values, duplicates, valid ranges, outliers).
2. Clean the data simply (`dropna` on missing target, keep valid low-burnout records).
3. Perform Exploratory Data Analysis (EDA) with 10 meaningful charts saved to `outputs/charts/`.
4. Verify `Date of Joining` signals and drop non-predictive columns (`Employee ID` and `Date of Joining`).
5. Apply **median imputation (numeric)**, **mode imputation (categorical)**, scaling, and encoding strictly inside a **Scikit-learn `Pipeline`** after splitting.
6. Compare **Dummy Baseline**, **Linear Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting** using **5-fold cross-validation**.
7. Tune the top ensembles using **`GridSearchCV`** and evaluate the winning model **once** on the untouched **20% test set**.
8. Deploy the exact saved pipeline inside **`app.py`** and present complete evidence in **`Final_Project_Presentation.pptx`**.

---

## Dataset Details

- **File:** `dataset/Workforce_Wellness_Analytics.xlsx` (`22,750` rows × `9` columns, `0` duplicates, all joining dates in `2008`)
- **Valid-Target Dataset:** `21,626` rows (`1,124` rows missing `Burn Rate` removed)
- **Split:** `80%` Training (`17,300` rows) / `20%` Untouched Testing (`4,326` rows), `random_state=42`

| Column | Description | Valid Range / Values | Missing (Raw) |
|---|---|---|---:|
| `Employee ID` | Unique identifier (dropped) | String | 0 (0.00%) |
| `Date of Joining` | Joining date (all 2008; dropped) | Date | 0 (0.00%) |
| `Gender` | Employee gender | `Female`, `Male` | 0 (0.00%) |
| `Company Type` | Company category | `Service`, `Product` | 0 (0.00%) |
| `WFH Setup Available` | Work-from-home setup | `Yes`, `No` | 0 (0.00%) |
| `Designation` | Seniority / job level | `0` to `5` | 0 (0.00%) |
| `Resource Allocation` | Work allotted | `1` to `10` | 1,381 (6.07%) |
| `Mental Fatigue Score` | Self-reported mental fatigue | `0` to `10` | 2,117 (9.31%) |
| `Burn Rate` | **Target variable** | `0` to `1` | 1,124 (4.94%) |

---

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, OpenPyXL, Jupyter Notebook, Streamlit, VS Code, GitHub.

---

## Machine Learning Workflow

```text
Excel Dataset (22,750 × 9) → Clean (drop 1,124 missing targets) → EDA & 10 Charts
→ Drop Employee ID & Date of Joining (|r| ≤ 0.005)
→ 80/20 Train-Test Split BEFORE Fitting
→ Pipeline: Median Imputer + StandardScaler | Mode Imputer + OneHotEncoder
→ 5-Model 5-Fold Cross-Validation + Overfitting Check
→ GridSearchCV Tuning (Random Forest & Gradient Boosting)
→ Final Evaluation (Untouched 4,326 Test Rows)
→ Save burnout_model.joblib → Streamlit Web App (app.py)
```

---

## Model Comparison & Actual Results

### 5-Fold Cross-Validation (Training Set: `17,300` rows)

| Model | Train R² | CV MAE | CV RMSE | CV R² | Overfit Gap |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9163 | 0.0477 | 0.0612 | 0.9053 | 0.0109 |
| **Gradient Boosting** | **0.9052** | **0.0485** | **0.0619** | **0.9030** | **0.0022** |
| Decision Tree | 0.9047 | 0.0490 | 0.0634 | 0.8982 | 0.0065 |
| Linear Regression | 0.8712 | 0.0538 | 0.0715 | 0.8710 | 0.0002 |
| Baseline (Mean) | 0.0000 | 0.1601 | 0.1990 | -0.0001 | 0.0001 |

### Hyperparameter Tuning (`GridSearchCV`, Shared 5-Fold CV)

| Model Version | CV MAE | CV RMSE | CV R² |
|---|---:|---:|---:|
| **Gradient Boosting (Tuned)** | **0.0473** | **0.0604** | **0.9079** |
| Random Forest (Default) | 0.0477 | 0.0612 | 0.9053 |
| Random Forest (Tuned) | 0.0478 | 0.0615 | 0.9043 |
| Gradient Boosting (Default) | 0.0485 | 0.0619 | 0.9030 |

- **Selected Final Model:** **Tuned Gradient Boosting Regressor** (`n_estimators=250`, `learning_rate=0.08`, `max_depth=4`, `min_samples_leaf=15`, `subsample=0.85`).

### Final Untouched Test Set Results (`4,326` rows)

| Subset | Rows | MAE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Baseline (Mean) | 4,326 | — | 0.1952 | — |
| **Tuned Gradient Boosting (FINAL)** | **4,326** | **0.0470** | **0.0597** | **0.9063** |
| ↳ Complete Inputs Only | 3,720 | 0.0431 | 0.0529 | 0.9257 |
| ↳ Imputed Input(s) | 606 | 0.0705 | 0.0912 | 0.7974 |

This cuts test **RMSE by 69.4%** relative to the baseline mean predictor. Raw predictions before domain clipping ranged from **`-0.0011` to `0.9853`** (`1` row clipped to `0.0`, `0` rows clipped to `1.0`).

### Top Features (Test Set Permutation Importance, ΔR²)

1. **`Mental Fatigue Score`** — **`1.0528`** (± `0.0217`)
2. **`Resource Allocation`** — **`0.2986`** (± `0.0080`)
3. **`Designation`** — **`0.0923`** (± `0.0033`)
4. **`WFH Setup Available`** — `0.0045` (± `0.0004`)
5. **`Gender`** — `0.0007` (± `0.0002`)
6. **`Company Type`** — `0.0002` (± `0.0001`)

*(Feature importance and correlation show predictive association — not proven causation.)*

---

## Streamlit Web Application (`app.py`)

**Live Demo:** [https://employee-burnout-analysis-prediction-by-chirag-unagar.streamlit.app/](https://employee-burnout-analysis-prediction-by-chirag-unagar.streamlit.app/)

Five clean pages powered directly by `burnout_model.joblib`:

1. **Home Dashboard** — Real dataset & final test KPI cards from saved metadata.
2. **Predict Burn Rate** — 6 validated inputs, **`PREDICT BURN RATE`** button, explicit clipping note, 0–1 progress bar, comparison chart vs dataset mean (`0.452`), key factor explanation, and optional **session-only prediction history**.
3. **Dataset Overview** — Live Excel inspection, missing values table, and EDA charts.
4. **Model Performance** — Actual CV/tuning tables, test metrics, Actual vs Predicted & Feature Importance charts.
5. **About Project** — Internship overview, recommendations, and ethical disclaimer.

---

## Screenshots

| Streamlit Home Dashboard | Streamlit Predict Burn Rate |
| :---: | :---: |
| ![Streamlit Home](outputs/screenshots/streamlit_home.png) | ![Streamlit Predict](outputs/screenshots/streamlit_predict.png) |

| Actual vs Predicted (Test Set) | Feature Importance |
| :---: | :---: |
| ![Actual vs Predicted](outputs/charts/08_actual_vs_predicted.png) | ![Feature Importance](outputs/charts/10_feature_importance.png) |

---

## Project Structure

```text
Employee-Burnout-Analysis-Prediction/
├── dataset/
│   └── Workforce_Wellness_Analytics.xlsx
├── outputs/
│   ├── charts/                  # 6 charts used by app.py & README
│   ├── model_results/           # CV CSV, tuning CSV, metrics JSON, importance CSV
│   └── screenshots/             # Live Streamlit screenshots used by README
├── app.py
├── burnout_model.joblib
├── Employee_Burnout_Analysis.ipynb
├── README.md
└── requirements.txt
```

*(Note: `Final_Project_Presentation.pptx` is kept locally and excluded from Git — submitted directly through the VOIS Portal and Google Form.)*

---

## Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-run the executed notebook
jupyter notebook Employee_Burnout_Analysis.ipynb

# 3. Launch the Streamlit Web App
streamlit run app.py
```

---

## Future Scope

- Collect repeated longitudinal wellness check-ins to track burnout trends over time.
- Include additional context (overtime hours, manager support, team size, workload balance).
- Pilot multivariate imputation (`IterativeImputer`) if linear-model interpretability is prioritized on missing-survey records.
- Add privacy-preserving aggregate HR trend dashboards.

## GitHub Readiness Notes

- `.gitignore` is included to keep caches, virtual environments, checkpoints, and secrets out of Git.
- Verify dataset sharing permission under your internship program before making the Excel file public.
- **GitHub Repository:** All essential files are published at [github.com/Chirag264/Employee-Burnout-Analysis-Prediction](https://github.com/Chirag264/Employee-Burnout-Analysis-Prediction).

## Limitations

- Single cross-sectional snapshot (all joining dates in `2008`, no repeated longitudinal tracking).
- Overtime hours, manager support, team size, and personal stressors are not in the dataset.
- Observational associations do not establish direct one-way causation.

---

## Ethical Disclaimer

> *This tool provides an estimated Burn Rate based on historical dataset patterns. It is not a medical diagnosis and cannot determine an employee's actual mental health condition. Predictions should only support employee well-being and must never be used to punish, discriminate against or rank employees.*
