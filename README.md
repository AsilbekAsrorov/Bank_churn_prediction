# Bank Customer Churn Prediction

Logistic Regression vs Random Forest vs XGBoost on a retail bank churn dataset: column-by-column EDA, a label leakage catch, feature engineering, baseline models, hyperparameter tuning, and a final pick backed by every standard classification metric.

## Dataset

[Bank Customer Attrition Insights](https://www.kaggle.com/datasets/marusagar/bank-customer-attrition-insights) (Kaggle, uploaded by marusagar). 10,000 rows, one per customer, 18 columns, zero missing values, zero duplicates. Target: `Exited` (20.38% churn rate, roughly a 4:1 class imbalance).

## Key finding: label leakage

The `complain` column correlates with the target at 0.9957, only 14 of 10,000 rows disagree. A complaint is logged as part of the act of leaving, so it would not exist yet at prediction time for a customer the bank is trying to act on. It was identified, excluded from modeling, and documented rather than used as a feature.

## Approach

- Full EDA on every column: distributions, churn rate by bin/category, statistical tests (Mann-Whitney U for numeric features, chi-square and Cramer's V for categorical), with each result tied to a modeling decision
- Identifier columns (`rownumber`, `customerid`, `surname`) dropped, they carry no real signal and risk being memorized by tree models
- Feature engineering grounded in EDA findings: a `balance_zero` flag (36.2% of customers sit at exactly zero balance and churn at a different rate than the rest), and `numofproducts` treated as categorical rather than numeric (its relationship to churn is V-shaped, not linear, so the raw correlation of -0.048 understates it badly)
- Leak-proof pipeline: scaler and encoder fit only on training folds via `sklearn.Pipeline`, stratified 80/20 split, stratified 5-fold cross-validation
- Three models compared at baseline, then tuned via grid/randomized search optimizing ROC-AUC: Logistic Regression, Random Forest, XGBoost
- Decision threshold chosen on out-of-fold training predictions only, never on the test set, to avoid threshold-level test set leakage
- Feature importances and logistic regression odds ratios cross-checked against the EDA as a sanity pass

## Results

| Model | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.848 | 0.631 | 0.463 | 0.770 | 0.578 |
| Random Forest (tuned) | 0.868 | 0.709 | 0.544 | 0.735 | 0.626 |
| **XGBoost (tuned)** | **0.878** | **0.726** | **0.514** | **0.782** | **0.620** |

Tuned XGBoost wins on ROC-AUC and PR-AUC, with the biggest tuning gain of the three models (+0.024 ROC-AUC over its own baseline). At the F1-optimal threshold of 0.635 (selected honestly on out-of-fold training predictions, never on the test set), it reaches precision 0.605 and recall 0.645 on the test set, trading some recall for meaningfully better precision than the default 0.5 cutoff gives.

Feature importance lines up with the EDA: number of products and age dominate, followed by the engineered `balance_zero` flag, member activity, and geography (Germany churns at roughly double the rate of France or Spain).

## Files

- `bank_churn_prediction.ipynb` — full notebook: EDA, leakage audit, feature engineering, modeling, tuning, evaluation
- `Bank-Customer-Attrition-Insights-Data.csv` — dataset (place in the same folder as the notebook before running)

## Running it

Open the notebook and run all cells. The CSV must be in the same directory. Requires `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `scipy`.