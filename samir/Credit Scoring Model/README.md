# Task 1: Credit Scoring Model
**CodeAlpha Machine Learning Internship**

## Objective
Predict an individual's creditworthiness (default risk) from past financial data.

## Dataset
No internet access is available in this environment, so real datasets such as the
UCI German Credit Data or Kaggle's "Give Me Some Credit" couldn't be downloaded.
`data_loader.py` generates 2,000 records with realistic financial fields — income,
debt, employment history, payment history, credit utilization, etc. — and a target
built from genuine credit-risk relationships (high debt-to-income, missed payments,
short credit history, high utilization all push risk up), so the whole pipeline is
representative and runs end-to-end.

**To use real data**, download one of these and swap it in:
- UCI German Credit Data: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
- UCI Credit Approval: https://archive.ics.uci.edu/dataset/27/credit+approval
- Kaggle "Give Me Some Credit": https://www.kaggle.com/c/GiveMeSomeCredit

In `data_loader.py`, call `load_credit_data(path="your_file.csv")` — make sure your
CSV's target column is named `default` (1 = default/bad risk, 0 = good), or adjust
`features.py` / `pipeline.py` column references to match your file.

## Raw features
`age`, `annual_income`, `employment_years`, `existing_loans_count`, `total_debt`,
`credit_history_years`, `num_late_payments_2yrs`, `credit_utilization`,
`num_credit_inquiries_6mo`, `loan_amount_requested`

## Feature engineering (`features.py`)
Raw balances and counts on their own carry weak signal — real credit models rely on
**ratios**. This project derives:
- `debt_to_income_ratio` — total debt relative to income
- `loan_to_income_ratio` — size of the requested loan relative to income
- `debt_per_loan` — average debt burden across existing loans
- `late_payment_rate` — late payments normalized by length of credit history
- `credit_history_ratio` — how established their credit is relative to their age
- `income_per_employment_year` — proxy for income stability/growth
- `inquiry_to_loan_ratio` — recent credit-seeking intensity vs. existing obligations

## Approach
1. **Preprocessing**: median imputation, 80/20 stratified train/test split, `StandardScaler`.
2. **Models** (as specified in the task):
   - Logistic Regression
   - Decision Tree
   - Random Forest
3. **Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrices.
4. **Visualizations**: confusion matrices, ROC curves, Random Forest feature importance,
   and a correlation-with-target chart, all saved to `results/`.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib
python3 main.py
```

## Project structure
```
credit_scoring/
├── data_loader.py    # loads/generates the credit dataset
├── features.py        # feature engineering from raw financial history
├── pipeline.py         # preprocessing, model training, evaluation
├── main.py              # runs everything, produces results/ folder
├── results/
│   ├── summary_all_models.csv
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── correlation_heatmap.png
└── README.md
```

## Results (this run)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.828 | 0.772 | 0.545 | 0.639 | **0.893** |
| Random Forest | 0.820 | 0.813 | 0.464 | 0.591 | 0.854 |
| Decision Tree | 0.795 | 0.679 | 0.509 | 0.582 | 0.735 |

Logistic Regression gives the best ROC-AUC and F1 here — a common outcome for credit
scoring, since the engineered ratio features have a fairly linear relationship with
risk, which linear models exploit well and tree models can sometimes overfit around.
Recall is the more cautious metric to watch in production (missing an actual default
is usually costlier than a false alarm) — worth tuning the classification threshold
or applying `class_weight="balanced"` if recall on defaults needs to be higher.

## Next steps for a stronger submission
- Swap in a real dataset (see links above).
- Tune classification threshold / use `class_weight="balanced"` to boost recall on defaults.
- Add `GridSearchCV` hyperparameter tuning.
- Try XGBoost / Gradient Boosting for comparison.
- Add SHAP values for interpretability (important for credit decisions — regulators
  often require explainability).
