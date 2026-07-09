# Task 4: Disease Prediction from Medical Data
**CodeAlpha Machine Learning Internship**

## Objective
Predict the likelihood of disease from structured medical data using classification algorithms.

## Datasets
| Disease | Features | Source used here |
|---|---|---|
| Breast Cancer | 30 numeric tumor measurements | Real data — `sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic dataset) |
| Heart Disease | age, sex, chest pain type, resting BP, cholesterol, etc. (13 features) | UCI Cleveland **schema**, data generated with realistic distributions and correlated risk factors (see note below) |
| Diabetes | pregnancies, glucose, BMI, insulin, etc. (8 features) | Pima Indians Diabetes **schema**, data generated with realistic distributions and correlated risk factors (see note below) |

**Note on Heart Disease / Diabetes data:** this environment has no internet access, so the
real UCI/Kaggle CSVs couldn't be downloaded. `data_loader.py` generates data with the exact
same column names, realistic value ranges, and a target correlated with genuine risk factors
(age, cholesterol, glucose, BMI, etc.) so the whole pipeline is representative and runs
end-to-end. **To use the real datasets** (recommended before final submission):

1. Download:
   - Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease
   - Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
2. In `data_loader.py`, call `load_heart_disease_data(path="heart.csv")` or
   `load_diabetes_data(path="diabetes.csv")` — no other code changes needed, since the
   generated data already matches the real column names.

## Approach
1. **Preprocessing** (`pipeline.py::preprocess`): median imputation for missing values,
   train/test split (80/20, stratified), feature scaling with `StandardScaler`.
2. **Models trained** on every dataset:
   - Logistic Regression
   - Support Vector Machine (SVM, RBF kernel)
   - Random Forest
   - XGBoost *(included automatically if `xgboost` is installed — `pip install xgboost`)*
3. **Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and confusion matrices
   for every model on every dataset.
4. **Visualizations**: confusion matrix grids, ROC curves, and Random Forest feature
   importance plots, saved to `results/`.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib xgboost
python3 main.py
```

## Project structure
```
disease_prediction/
├── data_loader.py   # loads/generates the 3 datasets
├── pipeline.py       # preprocessing, model training, evaluation
├── main.py           # runs everything, produces results/ folder
├── results/           # generated after running main.py
│   ├── summary_all_models.csv
│   ├── breast_cancer_confusion_matrices.png
│   ├── breast_cancer_roc_curves.png
│   ├── feature_importance_breast_cancer.png
│   ├── heart_disease_*.png
│   └── diabetes_*.png
└── README.md
```

## Results (this run — see `results/summary_all_models.csv` for full table)
Breast Cancer shows very strong separability (real, well-behaved data — F1 ≈ 0.98
with Logistic Regression/SVM). Heart Disease and Diabetes results here are based on
the synthetic-but-realistic data described above; expect similar or better performance
once the real UCI datasets are substituted in, since real data tends to have cleaner,
more consistent feature-target relationships than the generator's approximation.

## Next steps for a stronger submission
- Swap in real UCI/Kaggle CSVs for Heart Disease and Diabetes.
- Add hyperparameter tuning (`GridSearchCV`) for each model.
- Try feature selection / SHAP for interpretability.
- Add k-fold cross-validation instead of a single train/test split for more robust metrics.
