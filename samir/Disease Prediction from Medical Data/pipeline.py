"""
pipeline.py
-----------
Preprocessing + model training + evaluation, reused across all three diseases.

Algorithms (as required by the task):
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
  - XGBoost (skipped gracefully if the xgboost package isn't installed)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

RANDOM_STATE = 42


def preprocess(df: pd.DataFrame, target_col: str):
    """Impute missing values and scale features. Returns X_train, X_test, y_train, y_test, scaler."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Impute any missing numeric values with the column median
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True)


def get_models():
    """Return the dict of models to train. XGBoost included only if installed."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0
        )
    return models


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train every model and collect evaluation metrics. Returns (results_df, fitted_models, roc_data)."""
    models = get_models()
    rows = []
    fitted = {}
    roc_data = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        try:
            auc = roc_auc_score(y_test, probs)
        except ValueError:
            auc = np.nan

        rows.append({
            "Model": name, "Accuracy": acc, "Precision": prec,
            "Recall": rec, "F1-Score": f1, "ROC-AUC": auc,
        })
        fitted[name] = model
        if not np.isnan(auc):
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_data[name] = (fpr, tpr, auc)

    results_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return results_df, fitted, roc_data


def get_confusion_matrices(fitted_models, X_test, y_test):
    return {name: confusion_matrix(y_test, model.predict(X_test)) for name, model in fitted_models.items()}
