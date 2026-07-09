"""
main.py — Task 4: Disease Prediction from Medical Data
=========================================================
Runs the full pipeline (load -> preprocess -> train 4 classifiers -> evaluate)
for all three diseases: Breast Cancer, Heart Disease, and Diabetes.

Run:
    python3 main.py

Outputs:
    results/summary_all_models.csv           combined metrics table for all diseases/models
    results/<disease>_confusion_matrices.png  confusion matrix grid per disease
    results/<disease>_roc_curves.png          ROC curves per disease
    results/feature_importance_<disease>.png  Random Forest feature importance per disease
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_breast_cancer_data, load_heart_disease_data, load_diabetes_data
from pipeline import preprocess, train_and_evaluate, get_confusion_matrices, HAS_XGBOOST

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    "Breast Cancer": load_breast_cancer_data,
    "Heart Disease": load_heart_disease_data,
    "Diabetes": load_diabetes_data,
}


def plot_confusion_matrices(cms: dict, disease: str):
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.suptitle(f"Confusion Matrices — {disease}", fontsize=13, y=1.05)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/{disease.lower().replace(' ', '_')}_confusion_matrices.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: dict, disease: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — {disease}")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/{disease.lower().replace(' ', '_')}_roc_curves.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, feature_names, disease: str):
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(importances))))
    importances.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title(f"Random Forest Feature Importance — {disease}")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/feature_importance_{disease.lower().replace(' ', '_')}.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def run():
    if not HAS_XGBOOST:
        print("[Note] xgboost is not installed in this environment — running with "
              "Logistic Regression, SVM, and Random Forest only. Install xgboost "
              "(`pip install xgboost`) to include it.\n")

    all_results = []

    for disease, loader in DATASETS.items():
        print(f"\n{'='*60}\n{disease}\n{'='*60}")
        df, target_col = loader()
        print(f"Samples: {len(df)}, Features: {df.shape[1]-1}, "
              f"Class balance: {df[target_col].value_counts().to_dict()}")

        X_train, X_test, y_train, y_test = preprocess(df, target_col)
        results_df, fitted_models, roc_data = train_and_evaluate(X_train, X_test, y_train, y_test)

        print(results_df.to_string(index=False))

        results_df.insert(0, "Disease", disease)
        all_results.append(results_df)

        cms = get_confusion_matrices(fitted_models, X_test, y_test)
        plot_confusion_matrices(cms, disease)
        plot_roc_curves(roc_data, disease)
        if "Random Forest" in fitted_models:
            plot_feature_importance(fitted_models["Random Forest"], X_train.columns, disease)

    summary = pd.concat(all_results, ignore_index=True)
    summary.to_csv(f"{OUTPUT_DIR}/summary_all_models.csv", index=False)

    print(f"\n\nAll results saved to '{OUTPUT_DIR}/'")
    print("\nBest model per disease (by F1-Score):")
    best = summary.loc[summary.groupby("Disease")["F1-Score"].idxmax()]
    print(best[["Disease", "Model", "Accuracy", "F1-Score", "ROC-AUC"]].to_string(index=False))


if __name__ == "__main__":
    run()
