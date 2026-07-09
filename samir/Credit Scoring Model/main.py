"""
main.py — Task 1: Credit Scoring Model
=========================================
Predicts creditworthiness (default risk) from financial history.

Run:
    python3 main.py

Outputs (in results/):
    summary_all_models.csv        metrics table for all models
    confusion_matrices.png        confusion matrix grid
    roc_curves.png                ROC curves for all models
    feature_importance.png        Random Forest feature importance
    correlation_heatmap.png       feature correlation with target
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_credit_data
from features import engineer_features
from pipeline import preprocess, train_and_evaluate, get_confusion_matrices

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_confusion_matrices(cms: dict):
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4))
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Good", "Default"]); ax.set_yticklabels(["Good", "Default"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.suptitle("Confusion Matrices — Credit Default Prediction", fontsize=13, y=1.05)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_data: dict):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Credit Scoring Models")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(importances))))
    importances.plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Random Forest Feature Importance — Credit Scoring")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_with_target(df: pd.DataFrame, target_col: str):
    corr = df.corr(numeric_only=True)[target_col].drop(target_col).sort_values()
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(corr))))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in corr.values]
    corr.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Feature Correlation with Default Risk")
    ax.set_xlabel("Correlation coefficient")
    ax.axvline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run():
    df_raw, target_col = load_credit_data()
    print(f"Raw samples: {len(df_raw)}, raw features: {df_raw.shape[1]-1}")
    print(f"Class balance: {df_raw[target_col].value_counts().to_dict()}")

    df = engineer_features(df_raw)
    print(f"After feature engineering: {df.shape[1]-1} features "
          f"(added: debt_to_income_ratio, loan_to_income_ratio, debt_per_loan, "
          f"late_payment_rate, credit_history_ratio, income_per_employment_year, "
          f"inquiry_to_loan_ratio)")

    plot_correlation_with_target(df, target_col)

    X_train, X_test, y_train, y_test = preprocess(df, target_col)
    results_df, fitted_models, roc_data = train_and_evaluate(X_train, X_test, y_train, y_test)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    results_df.to_csv(f"{OUTPUT_DIR}/summary_all_models.csv", index=False)

    cms = get_confusion_matrices(fitted_models, X_test, y_test)
    plot_confusion_matrices(cms)
    plot_roc_curves(roc_data)
    plot_feature_importance(fitted_models["Random Forest"], X_train.columns)

    best = results_df.iloc[0]
    print(f"\nBest model by F1-Score: {best['Model']} "
          f"(F1={best['F1-Score']:.3f}, ROC-AUC={best['ROC-AUC']:.3f})")
    print(f"\nAll results saved to '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    run()
