"""
data_loader.py
---------------
Loads the three classic disease-prediction datasets used in Task 4.

- Breast Cancer (Wisconsin): loaded directly from scikit-learn's built-in
  real-world dataset (sklearn.datasets.load_breast_cancer). No substitution needed.

- Heart Disease (UCI Cleveland) and Diabetes (Pima Indians): scikit-learn does not
  ship these, and this environment has no internet access to fetch them from the
  UCI repository / Kaggle. To keep the pipeline fully runnable now, this module
  generates data with the EXACT SAME column names and realistic value ranges as
  the real UCI datasets. This means:

    * The code, preprocessing, and models below work unmodified.
    * When you have internet access, just download the real CSVs and replace
      the generator calls with pd.read_csv(...) — see the commented instructions
      in each loader function below.

Real dataset sources (download & swap in when you have internet):
  Heart Disease : https://archive.ics.uci.edu/dataset/45/heart+disease
  Diabetes      : https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
  Breast Cancer : already real, from sklearn (originally UCI too)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

RANDOM_STATE = 42


def load_breast_cancer_data():
    """Real UCI Breast Cancer Wisconsin (Diagnostic) dataset via sklearn."""
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df.rename(columns={"target": "diagnosis"}, inplace=True)
    # target: 0 = malignant, 1 = benign (sklearn's convention)
    return df, "diagnosis"


def load_heart_disease_data(n_samples=600, path=None):
    """
    Heart Disease dataset (UCI Cleveland schema).

    To use the REAL data instead of the generator:
        df = pd.read_csv(path)   # download processed.cleveland.data / heart.csv
        return df, "target"

    Columns match the standard UCI Heart Disease processed dataset:
    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
    oldpeak, slope, ca, thal, target
    """
    if path is not None:
        df = pd.read_csv(path)
        return df, "target"

    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples

    age = rng.integers(29, 78, n)
    sex = rng.integers(0, 2, n)  # 1 = male, 0 = female
    cp = rng.integers(0, 4, n)  # chest pain type (0-3)
    trestbps = rng.normal(131, 17, n).clip(94, 200).round().astype(int)  # resting BP
    chol = rng.normal(246, 51, n).clip(126, 564).round().astype(int)  # cholesterol
    fbs = rng.binomial(1, 0.15, n)  # fasting blood sugar > 120 mg/dl
    restecg = rng.integers(0, 3, n)  # resting ECG results
    thalach = rng.normal(150, 23, n).clip(71, 202).round().astype(int)  # max heart rate
    exang = rng.binomial(1, 0.33, n)  # exercise induced angina
    oldpeak = rng.exponential(1.0, n).clip(0, 6.2).round(1)  # ST depression
    slope = rng.integers(0, 3, n)
    ca = rng.integers(0, 4, n)  # number of major vessels colored by fluoroscopy
    thal = rng.choice([1, 2, 3], n)  # thalassemia

    # Build a target correlated with realistic risk factors (not purely random),
    # so the classifiers have real signal to learn from.
    risk_score = (
        0.03 * age
        + 0.8 * sex
        + 0.5 * cp
        + 0.02 * (trestbps - 120)
        + 0.01 * (chol - 200)
        + 0.6 * fbs
        - 0.02 * (thalach - 150)
        + 0.9 * exang
        + 0.35 * oldpeak
        + 0.4 * ca
        + rng.normal(0, 1.5, n)
    )
    target = (risk_score > np.median(risk_score)).astype(int)

    df = pd.DataFrame(
        {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            "target": target,
        }
    )
    return df, "target"


def load_diabetes_data(n_samples=700, path=None):
    """
    Diabetes dataset (Pima Indians schema).

    To use the REAL data instead of the generator:
        df = pd.read_csv(path)   # download diabetes.csv (Pima Indians)
        return df, "Outcome"

    Columns match the standard Pima Indians Diabetes dataset:
    Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
    DiabetesPedigreeFunction, Age, Outcome
    """
    if path is not None:
        df = pd.read_csv(path)
        return df, "Outcome"

    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples

    pregnancies = rng.poisson(3.8, n).clip(0, 17)
    glucose = rng.normal(120, 32, n).clip(44, 199).round().astype(int)
    blood_pressure = rng.normal(69, 19, n).clip(24, 122).round().astype(int)
    skin_thickness = rng.normal(20, 16, n).clip(0, 99).round().astype(int)
    insulin = rng.normal(80, 115, n).clip(0, 846).round().astype(int)
    bmi = rng.normal(32, 7.9, n).clip(18, 67).round(1)
    dpf = rng.exponential(0.47, n).clip(0.08, 2.42).round(3)
    age = rng.integers(21, 81, n)

    risk_score = (
        0.05 * pregnancies
        + 0.03 * (glucose - 100)
        + 0.06 * (bmi - 25)
        + 1.2 * dpf
        + 0.02 * (age - 30)
        + rng.normal(0, 2.0, n)
    )
    outcome = (risk_score > np.median(risk_score)).astype(int)

    df = pd.DataFrame(
        {
            "Pregnancies": pregnancies, "Glucose": glucose,
            "BloodPressure": blood_pressure, "SkinThickness": skin_thickness,
            "Insulin": insulin, "BMI": bmi, "DiabetesPedigreeFunction": dpf,
            "Age": age, "Outcome": outcome,
        }
    )
    return df, "Outcome"
