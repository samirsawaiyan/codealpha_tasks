"""
data_loader.py
---------------
Loads the credit scoring dataset.

This environment has no internet access, so real datasets like the UCI
"Credit Approval" / "German Credit" sets or Kaggle's "Give Me Some Credit"
can't be downloaded here. This module generates data with realistic financial
fields and a target that depends on genuine credit-risk relationships (high
debt-to-income, missed payments, short credit history, high utilization, etc.),
so the pipeline is representative and fully runnable now.

To use a REAL dataset instead:
    df = pd.read_csv("your_real_credit_data.csv")
    return df, "default"   # (or whatever your target column is named)

Good real sources to swap in later:
  - UCI German Credit Data: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
  - UCI Credit Approval: https://archive.ics.uci.edu/dataset/27/credit+approval
  - Kaggle "Give Me Some Credit": https://www.kaggle.com/c/GiveMeSomeCredit
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42


def load_credit_data(n_samples=2000, path=None):
    """
    Returns (df, target_col). target_col 'default' = 1 means the individual
    is predicted to default / be a bad credit risk, 0 = creditworthy.

    Raw columns (before feature engineering, done separately in features.py):
      age, annual_income, employment_years, existing_loans_count,
      total_debt, credit_history_years, num_late_payments_2yrs,
      credit_utilization, num_credit_inquiries_6mo, loan_amount_requested,
      default
    """
    if path is not None:
        df = pd.read_csv(path)
        return df, "default"

    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples

    age = rng.integers(21, 70, n)
    annual_income = rng.lognormal(mean=10.8, sigma=0.5, size=n).clip(15000, 300000).round(-2)
    employment_years = rng.exponential(5, n).clip(0, 40).round(1)
    existing_loans_count = rng.poisson(1.5, n).clip(0, 10)
    total_debt = (rng.lognormal(mean=9.5, sigma=0.9, size=n) * (0.3 + existing_loans_count * 0.15)).clip(0, 250000).round(-2)
    credit_history_years = rng.exponential(7, n).clip(0, 35).round(1)
    num_late_payments_2yrs = rng.poisson(0.8, n).clip(0, 12)
    credit_utilization = rng.beta(2, 3, n).clip(0, 1).round(3)  # fraction of available credit used
    num_credit_inquiries_6mo = rng.poisson(1.2, n).clip(0, 10)
    loan_amount_requested = rng.lognormal(mean=9.2, sigma=0.7, size=n).clip(1000, 100000).round(-2)

    debt_to_income = total_debt / annual_income

    # Risk score built from realistic credit-risk drivers
    risk_score = (
        2.5 * debt_to_income
        + 0.35 * num_late_payments_2yrs
        + 1.8 * credit_utilization
        + 0.15 * num_credit_inquiries_6mo
        - 0.04 * credit_history_years
        - 0.03 * employment_years
        - 0.000006 * annual_income
        + 0.2 * existing_loans_count
        + rng.normal(0, 0.8, n)
    )
    default = (risk_score > np.quantile(risk_score, 0.72)).astype(int)  # ~28% default rate, realistic imbalance

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "employment_years": employment_years,
        "existing_loans_count": existing_loans_count,
        "total_debt": total_debt,
        "credit_history_years": credit_history_years,
        "num_late_payments_2yrs": num_late_payments_2yrs,
        "credit_utilization": credit_utilization,
        "num_credit_inquiries_6mo": num_credit_inquiries_6mo,
        "loan_amount_requested": loan_amount_requested,
        "default": default,
    })
    return df, "default"
