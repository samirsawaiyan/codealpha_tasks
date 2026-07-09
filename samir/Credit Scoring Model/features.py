"""
features.py
------------
Feature engineering from raw financial history — required by the task spec.

Turns raw balances/counts into the ratio-based features that actually drive
credit decisions in practice (debt-to-income, loan-to-income, payment
reliability, etc.), which tend to carry much more predictive signal than the
raw numbers alone.
"""

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Debt-to-income ratio: how much of their income is already committed to debt
    df["debt_to_income_ratio"] = (df["total_debt"] / df["annual_income"]).round(4)

    # Loan-to-income ratio: size of the new request relative to earning power
    df["loan_to_income_ratio"] = (df["loan_amount_requested"] / df["annual_income"]).round(4)

    # Average debt burden per existing loan (proxy for how spread-thin they are)
    df["debt_per_loan"] = (df["total_debt"] / (df["existing_loans_count"] + 1)).round(2)

    # Payment reliability: late payments relative to length of credit history
    df["late_payment_rate"] = (
        df["num_late_payments_2yrs"] / (df["credit_history_years"] + 0.5)
    ).round(4)

    # Credit maturity: how established the credit history is relative to age
    df["credit_history_ratio"] = (
        df["credit_history_years"] / (df["age"] - 18).clip(lower=1)
    ).round(4)

    # Income per year employed (proxy for income stability/growth)
    df["income_per_employment_year"] = (
        df["annual_income"] / (df["employment_years"] + 0.5)
    ).round(2)

    # Recent credit-seeking intensity relative to existing obligations
    df["inquiry_to_loan_ratio"] = (
        df["num_credit_inquiries_6mo"] / (df["existing_loans_count"] + 1)
    ).round(4)

    return df
