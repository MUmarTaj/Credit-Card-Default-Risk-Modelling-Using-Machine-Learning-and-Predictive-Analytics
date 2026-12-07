# Creates useful features from the cleaned customer data.
# Prepares the data for machine learning models.

"""Behaviour features that are known before the prediction month."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BILL_COLS, FEATURE_COLS, MODEL_FEATURES, PAMT_COLS, PAY_COLS


def _payment_ratios(bills: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    """Recorded payment relative to the same-month statement amount.

    When the statement amount is positive, the ratio is payment divided by that amount.
    When the statement amount is zero or negative, the ratio is set to 1.
    That assignment is a calculation convention. It does not show that a bill was paid in full.
    """
    ratios = pd.DataFrame(index=bills.index)
    for bill_col, pay_col in zip(BILL_COLS, PAMT_COLS):
        bill = bills[bill_col].to_numpy(dtype=float)
        pay = payments[pay_col].to_numpy(dtype=float)

        # Calculate payment ratios only when the bill amount is positive.
        ratio = np.ones(len(bill), dtype=float)
        np.divide(pay, bill, out=ratio, where=bill > 0)
        ratios[bill_col] = ratio
    return ratios


def add_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Build one feature row per customer.

    Utilisation, and the recorded payment relative to the same-month statement amount,
    are capped before they enter the model so a tiny statement cannot produce an extreme value.
    The uncapped recent values are kept for display. A ratio of 1 on a zero or negative
    statement amount is a calculation convention, not evidence of payment in full.
    """
    # Collect credit limits, repayment status, bills and payments.
    limit = customers["limit_bal"].astype(float).replace(0, np.nan)
    pays = customers[PAY_COLS].astype(float)
    bills = customers[BILL_COLS].astype(float)
    payments = customers[PAMT_COLS].astype(float)

    # Calculate credit utilisation and payment ratios.
    utils = bills.div(limit, axis=0)
    utils_capped = utils.clip(-1, 5)
    ratios = _payment_ratios(bills, payments)
    ratios_capped = ratios.clip(0, 5)

    # Create the main behaviour features for each customer.
    features = pd.DataFrame(
        {
            "customer_id": customers["customer_id"].to_numpy(),
            "log_limit": np.log1p(customers["limit_bal"].astype(float).clip(lower=0)),
            "late_count": (pays >= 1).sum(axis=1).astype(float),
            "max_delay": pays.max(axis=1).astype(float),
            "mean_pay_status": pays.mean(axis=1).astype(float),
            "util_recent": utils_capped["bill_amt1"].astype(float),
            "util_mean": utils_capped.mean(axis=1).astype(float),
            "util_max": utils_capped.max(axis=1).astype(float),
            "util_recent_raw": utils["bill_amt1"].astype(float),
            "pay_ratio_recent": ratios_capped["bill_amt1"].astype(float),
            "pay_ratio_mean": ratios_capped.mean(axis=1).astype(float),
            "pay_ratio_recent_raw": ratios["bill_amt1"].astype(float),
            "bill_trend": ((bills["bill_amt1"] - bills["bill_amt6"]) / limit).astype(float),
            "payment_trend": ((payments["pay_amt1"] - payments["pay_amt6"]) / limit).astype(float),
        }
    )

    # Add the six months of repayment status to the feature table.
    for column in PAY_COLS:
        features[column] = pays[column].to_numpy()
    return features[FEATURE_COLS]


def protected_matrix(customers: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Model matrix that also contains age, sex, education, and marriage.

    Used only for the side-by-side comparison. The deployed score does not use it.
    """
    # Start with the normal model features.
    base = features[MODEL_FEATURES].to_numpy(dtype=float)

    # Add protected attributes for the separate comparison and fairness analysis.
    extra = pd.DataFrame(
        {
            "age": customers["age"].astype(float),
            "sex_male": (customers["sex"] == 1).astype(float),
            "edu_graduate": (customers["education"] == 1).astype(float),
            "edu_university": (customers["education"] == 2).astype(float),
            "edu_high_school": (customers["education"] == 3).astype(float),
            "married": (customers["marriage"] == 1).astype(float),
            "single": (customers["marriage"] == 2).astype(float),
        }
    )
    names = MODEL_FEATURES + list(extra.columns)
    matrix = np.column_stack([base, extra.to_numpy(dtype=float)])
    return matrix, names
