# Tests the feature engineering functions.
# Checks that customer features are calculated correctly.

import pandas as pd

# Run these tests with: python -m pytest -v tests/test_features.py

from src.config import MODEL_FEATURES
from src.features import add_features


# Check that protected and identification attributes are not used as model inputs.
def test_model_features_leave_out_protected_attributes():
    banned = {"sex", "education", "marriage", "age", "customer_id", "default_next_month"}

    # None of the restricted attributes should appear in the model feature list.
    assert banned.isdisjoint(MODEL_FEATURES)


# Check whether repayment behaviour and financial features are calculated correctly.
def test_late_count_utilisation_and_payment_ratio():
    # Create a sample customer with six months of repayment history.
    row = {
        "customer_id": 7,
        "limit_bal": 10000,
        "pay_1": 2,
        "pay_2": 1,
        "pay_3": 0,
        "pay_4": 0,
        "pay_5": -1,
        "pay_6": -2,
        "bill_amt1": 5000,
        "bill_amt2": 4000,
        "bill_amt3": 0,
        "bill_amt4": 0,
        "bill_amt5": 0,
        "bill_amt6": 1000,
        "pay_amt1": 1000,
        "pay_amt2": 0,
        "pay_amt3": 0,
        "pay_amt4": 0,
        "pay_amt5": 0,
        "pay_amt6": 0,
    }

    # Convert the sample customer into a DataFrame and calculate derived features.
    features = add_features(pd.DataFrame([row])).iloc[0]

    # Check the number of months with delayed repayments.
    assert features["late_count"] == 2

    # Check the highest repayment delay recorded for this customer.
    assert features["max_delay"] == 2

    # Recent utilisation is the latest bill divided by the credit limit.
    assert features["util_recent_raw"] == 0.5

    # Check the ratio between the latest payment and latest bill.
    assert abs(features["pay_ratio_recent_raw"] - 0.2) < 1e-9

    # Check the change in bill amount across the six-month period.
    assert abs(features["bill_trend"] - 0.4) < 1e-9

    # A zero statement amount uses the calculation convention of a ratio of 1.
    assert features["pay_ratio_mean"] > 0


# Check that unusually large payment ratios are capped before model training.
def test_extreme_payment_ratio_is_capped_for_the_model():
    # Create a sample customer whose latest payment is much higher than the bill.
    row = {
        "customer_id": 8,
        "limit_bal": 10000,
        "pay_1": 0,
        "pay_2": 0,
        "pay_3": 0,
        "pay_4": 0,
        "pay_5": 0,
        "pay_6": 0,
        "bill_amt1": 10,
        "bill_amt2": 10,
        "bill_amt3": 10,
        "bill_amt4": 10,
        "bill_amt5": 10,
        "bill_amt6": 10,
        "pay_amt1": 100000,
        "pay_amt2": 0,
        "pay_amt3": 0,
        "pay_amt4": 0,
        "pay_amt5": 0,
        "pay_amt6": 0,
    }

    # Calculate the customer's features from the sample data.
    features = add_features(pd.DataFrame([row])).iloc[0]

    # The raw ratio should retain the original unusually high value.
    assert features["pay_ratio_recent_raw"] > 5

    # The model feature should be capped at 5 to limit extreme values.
    assert features["pay_ratio_recent"] == 5
