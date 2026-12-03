import pandas as pd

from src.config import MODEL_FEATURES
from src.features import add_features


def test_model_features_leave_out_protected_attributes():
    banned = {"sex", "education", "marriage", "age", "customer_id", "default_next_month"}
    assert banned.isdisjoint(MODEL_FEATURES)


def test_late_count_utilisation_and_payment_ratio():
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
    features = add_features(pd.DataFrame([row])).iloc[0]
    assert features["late_count"] == 2
    assert features["max_delay"] == 2
    assert features["util_recent_raw"] == 0.5
    assert abs(features["pay_ratio_recent_raw"] - 0.2) < 1e-9
    assert abs(features["bill_trend"] - 0.4) < 1e-9
    # A zero statement amount uses the calculation convention of a ratio of 1.
    assert features["pay_ratio_mean"] > 0


def test_extreme_payment_ratio_is_capped_for_the_model():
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
    features = add_features(pd.DataFrame([row])).iloc[0]
    assert features["pay_ratio_recent_raw"] > 5
    assert features["pay_ratio_recent"] == 5
