# Tests the feature engineering functions.
# Checks that customer features are calculated correctly.

import numpy as np

# Run this file's tests using:
# python -m pytest -v tests/test_modeling.py

from src.modeling import risk_tier, select_threshold


def test_threshold_meets_recall_and_minimises_cost():
    # Create actual labels:
    # 1 represents a customer who defaulted.
    # 0 represents a customer who did not default.
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])

    # Predicted probabilities of default for each customer.
    # Higher values indicate a greater predicted risk of default.
    proba = np.array([0.9, 0.8, 0.55, 0.4, 0.35, 0.2, 0.15, 0.1, 0.05, 0.01])

    # Select a threshold that achieves at least 60% recall
    # while minimising the expected cost of false predictions.
    # A false negative costs 5, while a false positive costs 1.
    best, _, rule = select_threshold(y, proba, cost_fn=5, cost_fp=1, min_recall=0.60)

    # Check that the selected probability threshold is 0.40.
    assert best["threshold"] == 0.40

    # Check that recall is 1, meaning all actual defaults were identified.
    assert best["recall"] == 1

    # Check that there are no false positives.
    assert best["fp"] == 0

    # Confirm that the selection rule explains the lowest expected cost.
    assert "Lowest expected cost" in rule


def test_threshold_reports_when_recall_floor_is_impossible():
    # Create actual labels with one default and three non-default cases.
    y = np.array([1, 0, 0, 0])

    # Provide predicted probabilities for these four customers.
    proba = np.array([0.2, 0.1, 0.1, 0.1])

    # Request a minimum recall of 1.01 (101%).
    # This is impossible because recall cannot exceed 1.
    _, _, rule = select_threshold(y, proba, min_recall=1.01)

    # Check that the function reports that no suitable threshold exists.
    assert "No threshold" in rule


def test_risk_tiers_follow_the_threshold():
    # A probability equal to or above the threshold is classified as High risk.
    assert risk_tier(0.50, 0.40) == "High"

    # A probability below the threshold but above the lower risk boundary
    # is classified as Medium risk.
    assert risk_tier(0.25, 0.40) == "Medium"

    # A low predicted probability is classified as Low risk.
    assert risk_tier(0.10, 0.40) == "Low"
