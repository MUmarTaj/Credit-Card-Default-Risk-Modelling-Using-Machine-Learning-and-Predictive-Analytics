import numpy as np

from src.modeling import risk_tier, select_threshold


def test_threshold_meets_recall_and_minimises_cost():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.55, 0.4, 0.35, 0.2, 0.15, 0.1, 0.05, 0.01])
    best, _, rule = select_threshold(y, proba, cost_fn=5, cost_fp=1, min_recall=0.60)
    assert best["threshold"] == 0.40
    assert best["recall"] == 1
    assert best["fp"] == 0
    assert "Lowest expected cost" in rule


def test_threshold_reports_when_recall_floor_is_impossible():
    y = np.array([1, 0, 0, 0])
    proba = np.array([0.2, 0.1, 0.1, 0.1])
    _, _, rule = select_threshold(y, proba, min_recall=1.01)
    assert "No threshold" in rule


def test_risk_tiers_follow_the_threshold():
    assert risk_tier(0.50, 0.40) == "High"
    assert risk_tier(0.25, 0.40) == "Medium"
    assert risk_tier(0.10, 0.40) == "Low"
