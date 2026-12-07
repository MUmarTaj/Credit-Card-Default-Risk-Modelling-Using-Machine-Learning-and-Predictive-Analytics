# Performs statistical tests on the dataset.
# Shows the results of the project hypotheses.

"""Five simple tests that link repayment behaviour to the historical default rate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def _rates_table(left: pd.Series, right: pd.Series) -> tuple[float, float, float, float]:
    """Pearson chi-square for two groups. Returns statistic, p, left rate, right rate."""
    # Count defaults and non-defaults in each group.
    table = np.array(
        [
            [int((left == 0).sum()), int((left == 1).sum())],
            [int((right == 0).sum()), int((right == 1).sum())],
        ]
    )
    statistic, p_value, _, _ = chi2_contingency(table, correction=False)
    left_rate = float(left.mean()) if len(left) else float("nan")
    right_rate = float(right.mean()) if len(right) else float("nan")
    return float(statistic), float(p_value), left_rate, right_rate


def _pct(rate: float) -> str:
    return f"{100 * rate:.1f}%"


def _p_text(p_value: float) -> str:
    # Display very small p-values in a shorter format.
    if p_value < 0.001:
        return "< 0.001"
    return f"{p_value:.3f}"


def _directed(statement_holds: bool, p_value: float, supported_text: str, reversed_text: str) -> str:
    # Decide whether the result supports the expected relationship.
    if p_value >= 0.05:
        return f"Not supported at the 5% level. {supported_text}"
    if statement_holds:
        return f"Supported. {supported_text}"
    return f"Not supported. The difference goes the other way. {reversed_text}"


def evaluate_hypotheses(frame: pd.DataFrame) -> list[dict]:
    """Test risk-factor statements on the cleaned historical rows.

    `frame` needs the customer columns plus late_count, util_recent_raw, and pay_ratio_recent_raw.
    """
    results = []
    y = frame["default_next_month"].astype(int)

    # Hypothesis 1: Compare customers with and without late repayments.
    late = frame["late_count"] >= 1
    stat, p_value, late_rate, none_rate = _rates_table(y[late], y[~late])
    text = (
        f"Default rate with at least one late month: {_pct(late_rate)} "
        f"(n={int(late.sum()):,}). With none: {_pct(none_rate)} (n={int((~late).sum()):,}). "
        f"Chi-square {stat:.1f}, p {_p_text(p_value)}."
    )
    results.append(
        {
            "hypothesis_id": 1,
            "statement": "Customers with at least one late repayment month have a higher next-month default rate than customers with no late month.",
            "test_name": "Chi-square, late month vs none",
            "statistic": stat,
            "p_value": p_value,
            "group_a_rate": late_rate,
            "group_b_rate": none_rate,
            "conclusion": _directed(late_rate > none_rate, p_value, text, text),
        }
    )

    # Hypothesis 2: Compare default rates across credit utilisation groups.
    quartiles = pd.qcut(frame["util_recent_raw"], 4, labels=False, duplicates="drop")
    low_util = quartiles == quartiles.min()
    high_util = quartiles == quartiles.max()
    stat, p_value, high_rate, low_rate = _rates_table(y[high_util], y[low_util])
    text = (
        f"Highest utilisation quartile: {_pct(high_rate)} (n={int(high_util.sum()):,}). "
        f"Lowest quartile: {_pct(low_rate)} (n={int(low_util.sum()):,}). "
        f"Chi-square {stat:.1f}, p {_p_text(p_value)}."
    )
    results.append(
        {
            "hypothesis_id": 2,
            "statement": "Customers in the highest quartile of recent credit utilisation default more often than those in the lowest quartile.",
            "test_name": "Chi-square, utilisation quartiles",
            "statistic": stat,
            "p_value": p_value,
            "group_a_rate": high_rate,
            "group_b_rate": low_rate,
            "conclusion": _directed(high_rate > low_rate, p_value, text, text),
        }
    )

    # Hypothesis 3: Compare recorded payments with positive statement amounts.
    positive_bill = frame["bill_amt1"] > 0
    short_pay = positive_bill & (frame["pay_ratio_recent_raw"] < 1)
    covered = positive_bill & (frame["pay_ratio_recent_raw"] >= 1)
    stat, p_value, short_rate, covered_rate = _rates_table(y[short_pay], y[covered])
    text = (
        f"Recorded payment relative to the same-month statement amount is below 1: {_pct(short_rate)} "
        f"(n={int(short_pay.sum()):,}). The ratio is at least 1: {_pct(covered_rate)} "
        f"(n={int(covered.sum()):,}). This compares recorded amounts. It does not show that a particular "
        f"bill was paid in full. Rows with no positive statement amount are left out. Setting the ratio to 1 "
        f"when a statement amount is zero or negative is a calculation convention, and those rows are not in "
        f"this comparison. Chi-square {stat:.1f}, p {_p_text(p_value)}."
    )
    results.append(
        {
            "hypothesis_id": 3,
            "statement": "When the recent statement amount is positive, a recorded payment below that amount is associated with a higher default rate than a recorded payment at least as large as the statement amount.",
            "test_name": "Chi-square, payment relative to the statement amount",
            "statistic": stat,
            "p_value": p_value,
            "group_a_rate": short_rate,
            "group_b_rate": covered_rate,
            "conclusion": _directed(short_rate > covered_rate, p_value, text, text),
        }
    )

    # Hypothesis 4: Compare customers with low and high credit limits.
    limit_q = pd.qcut(frame["limit_bal"], 4, labels=False, duplicates="drop")
    low_limit = limit_q == limit_q.min()
    high_limit = limit_q == limit_q.max()
    stat, p_value, low_rate, high_rate = _rates_table(y[low_limit], y[high_limit])
    text = (
        f"Lowest credit-limit quartile: {_pct(low_rate)} (n={int(low_limit.sum()):,}). "
        f"Highest quartile: {_pct(high_rate)} (n={int(high_limit.sum()):,}). "
        f"Chi-square {stat:.1f}, p {_p_text(p_value)}."
    )
    results.append(
        {
            "hypothesis_id": 4,
            "statement": "Customers in the lowest credit-limit quartile default more often than those in the highest quartile.",
            "test_name": "Chi-square, credit-limit quartiles",
            "statistic": stat,
            "p_value": p_value,
            "group_a_rate": low_rate,
            "group_b_rate": high_rate,
            "conclusion": _directed(low_rate > high_rate, p_value, text, text),
        }
    )

    # Hypothesis 5: Check whether default rates differ across education groups.
    labels = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
    rows = []
    rate_bits = []
    for code, label in labels.items():
        mask = frame["education"] == code
        defaults = int(y[mask].sum())
        total = int(mask.sum())
        if total == 0:
            continue
        rows.append([total - defaults, defaults])
        rate_bits.append(f"{label} {100 * defaults / total:.1f}% (n={total:,})")
    table = np.array(rows)
    stat, p_value, _, _ = chi2_contingency(table, correction=False)
    rates = []
    for code in labels:
        mask = frame["education"] == code
        if mask.any():
            rates.append(float(y[mask].mean()))
    detail = "; ".join(rate_bits) + f". Chi-square {float(stat):.1f}, p {_p_text(float(p_value))}."
    if float(p_value) < 0.05:
        conclusion = f"Supported. Default rates differ by education. {detail}"
    else:
        conclusion = f"Not supported at the 5% level. {detail}"
    results.append(
        {
            "hypothesis_id": 5,
            "statement": "The next-month default rate differs across education groups.",
            "test_name": "Chi-square, education vs default",
            "statistic": float(stat),
            "p_value": float(p_value),
            "group_a_rate": float(min(rates)),
            "group_b_rate": float(max(rates)),
            "conclusion": conclusion,
        }
    )
    return results
