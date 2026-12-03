import pandas as pd

from src.preprocess import clean_frame, standardise_columns


def _row(**overrides):
    base = {
        "ID": 1,
        "LIMIT_BAL": 20000,
        "SEX": 2,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 24,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 0,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": -1,
        "default payment next month": 0,
    }
    for i in range(1, 7):
        base[f"BILL_AMT{i}"] = 1000
        base[f"PAY_AMT{i}"] = 500
    base.update(overrides)
    return base


def test_pay0_is_renamed_to_most_recent_month():
    frame = standardise_columns(pd.DataFrame([_row()]))
    assert "pay_1" in frame.columns
    assert frame.loc[0, "pay_1"] == 0
    assert "default_next_month" in frame.columns


def test_undocumented_codes_are_recoded_and_bad_limits_dropped():
    raw = pd.DataFrame(
        [
            _row(ID=1, EDUCATION=0, MARRIAGE=0),
            _row(ID=2, EDUCATION=5, MARRIAGE=2, **{"default payment next month": 1}),
            _row(ID=3, EDUCATION=6, MARRIAGE=3),
            _row(ID=4, LIMIT_BAL=0),
            _row(ID=4, EDUCATION=1),
        ]
    )
    clean, checks = clean_frame(raw)
    assert set(clean["customer_id"]) == {1, 2, 3}
    assert set(clean["education"]) == {4}
    assert int(clean.loc[clean["customer_id"] == 1, "marriage"].iloc[0]) == 3
    by_name = {row["check_name"]: row for row in checks}
    assert "3" in by_name["education_recoded"]["detail"] or "3 undocumented" in by_name["education_recoded"]["detail"]
    assert by_name["duplicate_ids"]["status"] == "fail"
    assert "non-positive" in by_name["positive_limit"]["detail"]
