# Tests the data preprocessing functions.
# Checks that the dataset is cleaned correctly.

import pandas as pd

# Run this file's tests using:
# python -m pytest -v tests/test_preprocess.py

# Import the functions used to clean the dataset and standardise column names.
from src.preprocess import clean_frame, standardise_columns


# Create a reusable sample customer record for different preprocessing tests.
def _row(**overrides):
    # Create a sample customer record with default values.
    # These values represent the columns in the original dataset.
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

    # Add bill amounts and payment amounts for six months.
    for i in range(1, 7):
        base[f"BILL_AMT{i}"] = 1000
        base[f"PAY_AMT{i}"] = 500

    # Replace any default values with values provided by the test.
    # This allows individual tests to create different customer records.
    base.update(overrides)

    return base


# Test that the original repayment column names are standardised correctly.
def test_pay0_is_renamed_to_most_recent_month():
    # Convert the sample customer record into a pandas DataFrame.
    # Then standardise the column names.
    frame = standardise_columns(pd.DataFrame([_row()]))

    # Check that PAY_0 has been renamed to pay_1.
    assert "pay_1" in frame.columns

    # Check that the value in the renamed column remains unchanged.
    assert frame.loc[0, "pay_1"] == 0

    # Check that the target column has also been renamed correctly.
    assert "default_next_month" in frame.columns


# Test that invalid customer codes and credit limits are handled correctly.
def test_undocumented_codes_are_recoded_and_bad_limits_dropped():
    # Create sample records containing undocumented education and
    # marriage codes, a non-positive credit limit, and a duplicate ID.
    raw = pd.DataFrame(
        [
            _row(ID=1, EDUCATION=0, MARRIAGE=0),
            _row(ID=2, EDUCATION=5, MARRIAGE=2, **{"default payment next month": 1}),
            _row(ID=3, EDUCATION=6, MARRIAGE=3),
            _row(ID=4, LIMIT_BAL=0),
            _row(ID=4, EDUCATION=1),
        ]
    )

    # Clean the dataset and generate data-quality check results.
    clean, checks = clean_frame(raw)

    # Check that only customers with IDs 1, 2, and 3 remain.
    # The records with invalid credit limits are removed.
    assert set(clean["customer_id"]) == {1, 2, 3}

    # Check that undocumented education values have been recoded to 4.
    assert set(clean["education"]) == {4}

    # Check that the undocumented marriage value 0 has been recoded to 3.
    assert int(clean.loc[clean["customer_id"] == 1, "marriage"].iloc[0]) == 3

    # Convert the list of quality checks into a dictionary.
    # Each check can then be accessed using its name.
    by_name = {row["check_name"]: row for row in checks}

    # Check that the education recoding result mentions three records
    # or explicitly reports three undocumented values.
    assert "3" in by_name["education_recoded"]["detail"] or "3 undocumented" in by_name["education_recoded"]["detail"]

    # Check that duplicate customer IDs are reported as a failure.
    assert by_name["duplicate_ids"]["status"] == "fail"

    # Check that the credit-limit validation identifies non-positive values.
    assert "non-positive" in by_name["positive_limit"]["detail"]
