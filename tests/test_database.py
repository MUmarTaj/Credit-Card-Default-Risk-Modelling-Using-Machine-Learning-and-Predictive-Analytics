# Tests the database functions.
# Checks data storage and retrieval.

import pandas as pd

# Run this test file using: python -m pytest -v tests/test_database.py

from src.config import DB_PATH, MODEL_PATH
from src.database import connect, create_view, insert_manual, rebuild
from src.features import add_features
from src.preprocess import clean_frame


# Create a sample fictional customer record for database testing.
def _raw_row():
    row = {
        "customer_id": 0,
        "limit_bal": 50000.0,
        "sex": 2,
        "education": 2,
        "marriage": 2,
        "age": 30,
        "default_next_month": None,
        "source": "manual",
        "data_split": "manual",
    }

    # Add repayment status, bill amount and payment amount for six months.
    for i, status in enumerate([1, 0, 0, 0, -1, -1], start=1):
        row[f"pay_{i}"] = status
        row[f"bill_amt{i}"] = 10000
        row[f"pay_amt{i}"] = 4000

    return row


# Test whether a fictional customer can be saved and retrieved correctly.
def test_manual_case_round_trip(tmp_path):
    # Create a temporary database for this test.
    # This keeps the actual project database unchanged.
    conn = connect(tmp_path / "t.db")

    # Create the required database tables and customer view.
    rebuild(conn)
    create_view(conn)

    # Generate a sample customer and calculate its derived features.
    raw = _raw_row()
    features = add_features(pd.DataFrame([raw])).iloc[0].to_dict()

    # Save the fictional customer with its predicted probability and threshold.
    customer_id = insert_manual(
        conn,
        raw,
        features,
        probability=0.42,
        threshold=0.30,
        model_name="random_forest",
    )

    # Check that the database assigns the expected customer ID.
    assert customer_id == 100001

    # Retrieve the saved customer from the combined customer view.
    stored = pd.read_sql_query(
        "SELECT * FROM customer_view WHERE customer_id = 100001",
        conn
    ).iloc[0]

    # Confirm that the record is stored as a fictional case.
    assert stored["source"] == "manual"

    # A fictional customer should not have an observed default outcome.
    assert stored["default_next_month"] is None or pd.isna(stored["default_next_month"])

    # Check that the stored risk category is correct.
    assert stored["risk_tier"] == "High"

    # Confirm that the calculated late-month count has been stored correctly.
    assert abs(stored["late_count"] - features["late_count"]) < 1e-9

    # Check that the saved probability matches the original value.
    assert abs(stored["probability"] - 0.42) < 1e-9

    # Recalculate features from the stored customer data.
    # Compare recent utilisation to make sure the value remains consistent.
    again = add_features(pd.read_sql_query("SELECT * FROM customers", conn))
    assert abs(again.iloc[0]["util_recent_raw"] - features["util_recent_raw"]) < 1e-9

    # Close the database connection after completing the test.
    conn.close()


# Test the data-cleaning process and verify the main project database.
def test_public_file_keeps_thirty_thousand_rows():
    # Create a small sample using the original UCI dataset column names.
    raw = pd.DataFrame(
        [
            {
                "ID": 1,
                "LIMIT_BAL": 20000,
                "SEX": 1,
                "EDUCATION": 1,
                "MARRIAGE": 1,
                "AGE": 30,
                "PAY_0": 0,
                "PAY_2": 0,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 0,
                "default payment next month": 0,
                **{f"BILL_AMT{i}": 100 for i in range(1, 7)},
                **{f"PAY_AMT{i}": 100 for i in range(1, 7)},
            }
        ]
    )

    # Clean the sample dataset and check that its valid row is retained.
    clean, _ = clean_frame(raw)
    assert len(clean) == 1

    # Skip the remaining checks if the project database has not been created.
    if not DB_PATH.exists():
        return

    # Connect to the project's main database.
    conn = connect(DB_PATH)

    # Count the original UCI customer records.
    count = conn.execute(
        "SELECT COUNT(*) FROM customers WHERE source = 'uci'"
    ).fetchone()[0]

    # Calculate the total number of customers who defaulted.
    defaults = conn.execute(
        "SELECT SUM(default_next_month) FROM customers WHERE source = 'uci'"
    ).fetchone()[0]

    # Check how many models are marked as the selected model.
    selected = conn.execute(
        "SELECT COUNT(*) FROM model_runs WHERE selected = 1"
    ).fetchone()[0]

    # Close the database connection after retrieving the results.
    conn.close()

    # Verify that all 30,000 original customer records are present.
    assert count == 30000

    # Verify the expected number of default cases in the dataset.
    assert defaults == 6636

    # Exactly one model should be selected for deployment.
    assert selected == 1

    # Confirm that the trained model file exists.
    assert MODEL_PATH.exists()
