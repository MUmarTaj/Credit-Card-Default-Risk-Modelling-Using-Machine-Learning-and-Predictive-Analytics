import pandas as pd

from src.config import DB_PATH, MODEL_PATH
from src.database import connect, create_view, insert_manual, rebuild
from src.features import add_features
from src.preprocess import clean_frame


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
    for i, status in enumerate([1, 0, 0, 0, -1, -1], start=1):
        row[f"pay_{i}"] = status
        row[f"bill_amt{i}"] = 10000
        row[f"pay_amt{i}"] = 4000
    return row


def test_manual_case_round_trip(tmp_path):
    conn = connect(tmp_path / "t.db")
    rebuild(conn)
    create_view(conn)
    raw = _raw_row()
    features = add_features(pd.DataFrame([raw])).iloc[0].to_dict()
    customer_id = insert_manual(conn, raw, features, probability=0.42, threshold=0.30, model_name="random_forest")
    assert customer_id == 100001
    stored = pd.read_sql_query("SELECT * FROM customer_view WHERE customer_id = 100001", conn).iloc[0]
    assert stored["source"] == "manual"
    assert stored["default_next_month"] is None or pd.isna(stored["default_next_month"])
    assert stored["risk_tier"] == "High"
    assert abs(stored["late_count"] - features["late_count"]) < 1e-9
    assert abs(stored["probability"] - 0.42) < 1e-9
    again = add_features(pd.read_sql_query("SELECT * FROM customers", conn))
    assert abs(again.iloc[0]["util_recent_raw"] - features["util_recent_raw"]) < 1e-9
    conn.close()


def test_public_file_keeps_thirty_thousand_rows():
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
    clean, _ = clean_frame(raw)
    assert len(clean) == 1

    if not DB_PATH.exists():
        return
    conn = connect(DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM customers WHERE source = 'uci'").fetchone()[0]
    defaults = conn.execute(
        "SELECT SUM(default_next_month) FROM customers WHERE source = 'uci'"
    ).fetchone()[0]
    selected = conn.execute("SELECT COUNT(*) FROM model_runs WHERE selected = 1").fetchone()[0]
    conn.close()
    assert count == 30000
    assert defaults == 6636
    assert selected == 1
    assert MODEL_PATH.exists()
