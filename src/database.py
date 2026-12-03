"""SQLite schema, loaders, and the small set of reads the dashboard needs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.config import CUSTOMER_COLS, DB_PATH, FEATURE_COLS

PKT = timezone(timedelta(hours=5))

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    limit_bal REAL NOT NULL,
    sex INTEGER,
    education INTEGER,
    marriage INTEGER,
    age INTEGER,
    pay_1 INTEGER,
    pay_2 INTEGER,
    pay_3 INTEGER,
    pay_4 INTEGER,
    pay_5 INTEGER,
    pay_6 INTEGER,
    bill_amt1 REAL,
    bill_amt2 REAL,
    bill_amt3 REAL,
    bill_amt4 REAL,
    bill_amt5 REAL,
    bill_amt6 REAL,
    pay_amt1 REAL,
    pay_amt2 REAL,
    pay_amt3 REAL,
    pay_amt4 REAL,
    pay_amt5 REAL,
    pay_amt6 REAL,
    default_next_month INTEGER,
    source TEXT NOT NULL,
    data_split TEXT NOT NULL
);

CREATE TABLE features (
    customer_id INTEGER PRIMARY KEY,
    log_limit REAL,
    pay_1 REAL,
    pay_2 REAL,
    pay_3 REAL,
    pay_4 REAL,
    pay_5 REAL,
    pay_6 REAL,
    late_count REAL,
    max_delay REAL,
    mean_pay_status REAL,
    util_recent REAL,
    util_mean REAL,
    util_max REAL,
    pay_ratio_recent REAL,
    pay_ratio_mean REAL,
    bill_trend REAL,
    payment_trend REAL,
    util_recent_raw REAL,
    pay_ratio_recent_raw REAL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE model_runs (
    model_name TEXT PRIMARY KEY,
    cv_auc_mean REAL,
    cv_auc_std REAL,
    roc_auc REAL,
    pr_auc REAL,
    brier REAL,
    precision_default REAL,
    recall_default REAL,
    f1_default REAL,
    threshold REAL,
    tp INTEGER,
    fp INTEGER,
    tn INTEGER,
    fn INTEGER,
    selected INTEGER NOT NULL,
    notes TEXT
);

CREATE TABLE predictions (
    customer_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    probability REAL NOT NULL,
    threshold REAL NOT NULL,
    predicted_default INTEGER NOT NULL,
    risk_tier TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE quality_checks (
    check_name TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE TABLE data_dictionary (
    column_name TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    value_notes TEXT NOT NULL
);

CREATE TABLE hypotheses (
    hypothesis_id INTEGER PRIMARY KEY,
    statement TEXT NOT NULL,
    test_name TEXT NOT NULL,
    statistic REAL,
    p_value REAL,
    group_a_rate REAL,
    group_b_rate REAL,
    conclusion TEXT NOT NULL
);

CREATE TABLE feature_importance (
    model_name TEXT NOT NULL,
    feature TEXT NOT NULL,
    importance REAL NOT NULL,
    signed REAL,
    kind TEXT NOT NULL,
    PRIMARY KEY (model_name, feature)
);

CREATE TABLE fairness (
    attribute TEXT NOT NULL,
    group_name TEXT NOT NULL,
    n INTEGER NOT NULL,
    defaults INTEGER NOT NULL,
    default_rate REAL,
    avg_score REAL,
    flag_rate REAL,
    default_recall REAL,
    false_positive_rate REAL,
    PRIMARY KEY (attribute, group_name)
);

CREATE TABLE error_profiles (
    outcome TEXT PRIMARY KEY,
    n INTEGER NOT NULL,
    mean_limit REAL,
    mean_late_count REAL,
    mean_util REAL,
    mean_age REAL,
    share_female REAL
);

CREATE TABLE calibration_bins (
    bin_id INTEGER PRIMARY KEY,
    mean_predicted REAL,
    fraction_positive REAL,
    n INTEGER
);

CREATE TABLE cost_thresholds (
    cost_ratio TEXT PRIMARY KEY,
    threshold REAL,
    precision_default REAL,
    recall_default REAL,
    fp INTEGER,
    fn INTEGER,
    expected_cost REAL
);

CREATE TABLE driver_reference (
    feature TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    median REAL,
    p75 REAL
);

CREATE TABLE study_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX idx_customers_split ON customers(data_split);
CREATE INDEX idx_customers_source ON customers(source);
CREATE INDEX idx_customers_default ON customers(default_next_month);
"""

VIEW = """
CREATE VIEW customer_view AS
SELECT
    c.customer_id, c.limit_bal, c.sex, c.education, c.marriage, c.age,
    c.pay_1, c.pay_2, c.pay_3, c.pay_4, c.pay_5, c.pay_6,
    c.bill_amt1, c.bill_amt2, c.bill_amt3, c.bill_amt4, c.bill_amt5, c.bill_amt6,
    c.pay_amt1, c.pay_amt2, c.pay_amt3, c.pay_amt4, c.pay_amt5, c.pay_amt6,
    c.default_next_month, c.source, c.data_split,
    f.late_count, f.max_delay, f.mean_pay_status,
    f.util_recent, f.util_mean, f.util_max,
    f.pay_ratio_recent, f.pay_ratio_mean, f.bill_trend, f.payment_trend,
    f.util_recent_raw, f.pay_ratio_recent_raw, f.log_limit,
    p.probability, p.threshold AS score_threshold, p.predicted_default, p.risk_tier,
    p.model_name, p.created_at
FROM customers c
JOIN features f ON f.customer_id = c.customer_id
LEFT JOIN predictions p ON p.customer_id = c.customer_id;
"""


def now_pkt() -> str:
    return datetime.now(PKT).strftime("%Y-%m-%d %H:%M PKT")


def connect(path=DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def rebuild(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA foreign_keys = OFF;
        DROP VIEW IF EXISTS customer_view;
        DROP TABLE IF EXISTS predictions;
        DROP TABLE IF EXISTS features;
        DROP TABLE IF EXISTS customers;
        DROP TABLE IF EXISTS model_runs;
        DROP TABLE IF EXISTS quality_checks;
        DROP TABLE IF EXISTS data_dictionary;
        DROP TABLE IF EXISTS hypotheses;
        DROP TABLE IF EXISTS feature_importance;
        DROP TABLE IF EXISTS fairness;
        DROP TABLE IF EXISTS error_profiles;
        DROP TABLE IF EXISTS calibration_bins;
        DROP TABLE IF EXISTS cost_thresholds;
        DROP TABLE IF EXISTS driver_reference;
        DROP TABLE IF EXISTS study_meta;
        """
    )
    conn.executescript(SCHEMA)
    conn.commit()


def write_table(conn: sqlite3.Connection, name: str, frame: pd.DataFrame) -> None:
    frame.to_sql(name, conn, if_exists="append", index=False)


def create_view(conn: sqlite3.Connection) -> None:
    conn.execute("DROP VIEW IF EXISTS customer_view")
    conn.executescript(VIEW)
    conn.commit()


def read_sql(conn: sqlite3.Connection, sql: str, params: tuple | list = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def meta_dict(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM study_meta").fetchall()
    return {row["key"]: row["value"] for row in rows}


def next_manual_id(conn: sqlite3.Connection) -> int:
    current = conn.execute(
        "SELECT COALESCE(MAX(customer_id), 0) FROM customers WHERE source = 'manual'"
    ).fetchone()[0]
    if not current:
        return 100001
    return int(current) + 1


def insert_manual(
    conn: sqlite3.Connection,
    raw_row: dict,
    feature_row: dict,
    probability: float,
    threshold: float,
    model_name: str,
) -> int:
    """Store one fictional case and its score. Returns the new customer id."""
    customer_id = next_manual_id(conn)
    customer = dict(raw_row)
    customer["customer_id"] = customer_id
    customer["source"] = "manual"
    customer["data_split"] = "manual"
    customer["default_next_month"] = None
    conn.execute(
        f"INSERT INTO customers ({', '.join(CUSTOMER_COLS)}) VALUES ({', '.join('?' for _ in CUSTOMER_COLS)})",
        [customer[col] for col in CUSTOMER_COLS],
    )
    features = dict(feature_row)
    features["customer_id"] = customer_id
    conn.execute(
        f"INSERT INTO features ({', '.join(FEATURE_COLS)}) VALUES ({', '.join('?' for _ in FEATURE_COLS)})",
        [features[col] for col in FEATURE_COLS],
    )
    tier_name = "High" if probability >= threshold else "Medium" if probability >= threshold / 2 else "Low"
    conn.execute(
        """
        INSERT INTO predictions (
            customer_id, model_name, probability, threshold, predicted_default, risk_tier, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            customer_id,
            model_name,
            float(probability),
            float(threshold),
            int(probability >= threshold),
            tier_name,
            now_pkt(),
        ),
    )
    conn.commit()
    return customer_id
