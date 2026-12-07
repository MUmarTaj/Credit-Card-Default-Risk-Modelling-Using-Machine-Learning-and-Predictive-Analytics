# Reads and cleans the original dataset.
# Checks data quality and prepares the cleaned data.

"""Load the UCI file and apply the documented cleaning rules."""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from src.config import (
    BILL_COLS,
    CUSTOMER_COLS,
    PAMT_COLS,
    PAY_COLS,
    RAW_PATH,
    UCI_URL,
)

# Convert different versions of column names into one standard format.
COLUMN_KEYS = {
    "id": "customer_id",
    "limitbal": "limit_bal",
    "sex": "sex",
    "education": "education",
    "marriage": "marriage",
    "age": "age",
    "pay0": "pay_1",  # The public file names the latest month PAY_0.
    "pay1": "pay_1",
    "pay2": "pay_2",
    "pay3": "pay_3",
    "pay4": "pay_4",
    "pay5": "pay_5",
    "pay6": "pay_6",
    "billamt1": "bill_amt1",
    "billamt2": "bill_amt2",
    "billamt3": "bill_amt3",
    "billamt4": "bill_amt4",
    "billamt5": "bill_amt5",
    "billamt6": "bill_amt6",
    "payamt1": "pay_amt1",
    "payamt2": "pay_amt2",
    "payamt3": "pay_amt3",
    "payamt4": "pay_amt4",
    "payamt5": "pay_amt5",
    "payamt6": "pay_amt6",
    "defaultpaymentnextmonth": "default_next_month",
}

# Descriptions of the dataset columns, used in the project dashboard.
DICTIONARY = [
    ("customer_id", "Customer identifier in the public file", "Integer. Not used as a model feature."),
    ("limit_bal", "Credit limit", "New Taiwan dollars. Must be greater than zero."),
    ("sex", "Sex code", "1 male, 2 female. Stored for description only. Not used in the score."),
    ("education", "Education code", "1 graduate school, 2 university, 3 high school, 4 other. Undocumented codes 0, 5 and 6 are recoded to 4. Not used in the score."),
    ("marriage", "Marital status", "1 married, 2 single, 3 other. Undocumented code 0 is recoded to 3. Not used in the score."),
    ("age", "Age in years", "Stored for description and fairness tables. Not used in the score."),
    ("pay_1", "Repayment status, most recent month", "In the 2005 file this is September, originally named PAY_0. -2 no consumption, -1 paid in full, 0 revolving, 1 or more is months late."),
    ("pay_2", "Repayment status, one month earlier", "August 2005 in the public file. Same codes as pay_1."),
    ("pay_3", "Repayment status, two months earlier", "July 2005 in the public file."),
    ("pay_4", "Repayment status, three months earlier", "June 2005 in the public file."),
    ("pay_5", "Repayment status, four months earlier", "May 2005 in the public file."),
    ("pay_6", "Repayment status, five months earlier", "April 2005 in the public file."),
    ("bill_amt1", "Bill amount, most recent month", "New Taiwan dollars. Negative values are credits and are kept."),
    ("bill_amt2", "Bill amount, one month earlier", "New Taiwan dollars."),
    ("bill_amt3", "Bill amount, two months earlier", "New Taiwan dollars."),
    ("bill_amt4", "Bill amount, three months earlier", "New Taiwan dollars."),
    ("bill_amt5", "Bill amount, four months earlier", "New Taiwan dollars."),
    ("bill_amt6", "Bill amount, five months earlier", "New Taiwan dollars."),
    ("pay_amt1", "Amount paid, most recent month", "New Taiwan dollars."),
    ("pay_amt2", "Amount paid, one month earlier", "New Taiwan dollars."),
    ("pay_amt3", "Amount paid, two months earlier", "New Taiwan dollars."),
    ("pay_amt4", "Amount paid, three months earlier", "New Taiwan dollars."),
    ("pay_amt5", "Amount paid, four months earlier", "New Taiwan dollars."),
    ("pay_amt6", "Amount paid, five months earlier", "New Taiwan dollars."),
    ("default_next_month", "Default in the following month", "1 defaulted, 0 did not. This is the study target. Empty for fictional dashboard cases."),
    ("source", "Where the row came from", "uci or manual."),
    ("data_split", "Role in the study", "train_fit, validation, test, or manual."),
]


def ensure_raw_file(path=RAW_PATH) -> None:
    """Download the UCI spreadsheet when it is not already on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        return
    request = urllib.request.Request(UCI_URL, headers={"User-Agent": "credit-default-study"})
    with urllib.request.urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())


def _compact(name: object) -> str:
    # Remove spaces and symbols to make column names easier to match.
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        key = _compact(column)
        if key in COLUMN_KEYS:
            renamed[column] = COLUMN_KEYS[key]
    out = df.rename(columns=renamed)
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def read_raw(path=RAW_PATH) -> pd.DataFrame:
    # Read either a CSV file or the original Excel dataset.
    ensure_raw_file(path)
    if path.suffix.lower() == ".csv":
        frame = standardise_columns(pd.read_csv(path))
    else:
        frame = standardise_columns(pd.read_excel(path, header=1, engine="xlrd"))
        if "limit_bal" not in frame.columns:
            frame = standardise_columns(pd.read_excel(path, header=0, engine="xlrd"))
    if "limit_bal" not in frame.columns or "default_next_month" not in frame.columns:
        raise ValueError(f"Unrecognised credit file. Columns start: {list(frame.columns)[:12]}")
    return frame


def _check(name: str, status: str, detail: str) -> dict:
    return {"check_name": name, "status": status, "detail": detail}


def clean_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Recode undocumented categories and drop rows that cannot be used.

    Returns the cleaned customer table (without a split label) and quality checks.
    """
    df = standardise_columns(raw).copy()
    checks: list[dict] = []
    checks.append(_check("rows_read", "pass", f"{len(df):,} rows read before cleaning."))

    # Check that all required dataset columns are available.
    needed = ["customer_id", "limit_bal", "sex", "education", "marriage", "age", *PAY_COLS, *BILL_COLS, *PAMT_COLS, "default_next_month"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after renaming: {missing}")

    # Convert the required columns into numeric values.
    for col in needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicate customer records.
    duplicate_ids = int(df["customer_id"].duplicated().sum())
    checks.append(
        _check(
            "duplicate_ids",
            "pass" if duplicate_ids == 0 else "fail",
            f"{duplicate_ids} duplicate customer ids.",
        )
    )
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # Check and remove rows with missing required values.
    missing_cells = int(df[needed].isna().sum().sum())
    checks.append(
        _check(
            "missing_values",
            "pass" if missing_cells == 0 else "fail",
            f"{missing_cells} missing values in required fields after numeric conversion.",
        )
    )
    df = df.dropna(subset=needed)

    # Replace undocumented education and marriage codes with the "other" category.
    edu_bad = int((~df["education"].isin([1, 2, 3, 4])).sum())
    mar_bad = int((~df["marriage"].isin([1, 2, 3])).sum())
    df["education"] = df["education"].where(df["education"].isin([1, 2, 3, 4]), 4)
    df["marriage"] = df["marriage"].where(df["marriage"].isin([1, 2, 3]), 3)
    checks.append(
        _check(
            "education_recoded",
            "pass",
            f"{edu_bad} undocumented education codes (not 1–4) recoded to 4 (other).",
        )
    )
    checks.append(
        _check(
            "marriage_recoded",
            "pass",
            f"{mar_bad} undocumented marriage codes (not 1–3) recoded to 3 (other).",
        )
    )

    # Keep only the documented sex codes.
    sex_bad = int((~df["sex"].isin([1, 2])).sum())
    checks.append(
        _check(
            "sex_codes",
            "pass" if sex_bad == 0 else "fail",
            f"{sex_bad} rows have a sex code other than 1 or 2.",
        )
    )
    df = df[df["sex"].isin([1, 2])]

    # Check repayment status values against the documented range.
    pay_bad = int((~df[PAY_COLS].isin(list(range(-2, 10)))).sum().sum())
    checks.append(
        _check(
            "pay_status_range",
            "pass" if pay_bad == 0 else "warn",
            f"{pay_bad} repayment-status values fall outside -2 to 9. They are kept and counted as observed.",
        )
    )

    # Remove customers whose credit limit is zero or negative.
    nonpositive_limit = int((df["limit_bal"] <= 0).sum())
    checks.append(
        _check(
            "positive_limit",
            "pass" if nonpositive_limit == 0 else "warn",
            f"{nonpositive_limit} rows with a non-positive credit limit were removed.",
        )
    )
    df = df[df["limit_bal"] > 0]

    # Negative bill amounts are valid credits, so they are kept.
    negative_bills = int((df[BILL_COLS] < 0).sum().sum())
    checks.append(
        _check(
            "negative_bills",
            "pass",
            f"{negative_bills} negative bill amounts (credits) were kept. They are valid in this file.",
        )
    )

    # Check for ages outside the expected range.
    age_odd = int(((df["age"] < 18) | (df["age"] > 100)).sum())
    checks.append(
        _check(
            "age_range",
            "pass" if age_odd == 0 else "warn",
            f"{age_odd} ages fall outside 18–100.",
        )
    )

    # Keep only valid target values: 0 means no default and 1 means default.
    target_bad = int((~df["default_next_month"].isin([0, 1])).sum())
    checks.append(
        _check(
            "target_binary",
            "pass" if target_bad == 0 else "fail",
            f"{target_bad} target values are not 0 or 1.",
        )
    )
    df = df[df["default_next_month"].isin([0, 1])]

    # Add source and split information, then set the correct data types.
    df["source"] = "uci"
    df["data_split"] = "unassigned"
    for col in ["customer_id", "sex", "education", "marriage", "age", *PAY_COLS, "default_next_month"]:
        df[col] = df[col].round().astype(int)
    for col in ["limit_bal", *BILL_COLS, *PAMT_COLS]:
        df[col] = df[col].astype(float)

    # Arrange the final customer table and record data quality results.
    df = df[CUSTOMER_COLS].sort_values("customer_id").reset_index(drop=True)
    default_rate = float(df["default_next_month"].mean()) if len(df) else float("nan")
    full = len(df) == 30000
    checks.append(
        _check(
            "row_count",
            "pass" if full else "warn",
            f"{len(df):,} rows after cleaning. The public file is expected to keep all 30,000 customers.",
        )
    )
    checks.append(
        _check(
            "default_rate",
            "pass",
            f"Historical default rate is {default_rate:.1%} ({int(df['default_next_month'].sum()):,} defaults).",
        )
    )
    return df, checks


def dictionary_frame() -> pd.DataFrame:
    return pd.DataFrame(DICTIONARY, columns=["column_name", "description", "value_notes"])
