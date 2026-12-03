"""Paths, seeds, and the feature list shared by training and the dashboard."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "default_of_credit_card_clients.xls"
DB_PATH = DATA_DIR / "credit.db"
MODEL_PATH = DATA_DIR / "model.joblib"

SEED = 42
TEST_SIZE = 0.20
VAL_FRACTION_OF_TRAIN = 0.25  # 20% of all rows
MIN_RECALL = 0.60
DEPLOYED_COST_FN = 5.0
DEPLOYED_COST_FP = 1.0
COST_RATIOS = (1.0, 3.0, 5.0)

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)

# Inputs to every deployed model. Sex, education, marriage, and age are stored
# for description and fairness checks, and are not in this list.
MODEL_FEATURES = [
    "log_limit",
    "pay_1",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "late_count",
    "max_delay",
    "mean_pay_status",
    "util_recent",
    "util_mean",
    "util_max",
    "pay_ratio_recent",
    "pay_ratio_mean",
    "bill_trend",
    "payment_trend",
]

PAY_COLS = ["pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
BILL_COLS = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]
PAMT_COLS = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]

CUSTOMER_COLS = [
    "customer_id",
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
    *PAY_COLS,
    *BILL_COLS,
    *PAMT_COLS,
    "default_next_month",
    "source",
    "data_split",
]

FEATURE_COLS = ["customer_id", *MODEL_FEATURES, "util_recent_raw", "pay_ratio_recent_raw"]

SEX_LABELS = {1: "Male", 2: "Female"}
EDU_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Other"}
MODEL_LABELS = {
    "baseline": "Majority-class baseline",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
}

# Original file months, oldest to newest: April 2005 … September 2005.
HISTORY_MONTHS = ["Apr 2005", "May 2005", "Jun 2005", "Jul 2005", "Aug 2005", "Sep 2005"]
