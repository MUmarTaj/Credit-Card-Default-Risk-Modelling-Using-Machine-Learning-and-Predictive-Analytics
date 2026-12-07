# Stores the main project settings and configuration.
# Used by other files to access common settings.

"""Paths, seeds, and the feature list shared by training and the dashboard."""

from pathlib import Path

# Main project folder
ROOT = Path(__file__).resolve().parents[1]

# Locations of the dataset, database and saved model
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "default_of_credit_card_clients.xls"
DB_PATH = DATA_DIR / "credit.db"
MODEL_PATH = DATA_DIR / "model.joblib"

# Random seed keeps results reproducible
SEED = 42

# Data splitting settings
TEST_SIZE = 0.20
VAL_FRACTION_OF_TRAIN = 0.25  # 20% of all rows

# Minimum recall and prediction error costs
MIN_RECALL = 0.60
DEPLOYED_COST_FN = 5.0
DEPLOYED_COST_FP = 1.0
COST_RATIOS = (1.0, 3.0, 5.0)

# Original dataset download link
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
    "default%20of%20credit%20card%20clients.xls"
)

# Features used by the machine learning models.
# Protected attributes are excluded from model inputs.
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

# Payment history columns
PAY_COLS = ["pay_1", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

# Monthly bill columns
BILL_COLS = ["bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6"]

# Monthly payment amount columns
PAMT_COLS = ["pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6"]

# Main customer information stored in the project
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

# Feature table columns
FEATURE_COLS = ["customer_id", *MODEL_FEATURES, "util_recent_raw", "pay_ratio_recent_raw"]

# Labels used to display customer information on the dashboard
SEX_LABELS = {1: "Male", 2: "Female"}
EDU_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MAR_LABELS = {1: "Married", 2: "Single", 3: "Other"}

# Friendly names for the machine learning models
MODEL_LABELS = {
    "baseline": "Majority-class baseline",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
}

# Six months of customer repayment history
HISTORY_MONTHS = ["Apr 2005", "May 2005", "Jun 2005", "Jul 2005", "Aug 2005", "Sep 2005"]
