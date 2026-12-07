# Tests the complete application workflow.
# Checks that the main features work correctly.

"""Scripted functional test cases (FT-01 to FT-43).

These tests run against the built study (data/credit.db and data/model.joblib),
so run `python -m src.pipeline` first. Cases that save a fictional profile work
on a temporary copy of the database, so the built study is never changed.

Groups: A data and record fidelity, B model and stored predictions,
C scoring and saved cases, D filters and reports, E dashboard pages.
"""

# Run these tests with: python -m pytest -v tests/test_functional.py

from __future__ import annotations

import shutil
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH, MODEL_PATH, MODEL_FEATURES, PAY_COLS, BILL_COLS, PAMT_COLS, RAW_PATH
from src.database import connect, insert_manual, read_sql
from src.features import add_features
from src.modeling import risk_tier, score_features
from src.preprocess import clean_frame, read_raw, standardise_columns


# Skip the functional tests when the database or trained model has not been built.
pytestmark = pytest.mark.skipif(
    not (DB_PATH.exists() and MODEL_PATH.exists()),
    reason="study not built"
)


# ---------------------------------------------------------------- A. Shared test fixtures
# ----------------------------------------------------------------

# Open the built database once for all tests in this module.
@pytest.fixture(scope="module")
def db():
    conn = sqlite3.connect(DB_PATH)
    yield conn
    conn.close()


# Load the customer view once so multiple tests can reuse the same data.
@pytest.fixture(scope="module")
def view(db):
    return pd.read_sql("SELECT * FROM customer_view", db)


# Load the trained model artifact for prediction-related tests.
@pytest.fixture(scope="module")
def artifact():
    return joblib.load(MODEL_PATH)


# Read and standardise the original public dataset.
@pytest.fixture(scope="module")
def raw_file():
    return standardise_columns(read_raw(RAW_PATH))


# Create a temporary copy of the database for tests that save fictional cases.
# This prevents test records from changing the original study database.
@pytest.fixture()
def temp_db(tmp_path):
    path = tmp_path / "copy.db"
    shutil.copy(DB_PATH, path)
    conn = connect(path)
    yield conn
    conn.close()


# Create a fictional customer profile with six months of repayment history.
def _profile(pay_status=0, sex=2, age=34, education=2, marriage=2):
    row = {
        "customer_id": 0,
        "limit_bal": 200000.0,
        "sex": sex,
        "education": education,
        "marriage": marriage,
        "age": age,
        "default_next_month": None,
        "source": "manual",
        "data_split": "manual"
    }

    # Populate repayment status, bill and payment values for all six months.
    for i in range(1, 7):
        row[f"pay_{i}"] = pay_status
        row[f"bill_amt{i}"] = 42000.0
        row[f"pay_amt{i}"] = 42000.0 if pay_status <= 0 else 2000.0

    return row


# Calculate the default probability for a single customer profile.
def _score(row, artifact):
    return float(score_features(add_features(pd.DataFrame([row])), artifact)[0])


# ---------------------------------------------------------------- A. Data and record fidelity
# ----------------------------------------------------------------

# FT-01: Check that all 30,000 public customer records exist in the database.
def test_ft01_customers_table_has_all_public_rows(db):
    assert db.execute(
        "SELECT COUNT(*) FROM customers WHERE source='uci'"
    ).fetchone()[0] == 30000


# FT-02: Confirm that the stored number of defaults matches the original dataset.
def test_ft02_default_count_matches_public_file(db, raw_file):
    stored = db.execute(
        "SELECT SUM(default_next_month) FROM customers WHERE source='uci'"
    ).fetchone()[0]

    # Compare the database total with the total calculated from the source file.
    assert stored == int(raw_file["default_next_month"].sum()) == 6636


# FT-03: Check the 60/20/20 data split and confirm that default rates are similar.
def test_ft03_splits_are_60_20_20_and_stratified(db):
    rows = dict(
        db.execute(
            "SELECT data_split, COUNT(*) FROM customers GROUP BY data_split"
        ).fetchall()
    )

    # Confirm the expected number of customers in each dataset split.
    assert rows == {"train_fit": 18000, "validation": 6000, "test": 6000}

    # Check that stratification keeps the default rates close across all splits.
    rates = [
        r[0] for r in db.execute(
            "SELECT AVG(default_next_month) FROM customers GROUP BY data_split"
        )
    ]
    assert max(rates) - min(rates) < 0.001


# FT-04: Verify that every customer has one feature record and one prediction.
def test_ft04_every_customer_has_one_feature_row_and_one_prediction(db):
    assert db.execute("SELECT COUNT(*) FROM features").fetchone()[0] == 30000
    assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 30000

    # Find predictions that do not have a matching customer record.
    orphans = db.execute(
        "SELECT COUNT(*) FROM predictions p "
        "LEFT JOIN customers c USING(customer_id) "
        "WHERE c.customer_id IS NULL"
    ).fetchone()[0]

    assert orphans == 0


# FT-05: Check that stored customer values exactly match the original source file.
def test_ft05_record_fidelity_stored_values_equal_source_file(db, raw_file):
    stored = pd.read_sql(
        "SELECT * FROM customers WHERE source='uci'", db
    ).set_index("customer_id")

    source = raw_file.set_index("customer_id")

    # Compare the original customer information, repayment history and outcome.
    cols = [
        "limit_bal", "age", "sex",
        *PAY_COLS, *BILL_COLS, *PAMT_COLS,
        "default_next_month"
    ]

    diff = (
        stored[cols].astype(float)
        - source.loc[stored.index, cols].astype(float)
    ).abs().to_numpy().max()

    # A zero difference means the stored values have not changed.
    assert diff == 0


# FT-06: Confirm that the original PAY_0 field is represented as pay_1.
def test_ft06_pay0_column_stored_as_most_recent_month(raw_file):
    original = read_raw(RAW_PATH)

    # Check that the standardised dataset uses pay_1 instead of pay_0.
    assert "pay_1" in raw_file.columns and "pay_0" not in raw_file.columns

    # Confirm that the original repayment values have been preserved.
    assert (
        original["pay_1"].to_numpy() == raw_file["pay_1"].to_numpy()
    ).all()


# FT-07: Check that undocumented education and marriage codes are recoded.
def test_ft07_undocumented_codes_recoded(db):
    edu = {
        r[0] for r in db.execute(
            "SELECT DISTINCT education FROM customers"
        )
    }
    mar = {
        r[0] for r in db.execute(
            "SELECT DISTINCT marriage FROM customers"
        )
    }

    # Only the accepted education and marital-status codes should remain.
    assert edu <= {1, 2, 3, 4} and mar <= {1, 2, 3}

    # Check the quality-check details for the recorded recoding operations.
    details = dict(
        db.execute("SELECT check_name, detail FROM quality_checks").fetchall()
    )
    assert details["education_recoded"].startswith("345")
    assert details["marriage_recoded"].startswith("54")


# FT-08: Recalculate features and compare them with the stored feature records.
def test_ft08_stored_features_recompute_from_stored_customers(db):
    customers = pd.read_sql(
        "SELECT * FROM customers ORDER BY customer_id", db
    )
    stored = pd.read_sql(
        "SELECT * FROM features ORDER BY customer_id", db
    )

    # Rebuild the derived features from the original customer records.
    again = add_features(customers)

    # Check that all model features match the stored values.
    assert np.allclose(
        stored[MODEL_FEATURES].to_numpy(),
        again[MODEL_FEATURES].to_numpy()
    )


# FT-09: Confirm that all quality checks are stored without failures.
def test_ft09_quality_checks_stored_with_no_failures(db):
    rows = db.execute("SELECT status FROM quality_checks").fetchall()

    # There should be 13 checks, and none should have a failed status.
    assert len(rows) == 13 and all(r[0] != "fail" for r in rows)


# FT-10: Check that the data dictionary includes every customer-table column.
def test_ft10_data_dictionary_covers_every_customer_column(db):
    names = {
        r[0] for r in db.execute(
            "SELECT column_name FROM data_dictionary"
        )
    }

    customer_cols = {
        r[1] for r in db.execute("PRAGMA table_info(customers)")
    }

    # Confirm that all customer fields are documented and the dictionary has 27 entries.
    assert customer_cols <= names and len(names) == 27


# ---------------------------------------------------------------- B. Model and stored predictions
# ----------------------------------------------------------------

# FT-11: Verify that one model is selected and it has the highest cross-validation AUC.
def test_ft11_one_selected_model_with_highest_cv_auc(db):
    runs = pd.read_sql("SELECT * FROM model_runs", db)

    assert runs["selected"].sum() == 1

    # Compare the selected model with the model having the maximum CV AUC.
    assert (
        runs.loc[runs["selected"] == 1, "model_name"].iloc[0]
        == runs.loc[runs["cv_auc_mean"].idxmax(), "model_name"]
    )


# FT-12: Check that the deployed model reaches the required ROC-AUC target.
def test_ft12_deployed_model_meets_auc_target(db):
    meta = dict(db.execute("SELECT key, value FROM study_meta").fetchall())

    # The test AUC must be at least 0.75 and the target status must be yes.
    assert float(meta["test_auc"]) >= 0.75
    assert meta["meets_auc_target"] == "yes"


# FT-13: Recalculate predictions and compare them with the stored probabilities.
def test_ft13_stored_scores_reproduce_from_model_file(view, artifact):
    # Select 500 public customer records using a fixed random seed.
    sample = view[view["source"] == "uci"].sample(500, random_state=1)

    # Generate new probabilities using the saved model.
    rescored = score_features(sample, artifact)

    # Check that the recalculated scores match the database values.
    assert np.allclose(rescored, sample["probability"].to_numpy())


# FT-14: Confirm that prediction flags and risk tiers follow the selected threshold.
def test_ft14_flags_and_tiers_follow_the_threshold(view):
    t = view["score_threshold"].iloc[0]

    # A probability at or above the threshold should be flagged as default risk.
    assert (
        (view["probability"] >= t).astype(int)
        == view["predicted_default"]
    ).all()

    # Check that every stored risk tier follows the risk-tier function.
    assert (
        view.apply(lambda r: risk_tier(r["probability"], t), axis=1)
        == view["risk_tier"]
    ).all()


# FT-15: Check that test-set confusion matrix counts match the model results.
def test_ft15_test_confusion_counts_match_model_runs(db, view):
    run = pd.read_sql(
        "SELECT * FROM model_runs WHERE selected=1", db
    ).iloc[0]

    test = view[view["data_split"] == "test"]

    # Count correctly flagged defaults, false alarms and missed defaults.
    tp = int(
        ((test["predicted_default"] == 1) & (test["default_next_month"] == 1)).sum()
    )
    fp = int(
        ((test["predicted_default"] == 1) & (test["default_next_month"] == 0)).sum()
    )
    fn = int(
        ((test["predicted_default"] == 0) & (test["default_next_month"] == 1)).sum()
    )

    # Compare the calculated counts with the selected model's stored results.
    assert (tp, fp, fn) == (run["tp"], run["fp"], run["fn"])


# FT-16: Verify that default recall on the validation split is at least 60%.
def test_ft16_validation_recall_meets_the_60_percent_floor(view):
    val = view[view["data_split"] == "validation"]

    # Calculate the proportion of actual defaulters correctly flagged.
    recall = val.loc[
        val["default_next_month"] == 1, "predicted_default"
    ].mean()

    assert recall >= 0.60


# FT-17: Check the cost-ratio options and the deployed threshold.
def test_ft17_cost_ratio_table_and_deployed_ratio(db):
    costs = pd.read_sql(
        "SELECT * FROM cost_thresholds", db
    ).set_index("cost_ratio")

    meta = dict(db.execute("SELECT key, value FROM study_meta").fetchall())

    # Confirm that all three cost ratios are available.
    assert list(costs.index) == ["1:1", "3:1", "5:1"]

    # The deployed threshold should match the threshold in the 5:1 cost row.
    assert abs(
        costs.loc["5:1", "threshold"] - float(meta["threshold"])
    ) < 1e-9


# FT-18: Confirm that protected attributes are excluded from model inputs.
def test_ft18_deployed_model_does_not_use_protected_attributes(artifact):
    assert {
        "sex", "age", "education", "marriage"
    }.isdisjoint(artifact["features"])


# FT-19: Check that calibration and fairness results cover all test records.
def test_ft19_calibration_and_fairness_tables_cover_the_test_split(db):
    # Calibration bins should represent all 6,000 test customers.
    assert db.execute(
        "SELECT SUM(n) FROM calibration_bins"
    ).fetchone()[0] == 6000

    # Each fairness attribute should also cover the complete test split.
    for attribute, total in db.execute(
        "SELECT attribute, SUM(n) FROM fairness GROUP BY attribute"
    ):
        assert total == 6000, attribute


# FT-20: Confirm that all five hypothesis tests have valid results.
def test_ft20_five_hypotheses_stored_with_tests(db):
    rows = pd.read_sql("SELECT * FROM hypotheses", db)

    # Each hypothesis should have a p-value and a non-empty conclusion.
    assert (
        len(rows) == 5
        and rows["p_value"].notna().all()
        and rows["conclusion"].str.len().gt(0).all()
    )


# ---------------------------------------------------------------- C. Scoring and saved cases
# ----------------------------------------------------------------

# FT-21: Check that a customer with repeated late payments receives a higher score.
def test_ft21_late_history_scores_higher_than_clean_history(artifact):
    assert (
        _score(_profile(pay_status=2), artifact)
        > _score(_profile(pay_status=0), artifact)
    )


# FT-22: Verify that changing protected attributes does not change the prediction.
def test_ft22_protected_attributes_do_not_change_the_score(artifact):
    base = _score(_profile(), artifact)

    # Change sex, age, education and marital status while keeping other inputs the same.
    assert _score(
        _profile(sex=1, age=60, education=3, marriage=1), artifact
    ) == base


# FT-23: Check that the Falling behind preset receives a higher estimate.
def test_ft23_presets_rank_as_expected(artifact):
    import app

    # Convert a dashboard preset into the customer-row format used by the model.
    def preset_row(name):
        p = dict(app.PRESETS["Keeps up"]) | dict(app.PRESETS[name])

        row = {
            "customer_id": 0,
            "limit_bal": float(p["limit_bal"]),
            "sex": 2,
            "education": 2,
            "marriage": 2,
            "age": int(p["age"]),
            "default_next_month": None,
            "source": "manual",
            "data_split": "manual"
        }

        # Fill the six-month history using preset values or the latest month as defaults.
        for i in range(1, 7):
            row[f"pay_{i}"] = int(p.get(f"pay_{i}", p["pay_1"]))
            row[f"bill_amt{i}"] = float(p.get(f"bill_amt{i}", p["bill_amt1"]))
            row[f"pay_amt{i}"] = float(p.get(f"pay_amt{i}", p["pay_amt1"]))

        return row

    # The higher-risk preset should produce a higher estimated default probability.
    assert (
        _score(preset_row("Falling behind"), artifact)
        > _score(preset_row("Keeps up"), artifact)
    )


# FT-24: Check that the first saved fictional case receives ID 100001 and has no outcome.
def test_ft24_saved_case_gets_first_manual_id_and_no_outcome(temp_db, artifact):
    row = _profile()
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()

    # Save the fictional customer in the temporary database.
    new_id = insert_manual(
        temp_db, row, feats, 0.42,
        artifact["threshold"], artifact["model_name"]
    )

    # Retrieve the saved record and check its ID, source and outcome.
    stored = read_sql(
        temp_db,
        "SELECT * FROM customer_view WHERE customer_id = ?",
        [new_id]
    ).iloc[0]

    assert (
        new_id == 100001
        and stored["source"] == "manual"
        and pd.isna(stored["default_next_month"])
    )


# FT-25: Verify that each additional fictional case receives the next available ID.
def test_ft25_second_saved_case_gets_next_id(temp_db, artifact):
    row = _profile()
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()

    # Save two fictional cases in sequence.
    first = insert_manual(
        temp_db, row, feats, 0.10,
        artifact["threshold"], artifact["model_name"]
    )
    second = insert_manual(
        temp_db, row, feats, 0.10,
        artifact["threshold"], artifact["model_name"]
    )

    # The second ID should be exactly one greater than the first.
    assert second == first + 1


# FT-26: Check that a saved fictional case retains its original input values.
def test_ft26_saved_case_retrieved_with_identical_values(temp_db, artifact):
    row = _profile(pay_status=1)
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()
    prob = _score(row, artifact)

    # Save the customer using the probability calculated by the model.
    new_id = insert_manual(
        temp_db, row, feats, prob,
        artifact["threshold"], artifact["model_name"]
    )

    stored = read_sql(
        temp_db,
        "SELECT * FROM customer_view WHERE customer_id = ?",
        [new_id]
    ).iloc[0]

    # Compare the saved credit limit and six-month history with the original input.
    for col in ["limit_bal", *PAY_COLS, *BILL_COLS, *PAMT_COLS]:
        assert float(stored[col]) == float(row[col]), col

    # Check that the stored probability matches the model output.
    assert abs(stored["probability"] - prob) < 1e-12


# FT-27: Verify that saved risk tiers follow the configured threshold rules.
def test_ft27_saved_case_tier_matches_rule(temp_db, artifact):
    t = artifact["threshold"]
    feats = add_features(pd.DataFrame([_profile()])).iloc[0].to_dict()

    # Test probabilities above, near and below the threshold.
    for prob, tier in [(t + 0.01, "High"), (t * 0.75, "Medium"), (t * 0.25, "Low")]:
        new_id = insert_manual(
            temp_db, _profile(), feats, prob, t, artifact["model_name"]
        )

        # Check the risk tier stored in the predictions table.
        assert temp_db.execute(
            "SELECT risk_tier FROM predictions WHERE customer_id=?",
            (new_id,)
        ).fetchone()[0] == tier


# FT-28: Confirm that saving a fictional case does not alter historical records.
def test_ft28_saved_cases_do_not_change_historical_rows(temp_db, artifact):
    # Record the original number of public customers and defaults.
    before = temp_db.execute(
        "SELECT COUNT(*), SUM(default_next_month) "
        "FROM customers WHERE source='uci'"
    ).fetchone()

    feats = add_features(pd.DataFrame([_profile()])).iloc[0].to_dict()

    # Insert a fictional case into the temporary database.
    insert_manual(
        temp_db, _profile(), feats, 0.2,
        artifact["threshold"], artifact["model_name"]
    )

    # Read the historical totals again after inserting the fictional case.
    after = temp_db.execute(
        "SELECT COUNT(*), SUM(default_next_month) "
        "FROM customers WHERE source='uci'"
    ).fetchone()

    # The public dataset totals must remain unchanged.
    assert tuple(before) == tuple(after)


# ---------------------------------------------------------------- D. Filters and reports
# ----------------------------------------------------------------

# Run a filtered SQL query against the customer view.
def _filtered(db, where, params):
    return read_sql(
        db,
        f"SELECT * FROM customer_view WHERE {where}",
        params
    )


# FT-29: Compare the female test-split SQL filter with the equivalent pandas filter.
def test_ft29_filter_female_test_split_matches_pandas(db, view):
    got = _filtered(
        db,
        "sex IN (?) AND data_split IN (?)",
        [2, "test"]
    )

    # Both filtering methods should return the same number of records.
    assert len(got) == len(
        view[(view["sex"] == 2) & (view["data_split"] == "test")]
    )


# FT-30: Check that the high-risk defaulter filter matches pandas results.
def test_ft30_filter_high_tier_defaulters_matches_pandas(db, view):
    got = _filtered(
        db,
        "risk_tier IN (?) AND (default_next_month = 1)",
        ["High"]
    )

    expected = view[
        (view["risk_tier"] == "High")
        & (view["default_next_month"] == 1)
    ]

    assert len(got) == len(expected)


# FT-31: Verify that age and credit-limit range filters return the expected records.
def test_ft31_age_and_limit_range_filters(db, view):
    got = _filtered(
        db,
        "age BETWEEN ? AND ? AND limit_bal BETWEEN ? AND ?",
        [25, 30, 50000, 100000]
    )

    expect = view[
        view["age"].between(25, 30)
        & view["limit_bal"].between(50000, 100000)
    ]

    # The SQL and pandas filters should match and return at least one record.
    assert len(got) == len(expect) > 0


# FT-32: Check that selecting no valid outcome returns an empty result.
def test_ft32_no_outcome_selected_returns_nothing(db):
    assert len(
        _filtered(db, "age BETWEEN ? AND ? AND 0 = 1", [18, 100])
    ) == 0


# FT-33: Verify that customer ID lookups use safe parameterised SQL queries.
def test_ft33_id_lookup_is_parameterised(db):
    # SQL-like text should be treated as a value, not as executable SQL.
    assert len(
        read_sql(
            db,
            "SELECT * FROM customer_view WHERE customer_id = ?",
            ["1 OR 1=1"]
        )
    ) == 0

    # A valid customer ID should return its matching record.
    assert len(
        read_sql(
            db,
            "SELECT * FROM customer_view WHERE customer_id = ?",
            [1]
        )
    ) == 1


# FT-34: Check that the CSV report contains the expected columns and test records.
def test_ft34_csv_report_has_expected_columns_and_rows(db):
    export = read_sql(
        db,
        """SELECT customer_id, limit_bal, age, sex, education, marriage, data_split,
        default_next_month, probability, risk_tier, late_count, util_recent_raw
        FROM customer_view
        WHERE data_split IN (?) ORDER BY customer_id""",
        ["test"]
    )

    # Convert the exported data into CSV text.
    csv = export.to_csv(index=False)

    # Confirm the expected column names and 6,000 test records plus the header.
    assert (
        csv.splitlines()[0].startswith("customer_id,limit_bal")
        and len(csv.splitlines()) == 6001
    )


# ---------------------------------------------------------------- E. Dashboard pages
# ----------------------------------------------------------------

# Run a selected dashboard page using Streamlit's AppTest framework.
def _page(name):
    from streamlit.testing.v1 import AppTest

    # Call the requested dashboard page with its required arguments.
    def script(page_name):
        import app

        conn, meta, runs, artifact = app.require_study()

        # Map each dashboard page to the information it needs.
        args = {
            "page_overview": (conn, meta, runs),
            "page_customers": (conn,),
            "page_score": (conn, artifact),
            "page_models": (conn, meta, runs),
            "page_fairness": (conn, runs),
            "page_data": (conn, meta)
        }

        getattr(app, page_name)(*args[page_name])

    # Create and run the Streamlit test app for the requested page.
    at = AppTest.from_function(
        script,
        args=(name,),
        default_timeout=60
    )
    return at.run()


# FT-35 to FT-40: Check that every dashboard page renders without an exception.
@pytest.mark.parametrize(
    "page",
    [
        "page_overview",
        "page_customers",
        "page_score",
        "page_models",
        "page_fairness",
        "page_data"
    ]
)
def test_ft35_to_ft40_each_dashboard_page_renders_without_error(page):
    at = _page(page)
    assert not at.exception, at.exception


# FT-41: Confirm that the overview page reports the expected AUC without warnings.
def test_ft41_overview_reports_target_met_with_no_warning():
    at = _page("page_overview")

    # There should be no warning messages on the overview page.
    assert len(at.warning) == 0

    # Confirm that the displayed AUC value is 0.775.
    assert any("0.775" in m.value for m in at.markdown)


# FT-42: Check that changing the risk-tier filter changes the customer count.
def test_ft42_customer_filter_changes_match_count():
    at = _page("page_customers")

    # Capture the customer count before changing the filter.
    before = [
        m.value for m in at.markdown if "customers match" in m.value
    ][0]

    # Find the risk-tier filter and select only High-risk customers.
    tier = [
        w for w in at.multiselect if w.label == "Risk tier"
    ][0]
    tier.set_value(["High"]).run()

    # Capture the updated customer count after applying the filter.
    after = [
        m.value for m in at.markdown if "customers match" in m.value
    ][0]

    # The filter should change the result count.
    assert before != after and "2,912" not in before


# FT-43: Confirm that the Falling behind preset increases the estimated probability.
def test_ft43_falling_behind_preset_raises_the_estimate():
    at = _page("page_score")

    # Read the initial estimated probability displayed on the scoring page.
    first = [
        m.value for m in at.markdown if "Estimated probability" in m.value
    ][0]

    # Select the Falling behind preset and run the dashboard again.
    [
        b for b in at.button if b.label == "Falling behind"
    ][0].click().run()

    # Read the updated probability after applying the preset.
    second = [
        m.value for m in at.markdown if "Estimated probability" in m.value
    ][0]

    # Extract the numeric percentage from the score-card HTML.
    def pct(text):
        import re
        return float(
            re.search(r'class="big">([0-9.]+)', text).group(1)
        )

    # The Falling behind profile should have a higher estimated probability.
    assert pct(second) > pct(first)
