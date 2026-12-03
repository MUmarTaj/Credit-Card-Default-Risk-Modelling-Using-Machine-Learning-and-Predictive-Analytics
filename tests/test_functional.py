"""Scripted functional test cases (FT-01 to FT-40).

These run against the built study (data/credit.db and data/model.joblib), so run
`python -m src.pipeline` first. Cases that save a fictional profile work on a temporary
copy of the database, so the built study is never changed.

Groups: A data and record fidelity, B model and stored predictions, C scoring and saved
cases, D filters and reports, E dashboard pages (Streamlit AppTest).
"""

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

pytestmark = pytest.mark.skipif(not (DB_PATH.exists() and MODEL_PATH.exists()), reason="study not built")


@pytest.fixture(scope="module")
def db():
    conn = sqlite3.connect(DB_PATH)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def view(db):
    return pd.read_sql("SELECT * FROM customer_view", db)


@pytest.fixture(scope="module")
def artifact():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def raw_file():
    return standardise_columns(read_raw(RAW_PATH))


@pytest.fixture()
def temp_db(tmp_path):
    path = tmp_path / "copy.db"
    shutil.copy(DB_PATH, path)
    conn = connect(path)
    yield conn
    conn.close()


def _profile(pay_status=0, sex=2, age=34, education=2, marriage=2):
    row = {"customer_id": 0, "limit_bal": 200000.0, "sex": sex, "education": education, "marriage": marriage,
           "age": age, "default_next_month": None, "source": "manual", "data_split": "manual"}
    for i in range(1, 7):
        row[f"pay_{i}"] = pay_status
        row[f"bill_amt{i}"] = 42000.0
        row[f"pay_amt{i}"] = 42000.0 if pay_status <= 0 else 2000.0
    return row


def _score(row, artifact):
    return float(score_features(add_features(pd.DataFrame([row])), artifact)[0])


# ---------------------------------------------------------------- A. data and record fidelity
def test_ft01_customers_table_has_all_public_rows(db):
    assert db.execute("SELECT COUNT(*) FROM customers WHERE source='uci'").fetchone()[0] == 30000


def test_ft02_default_count_matches_public_file(db, raw_file):
    stored = db.execute("SELECT SUM(default_next_month) FROM customers WHERE source='uci'").fetchone()[0]
    assert stored == int(raw_file["default_next_month"].sum()) == 6636


def test_ft03_splits_are_60_20_20_and_stratified(db):
    rows = dict(db.execute("SELECT data_split, COUNT(*) FROM customers GROUP BY data_split").fetchall())
    assert rows == {"train_fit": 18000, "validation": 6000, "test": 6000}
    rates = [r[0] for r in db.execute("SELECT AVG(default_next_month) FROM customers GROUP BY data_split")]
    assert max(rates) - min(rates) < 0.001


def test_ft04_every_customer_has_one_feature_row_and_one_prediction(db):
    assert db.execute("SELECT COUNT(*) FROM features").fetchone()[0] == 30000
    assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 30000
    orphans = db.execute("SELECT COUNT(*) FROM predictions p LEFT JOIN customers c USING(customer_id) WHERE c.customer_id IS NULL").fetchone()[0]
    assert orphans == 0


def test_ft05_record_fidelity_stored_values_equal_source_file(db, raw_file):
    stored = pd.read_sql("SELECT * FROM customers WHERE source='uci'", db).set_index("customer_id")
    source = raw_file.set_index("customer_id")
    cols = ["limit_bal", "age", "sex", *PAY_COLS, *BILL_COLS, *PAMT_COLS, "default_next_month"]
    diff = (stored[cols].astype(float) - source.loc[stored.index, cols].astype(float)).abs().to_numpy().max()
    assert diff == 0


def test_ft06_pay0_column_stored_as_most_recent_month(raw_file):
    original = read_raw(RAW_PATH)
    assert "pay_1" in raw_file.columns and "pay_0" not in raw_file.columns
    assert (original["pay_1"].to_numpy() == raw_file["pay_1"].to_numpy()).all()


def test_ft07_undocumented_codes_recoded(db):
    edu = {r[0] for r in db.execute("SELECT DISTINCT education FROM customers")}
    mar = {r[0] for r in db.execute("SELECT DISTINCT marriage FROM customers")}
    assert edu <= {1, 2, 3, 4} and mar <= {1, 2, 3}
    details = dict(db.execute("SELECT check_name, detail FROM quality_checks").fetchall())
    assert details["education_recoded"].startswith("345") and details["marriage_recoded"].startswith("54")


def test_ft08_stored_features_recompute_from_stored_customers(db):
    customers = pd.read_sql("SELECT * FROM customers ORDER BY customer_id", db)
    stored = pd.read_sql("SELECT * FROM features ORDER BY customer_id", db)
    again = add_features(customers)
    assert np.allclose(stored[MODEL_FEATURES].to_numpy(), again[MODEL_FEATURES].to_numpy())


def test_ft09_quality_checks_stored_with_no_failures(db):
    rows = db.execute("SELECT status FROM quality_checks").fetchall()
    assert len(rows) == 13 and all(r[0] != "fail" for r in rows)


def test_ft10_data_dictionary_covers_every_customer_column(db):
    names = {r[0] for r in db.execute("SELECT column_name FROM data_dictionary")}
    customer_cols = {r[1] for r in db.execute("PRAGMA table_info(customers)")}
    assert customer_cols <= names and len(names) == 27


# ---------------------------------------------------------------- B. model and stored predictions
def test_ft11_one_selected_model_with_highest_cv_auc(db):
    runs = pd.read_sql("SELECT * FROM model_runs", db)
    assert runs["selected"].sum() == 1
    assert runs.loc[runs["selected"] == 1, "model_name"].iloc[0] == runs.loc[runs["cv_auc_mean"].idxmax(), "model_name"]


def test_ft12_deployed_model_meets_auc_target(db):
    meta = dict(db.execute("SELECT key, value FROM study_meta").fetchall())
    assert float(meta["test_auc"]) >= 0.75 and meta["meets_auc_target"] == "yes"


def test_ft13_stored_scores_reproduce_from_model_file(view, artifact):
    sample = view[view["source"] == "uci"].sample(500, random_state=1)
    rescored = score_features(sample, artifact)
    assert np.allclose(rescored, sample["probability"].to_numpy())


def test_ft14_flags_and_tiers_follow_the_threshold(view):
    t = view["score_threshold"].iloc[0]
    assert ((view["probability"] >= t).astype(int) == view["predicted_default"]).all()
    assert (view.apply(lambda r: risk_tier(r["probability"], t), axis=1) == view["risk_tier"]).all()


def test_ft15_test_confusion_counts_match_model_runs(db, view):
    run = pd.read_sql("SELECT * FROM model_runs WHERE selected=1", db).iloc[0]
    test = view[view["data_split"] == "test"]
    tp = int(((test["predicted_default"] == 1) & (test["default_next_month"] == 1)).sum())
    fp = int(((test["predicted_default"] == 1) & (test["default_next_month"] == 0)).sum())
    fn = int(((test["predicted_default"] == 0) & (test["default_next_month"] == 1)).sum())
    assert (tp, fp, fn) == (run["tp"], run["fp"], run["fn"])


def test_ft16_validation_recall_meets_the_60_percent_floor(view):
    val = view[view["data_split"] == "validation"]
    recall = val.loc[val["default_next_month"] == 1, "predicted_default"].mean()
    assert recall >= 0.60


def test_ft17_cost_ratio_table_and_deployed_ratio(db):
    costs = pd.read_sql("SELECT * FROM cost_thresholds", db).set_index("cost_ratio")
    meta = dict(db.execute("SELECT key, value FROM study_meta").fetchall())
    assert list(costs.index) == ["1:1", "3:1", "5:1"]
    assert abs(costs.loc["5:1", "threshold"] - float(meta["threshold"])) < 1e-9


def test_ft18_deployed_model_does_not_use_protected_attributes(artifact):
    assert {"sex", "age", "education", "marriage"}.isdisjoint(artifact["features"])


def test_ft19_calibration_and_fairness_tables_cover_the_test_split(db):
    assert db.execute("SELECT SUM(n) FROM calibration_bins").fetchone()[0] == 6000
    for attribute, total in db.execute("SELECT attribute, SUM(n) FROM fairness GROUP BY attribute"):
        assert total == 6000, attribute


def test_ft20_five_hypotheses_stored_with_tests(db):
    rows = pd.read_sql("SELECT * FROM hypotheses", db)
    assert len(rows) == 5 and rows["p_value"].notna().all() and rows["conclusion"].str.len().gt(0).all()


# ---------------------------------------------------------------- C. scoring and saved cases
def test_ft21_late_history_scores_higher_than_clean_history(artifact):
    assert _score(_profile(pay_status=2), artifact) > _score(_profile(pay_status=0), artifact)


def test_ft22_protected_attributes_do_not_change_the_score(artifact):
    base = _score(_profile(), artifact)
    assert _score(_profile(sex=1, age=60, education=3, marriage=1), artifact) == base


def test_ft23_presets_rank_as_expected(artifact):
    import app

    def preset_row(name):
        p = dict(app.PRESETS["Keeps up"]) | dict(app.PRESETS[name])
        row = {"customer_id": 0, "limit_bal": float(p["limit_bal"]), "sex": 2, "education": 2, "marriage": 2,
               "age": int(p["age"]), "default_next_month": None, "source": "manual", "data_split": "manual"}
        for i in range(1, 7):
            row[f"pay_{i}"] = int(p.get(f"pay_{i}", p["pay_1"]))
            row[f"bill_amt{i}"] = float(p.get(f"bill_amt{i}", p["bill_amt1"]))
            row[f"pay_amt{i}"] = float(p.get(f"pay_amt{i}", p["pay_amt1"]))
        return row

    assert _score(preset_row("Falling behind"), artifact) > _score(preset_row("Keeps up"), artifact)


def test_ft24_saved_case_gets_first_manual_id_and_no_outcome(temp_db, artifact):
    row = _profile()
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()
    new_id = insert_manual(temp_db, row, feats, 0.42, artifact["threshold"], artifact["model_name"])
    stored = read_sql(temp_db, "SELECT * FROM customer_view WHERE customer_id = ?", [new_id]).iloc[0]
    assert new_id == 100001 and stored["source"] == "manual" and pd.isna(stored["default_next_month"])


def test_ft25_second_saved_case_gets_next_id(temp_db, artifact):
    row = _profile()
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()
    first = insert_manual(temp_db, row, feats, 0.10, artifact["threshold"], artifact["model_name"])
    second = insert_manual(temp_db, row, feats, 0.10, artifact["threshold"], artifact["model_name"])
    assert second == first + 1


def test_ft26_saved_case_retrieved_with_identical_values(temp_db, artifact):
    row = _profile(pay_status=1)
    feats = add_features(pd.DataFrame([row])).iloc[0].to_dict()
    prob = _score(row, artifact)
    new_id = insert_manual(temp_db, row, feats, prob, artifact["threshold"], artifact["model_name"])
    stored = read_sql(temp_db, "SELECT * FROM customer_view WHERE customer_id = ?", [new_id]).iloc[0]
    for col in ["limit_bal", *PAY_COLS, *BILL_COLS, *PAMT_COLS]:
        assert float(stored[col]) == float(row[col]), col
    assert abs(stored["probability"] - prob) < 1e-12


def test_ft27_saved_case_tier_matches_rule(temp_db, artifact):
    t = artifact["threshold"]
    feats = add_features(pd.DataFrame([_profile()])).iloc[0].to_dict()
    for prob, tier in [(t + 0.01, "High"), (t * 0.75, "Medium"), (t * 0.25, "Low")]:
        new_id = insert_manual(temp_db, _profile(), feats, prob, t, artifact["model_name"])
        assert temp_db.execute("SELECT risk_tier FROM predictions WHERE customer_id=?", (new_id,)).fetchone()[0] == tier


def test_ft28_saved_cases_do_not_change_historical_rows(temp_db, artifact):
    before = temp_db.execute("SELECT COUNT(*), SUM(default_next_month) FROM customers WHERE source='uci'").fetchone()
    feats = add_features(pd.DataFrame([_profile()])).iloc[0].to_dict()
    insert_manual(temp_db, _profile(), feats, 0.2, artifact["threshold"], artifact["model_name"])
    after = temp_db.execute("SELECT COUNT(*), SUM(default_next_month) FROM customers WHERE source='uci'").fetchone()
    assert tuple(before) == tuple(after)


# ---------------------------------------------------------------- D. filters and reports
def _filtered(db, where, params):
    return read_sql(db, f"SELECT * FROM customer_view WHERE {where}", params)


def test_ft29_filter_female_test_split_matches_pandas(db, view):
    got = _filtered(db, "sex IN (?) AND data_split IN (?)", [2, "test"])
    assert len(got) == len(view[(view["sex"] == 2) & (view["data_split"] == "test")])


def test_ft30_filter_high_tier_defaulters_matches_pandas(db, view):
    got = _filtered(db, "risk_tier IN (?) AND (default_next_month = 1)", ["High"])
    assert len(got) == len(view[(view["risk_tier"] == "High") & (view["default_next_month"] == 1)])


def test_ft31_age_and_limit_range_filters(db, view):
    got = _filtered(db, "age BETWEEN ? AND ? AND limit_bal BETWEEN ? AND ?", [25, 30, 50000, 100000])
    expect = view[view["age"].between(25, 30) & view["limit_bal"].between(50000, 100000)]
    assert len(got) == len(expect) > 0


def test_ft32_no_outcome_selected_returns_nothing(db):
    assert len(_filtered(db, "age BETWEEN ? AND ? AND 0 = 1", [18, 100])) == 0


def test_ft33_id_lookup_is_parameterised(db):
    assert len(read_sql(db, "SELECT * FROM customer_view WHERE customer_id = ?", ["1 OR 1=1"])) == 0
    assert len(read_sql(db, "SELECT * FROM customer_view WHERE customer_id = ?", [1])) == 1


def test_ft34_csv_report_has_expected_columns_and_rows(db):
    export = read_sql(db, """SELECT customer_id, limit_bal, age, sex, education, marriage, data_split,
        default_next_month, probability, risk_tier, late_count, util_recent_raw FROM customer_view
        WHERE data_split IN (?) ORDER BY customer_id""", ["test"])
    csv = export.to_csv(index=False)
    assert csv.splitlines()[0].startswith("customer_id,limit_bal") and len(csv.splitlines()) == 6001


# ---------------------------------------------------------------- E. dashboard pages
def _page(name):
    from streamlit.testing.v1 import AppTest

    def script(page_name):
        import app

        conn, meta, runs, artifact = app.require_study()
        args = {"page_overview": (conn, meta, runs), "page_customers": (conn,), "page_score": (conn, artifact),
                "page_models": (conn, meta, runs), "page_fairness": (conn, runs), "page_data": (conn, meta)}
        getattr(app, page_name)(*args[page_name])

    at = AppTest.from_function(script, args=(name,), default_timeout=60)
    return at.run()


@pytest.mark.parametrize("page", ["page_overview", "page_customers", "page_score", "page_models", "page_fairness", "page_data"])
def test_ft35_to_ft40_each_dashboard_page_renders_without_error(page):
    at = _page(page)
    assert not at.exception, at.exception


def test_ft41_overview_reports_target_met_with_no_warning():
    at = _page("page_overview")
    assert len(at.warning) == 0
    assert any("0.775" in m.value for m in at.markdown)


def test_ft42_customer_filter_changes_match_count():
    at = _page("page_customers")
    before = [m.value for m in at.markdown if "customers match" in m.value][0]
    tier = [w for w in at.multiselect if w.label == "Risk tier"][0]
    tier.set_value(["High"]).run()
    after = [m.value for m in at.markdown if "customers match" in m.value][0]
    assert before != after and "2,912" not in before


def test_ft43_falling_behind_preset_raises_the_estimate():
    at = _page("page_score")
    first = [m.value for m in at.markdown if "Estimated probability" in m.value][0]
    [b for b in at.button if b.label == "Falling behind"][0].click().run()
    second = [m.value for m in at.markdown if "Estimated probability" in m.value][0]

    def pct(text):
        import re
        return float(re.search(r'class="big">([0-9.]+)', text).group(1))

    assert pct(second) > pct(first)
