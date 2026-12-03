"""Build the database and the deployed model from the public credit file."""

from __future__ import annotations

import joblib
import pandas as pd
import sklearn

from src.config import DB_PATH, MODEL_PATH
from src.database import connect, create_view, rebuild, write_table
from src.features import add_features
from src.hypotheses import evaluate_hypotheses
from src.modeling import run_study
from src.preprocess import clean_frame, dictionary_frame, read_raw


def build() -> None:
    print("Reading the UCI file...", flush=True)
    raw = read_raw()
    customers, checks = clean_frame(raw)
    features = add_features(customers)
    print(f"Clean rows: {len(customers):,}", flush=True)

    study = run_study(customers, features)
    customers = customers.drop(columns=["data_split"]).merge(study["splits"], on="customer_id")
    feature_only = features.drop(
        columns=[col for col in features.columns if col in customers.columns and col != "customer_id"]
    )
    described = customers.merge(feature_only, on="customer_id")
    hypotheses = evaluate_hypotheses(described)

    study["predictions"]["created_at"] = "study build"
    study["meta"]["sklearn_version"] = sklearn.__version__
    meta = pd.DataFrame({"key": list(study["meta"].keys()), "value": [str(v) for v in study["meta"].values()]})

    print("Writing SQLite and the model file...", flush=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = connect(DB_PATH)
    try:
        rebuild(conn)
        write_table(conn, "customers", customers)
        write_table(conn, "features", features)
        write_table(conn, "model_runs", study["runs"])
        write_table(conn, "predictions", study["predictions"])
        write_table(conn, "quality_checks", pd.DataFrame(checks))
        write_table(conn, "data_dictionary", dictionary_frame())
        write_table(conn, "hypotheses", pd.DataFrame(hypotheses))
        write_table(conn, "feature_importance", study["importance"])
        write_table(conn, "fairness", study["fairness"])
        write_table(conn, "error_profiles", study["error_profiles"])
        write_table(conn, "calibration_bins", study["calibration"])
        write_table(conn, "cost_thresholds", study["costs"])
        write_table(conn, "driver_reference", study["reference"])
        write_table(conn, "study_meta", meta)
        create_view(conn)
        conn.commit()
    finally:
        conn.close()

    joblib.dump(study["artifact"], MODEL_PATH, compress=3)
    winner = study["meta"]["selected_model"]
    print(
        f"Deployed {winner}. Test AUC {study['meta']['test_auc']}. "
        f"Target met: {study['meta']['meets_auc_target']}. "
        f"Threshold {study['meta']['threshold']}.",
        flush=True,
    )
    print(study["runs"][["model_name", "cv_auc_mean", "roc_auc", "recall_default", "precision_default", "selected"]].to_string(index=False))


def main() -> None:
    build()


if __name__ == "__main__":
    main()
