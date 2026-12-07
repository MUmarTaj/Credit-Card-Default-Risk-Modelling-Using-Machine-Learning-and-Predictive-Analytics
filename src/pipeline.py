# Runs the complete project pipeline.
# Prepares data, trains models and saves the results.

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
    # Read the original UCI credit card dataset and prepare it for modelling.
    print("Reading the UCI file...", flush=True)
    raw = read_raw()
    customers, checks = clean_frame(raw)

    # Create additional features from the cleaned customer information.
    features = add_features(customers)
    print(f"Clean rows: {len(customers):,}", flush=True)

    # Train and evaluate the candidate machine learning models.
    study = run_study(customers, features)

    # Add the train, validation and test split information to each customer.
    customers = customers.drop(columns=["data_split"]).merge(study["splits"], on="customer_id")

    # Keep only the calculated features that are not already in the customer data.
    # This avoids duplicate columns when the two DataFrames are combined.
    feature_only = features.drop(
        columns=[col for col in features.columns if col in customers.columns and col != "customer_id"]
    )

    # Combine customer information and calculated features for hypothesis testing.
    described = customers.merge(feature_only, on="customer_id")
    hypotheses = evaluate_hypotheses(described)

    # Add build information and the Scikit-learn version to the study results.
    # This helps record which software version was used to create the model.
    study["predictions"]["created_at"] = "study build"
    study["meta"]["sklearn_version"] = sklearn.__version__

    # Convert the model metadata into a DataFrame so it can be stored in SQLite.
    meta = pd.DataFrame({"key": list(study["meta"].keys()), "value": [str(v) for v in study["meta"].values()]})

    print("Writing SQLite and the model file...", flush=True)

    # Make sure the database folder exists before creating the database.
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Remove the previous database so the new build starts with fresh results.
    if DB_PATH.exists():
        DB_PATH.unlink()

    # Open the database connection and rebuild its tables.
    conn = connect(DB_PATH)
    try:
        rebuild(conn)

        # Save the cleaned customer data and calculated features.
        write_table(conn, "customers", customers)
        write_table(conn, "features", features)

        # Save model performance results and customer predictions.
        write_table(conn, "model_runs", study["runs"])
        write_table(conn, "predictions", study["predictions"])

        # Store data quality checks and the data dictionary.
        write_table(conn, "quality_checks", pd.DataFrame(checks))
        write_table(conn, "data_dictionary", dictionary_frame())

        # Store statistical hypothesis test results.
        write_table(conn, "hypotheses", pd.DataFrame(hypotheses))

        # Store additional model evaluation results for the dashboard.
        write_table(conn, "feature_importance", study["importance"])
        write_table(conn, "fairness", study["fairness"])
        write_table(conn, "error_profiles", study["error_profiles"])
        write_table(conn, "calibration_bins", study["calibration"])
        write_table(conn, "cost_thresholds", study["costs"])
        write_table(conn, "driver_reference", study["reference"])

        # Save study settings and information about the model.
        write_table(conn, "study_meta", meta)

        # Create a combined customer view for easier dashboard queries.
        create_view(conn)
        conn.commit()

    finally:
        # Close the database connection even if an error occurs while saving.
        conn.close()

    # Save the selected trained model to a file for later use by the dashboard.
    joblib.dump(study["artifact"], MODEL_PATH, compress=3)

    # Display the selected model and its main test results.
    winner = study["meta"]["selected_model"]
    print(
        f"Deployed {winner}. Test AUC {study['meta']['test_auc']}. "
        f"Target met: {study['meta']['meets_auc_target']}. "
        f"Threshold {study['meta']['threshold']}.",
        flush=True,
    )

    # Print a comparison of the candidate models and their evaluation scores.
    print(study["runs"][["model_name", "cv_auc_mean", "roc_auc", "recall_default", "precision_default", "selected"]].to_string(index=False))


def main() -> None:
    # Start the complete database and model-building process.
    build()


# Run the build function when this file is executed directly.
if __name__ == "__main__":
    main()
