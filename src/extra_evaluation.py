# Performs additional model evaluation.
# Checks reliability and compares model performance.

"""Additional evaluation promised in the project specification.

Run after the pipeline:  python -m src.extra_evaluation

It recreates the same 60/20/20 split and the same calibrated models (seed 42),
checks that the recreated test metrics match the stored model_runs table, and then adds:

1. 95% bootstrap confidence intervals for test metrics (1,000 resamples).
2. McNemar's test between the calibrated models' test decisions (Dietterich, 1998).
3. Paired bootstrap of the ROC-AUC difference between the deployed model and each rival.
4. Repeated stratified cross-validation (5 folds x 3 repeats) on the fit split.
5. Permutation importance of the deployed model on the test split.
6. Brier score before and after isotonic calibration on the test split.

Results are written to outputs/extra/*.csv. The database and model file are not changed.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split

from src.config import DB_PATH, MODEL_FEATURES, SEED, TEST_SIZE, VAL_FRACTION_OF_TRAIN, ROOT
from src.features import add_features
from src.modeling import evaluate, make_pipeline, select_threshold
from src.preprocess import clean_frame, read_raw

# Define where the additional evaluation results will be saved.
OUT_DIR = ROOT / "outputs" / "extra"

# These are the three models compared in the project.
MODELS = ["logistic_regression", "decision_tree", "random_forest"]

# Number of bootstrap samples used to calculate confidence intervals.
N_BOOT = 1000


def recreate():
    # Read and clean the original dataset, then generate the model features.
    # This recreates the same prepared data used in the main pipeline.
    customers, _ = clean_frame(read_raw())
    features = add_features(customers)

    # Remove columns that appear in both DataFrames to avoid duplicate columns.
    overlap = [c for c in features.columns if c in customers.columns and c != "customer_id"]
    merged = customers.merge(features.drop(columns=overlap), on="customer_id").reset_index(drop=True)

    # Separate the target variable from the model input features.
    # The target indicates whether a customer defaulted the following month.
    y = merged["default_next_month"].to_numpy(dtype=int)
    x = merged[MODEL_FEATURES].to_numpy(dtype=float)

    # Create the training and test indexes using the same random seed.
    # Stratification keeps the default and non-default proportions similar.
    index = np.arange(len(merged))
    train_idx, test_idx = train_test_split(index, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    # Split the training data again into fitting and validation sets.
    # The validation set is used for calibration and threshold selection.
    fit_idx, val_idx = train_test_split(
        train_idx, test_size=VAL_FRACTION_OF_TRAIN, stratify=y[train_idx], random_state=SEED
    )

    # Store each trained model and its evaluation information.
    fitted = {}
    for name in MODELS:
        # Create and train the selected model using the fitting data.
        pipe = make_pipeline(name)
        pipe.fit(x[fit_idx], y[fit_idx])

        # Get the model's original default probabilities on validation data.
        raw_val = pipe.predict_proba(x[val_idx])[:, 1]

        # Apply isotonic calibration to improve the reliability of probabilities.
        # The calibration is learned from the validation data, not the test data.
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val, y[val_idx])

        # Select the best classification threshold using calibrated validation scores.
        best, _, _ = select_threshold(y[val_idx], iso.predict(raw_val))

        # Generate original and calibrated probabilities for the test data.
        raw_test = pipe.predict_proba(x[test_idx])[:, 1]
        fitted[name] = {
            "pipe": pipe,
            "threshold": float(best["threshold"]),
            "raw_test": raw_test,
            "cal_test": np.clip(iso.predict(raw_test), 0, 1),
        }

    # Return the data splits and all trained models for further evaluation.
    return x, y, fit_idx, val_idx, test_idx, fitted


def metric_set(y, p, t):
    # Calculate the model's evaluation metrics using the supplied threshold.
    # Only the six main performance measures are returned.
    m = evaluate(y, p, t)
    return {k: m[k] for k in ["roc_auc", "pr_auc", "brier", "precision_default", "recall_default", "f1_default"]}


def bootstrap_ci(y, fitted, rng):
    # Calculate 95% confidence intervals for each model's test metrics.
    rows = []
    n = len(y)

    # Generate 1,000 random samples with replacement.
    # The same samples are used for all models to keep comparisons consistent.
    draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]

    for name in MODELS:
        p, t = fitted[name]["cal_test"], fitted[name]["threshold"]

        # Calculate the original metric values for comparison.
        point = metric_set(y, p, t)
        samples = {k: [] for k in point}

        for idx in draws:
            # Skip a sample if it contains only one target class,
            # because some evaluation metrics require both classes.
            if y[idx].min() == y[idx].max():
                continue

            # Calculate the metrics for each bootstrap sample.
            for k, v in metric_set(y[idx], p[idx], t).items():
                samples[k].append(v)

        # Use the 2.5th and 97.5th percentiles as the confidence interval limits.
        for k, v in point.items():
            lo, hi = np.percentile(samples[k], [2.5, 97.5])
            rows.append({"model_name": name, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi})

    return pd.DataFrame(rows), draws


def mcnemar(y, a_pred, b_pred):
    # Compare the correct and incorrect predictions made by two models.
    # McNemar's test focuses on cases where the models disagree.
    a_ok, b_ok = a_pred == y, b_pred == y

    # Count cases where model A is correct and model B is wrong,
    # and cases where model A is wrong and model B is correct.
    n01 = int((a_ok & ~b_ok).sum())  # A right, B wrong
    n10 = int((~a_ok & b_ok).sum())  # A wrong, B right

    # Calculate the chi-square statistic with continuity correction.
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0

    # Calculate the approximate chi-square p-value.
    p_chi = float(chi2.sf(stat, 1))

    # Calculate the exact binomial p-value for the same disagreement counts.
    p_exact = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) else 1.0

    return n01, n10, float(stat), p_chi, p_exact


def main() -> None:
    # Create the output folder if it does not already exist.
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Set a fixed random seed so the evaluation results can be reproduced.
    rng = np.random.default_rng(SEED)

    # Recreate the dataset splits and train the three calibrated models.
    x, y, fit_idx, val_idx, test_idx, fitted = recreate()
    yt = y[test_idx]

    # 0. Check whether the recreated model results match the stored study.
    # Read the original model evaluation results from the SQLite database.
    conn = sqlite3.connect(DB_PATH)
    stored = pd.read_sql("SELECT * FROM model_runs", conn).set_index("model_name")
    conn.close()

    check = []
    for name in MODELS:
        # Recalculate the test metrics for each recreated model.
        m = evaluate(yt, fitted[name]["cal_test"], fitted[name]["threshold"])

        # Compare selected metrics with the values stored in the database.
        for k in ["roc_auc", "recall_default", "precision_default", "threshold", "tp", "fp"]:
            check.append({"model_name": name, "metric": k, "recreated": m[k], "stored": stored.loc[name, k],
                          "abs_diff": abs(float(m[k]) - float(stored.loc[name, k]))})

    # Save the comparison so differences can be checked later.
    check = pd.DataFrame(check)
    check.to_csv(OUT_DIR / "consistency_check.csv", index=False)
    print("Max difference from stored model_runs:", check["abs_diff"].max())

    # 1. Calculate bootstrap confidence intervals for the test metrics.
    ci, draws = bootstrap_ci(yt, fitted, rng)
    ci.to_csv(OUT_DIR / "bootstrap_ci.csv", index=False)

    # 2. Run McNemar's test to compare the prediction decisions of each model pair.
    # Each model uses its own selected classification threshold.
    rows = []
    preds = {n: (fitted[n]["cal_test"] >= fitted[n]["threshold"]).astype(int) for n in MODELS}

    # Define the three model pairs that will be compared.
    pairs = [("random_forest", "logistic_regression"), ("random_forest", "decision_tree"), ("decision_tree", "logistic_regression")]

    for a, b in pairs:
        n01, n10, stat, p_chi, p_exact = mcnemar(yt, preds[a], preds[b])
        rows.append({"model_a": a, "model_b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10,
                     "chi2_cc": stat, "p_chi2": p_chi, "p_exact": p_exact})

    # Save the McNemar test results for all model comparisons.
    pd.DataFrame(rows).to_csv(OUT_DIR / "mcnemar.csv", index=False)

    # 3. Compare the Random Forest ROC-AUC with each competing model.
    # Paired bootstrap uses the same test samples for both models.
    # This makes the comparison fair because both models are evaluated on identical cases.
    rows = []
    for rival in ["logistic_regression", "decision_tree"]:
        diffs = []

        for idx in draws:
            if yt[idx].min() == yt[idx].max():
                continue

            # Calculate the difference in ROC-AUC for each bootstrap sample.
            diffs.append(roc_auc_score(yt[idx], fitted["random_forest"]["cal_test"][idx])
                         - roc_auc_score(yt[idx], fitted[rival]["cal_test"][idx]))

        diffs = np.array(diffs)

        # Calculate the original ROC-AUC difference between the two models.
        point = roc_auc_score(yt, fitted["random_forest"]["cal_test"]) - roc_auc_score(yt, fitted[rival]["cal_test"])

        # Calculate the confidence interval and the proportion of samples
        # where Random Forest achieved a higher ROC-AUC.
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"comparison": f"random_forest - {rival}", "auc_difference": point, "ci_low": lo, "ci_high": hi,
                     "share_of_draws_rf_better": float((diffs > 0).mean())})

    pd.DataFrame(rows).to_csv(OUT_DIR / "paired_auc_difference.csv", index=False)

    # 4. Perform repeated stratified cross-validation on the fitting data only.
    # Five folds are repeated three times, giving 15 ROC-AUC scores per model.
    rows = []
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

    for name in MODELS:
        scores = cross_val_score(make_pipeline(name), x[fit_idx], y[fit_idx], cv=rcv, scoring="roc_auc", n_jobs=1)

        # Store the average, variation, lowest and highest ROC-AUC scores.
        rows.append({"model_name": name, "folds": len(scores), "auc_mean": scores.mean(), "auc_std": scores.std(),
                     "auc_min": scores.min(), "auc_max": scores.max()})

    pd.DataFrame(rows).to_csv(OUT_DIR / "repeated_cv.csv", index=False)

    # 5. Measure how much each feature contributes to Random Forest performance.
    # Permutation importance checks how ROC-AUC changes when a feature is shuffled.
    perm = permutation_importance(fitted["random_forest"]["pipe"], x[test_idx], yt, scoring="roc_auc",
                                  n_repeats=10, random_state=SEED, n_jobs=1)

    # Save the average ROC-AUC decrease and its variation for each feature.
    # Features with larger decreases are more important to the model.
    pd.DataFrame({"feature": MODEL_FEATURES, "auc_drop_mean": perm.importances_mean,
                  "auc_drop_std": perm.importances_std}).sort_values("auc_drop_mean", ascending=False) \
        .to_csv(OUT_DIR / "permutation_importance.csv", index=False)

    # 6. Compare Brier scores before and after isotonic calibration.
    # A lower Brier score indicates that predicted probabilities are more reliable.
    rows = []
    for name in MODELS:
        rows.append({"model_name": name,
                     "brier_uncalibrated": brier_score_loss(yt, fitted[name]["raw_test"]),
                     "brier_calibrated": brier_score_loss(yt, fitted[name]["cal_test"]),
                     "mean_predicted_uncalibrated": float(fitted[name]["raw_test"].mean()),
                     "mean_predicted_calibrated": float(fitted[name]["cal_test"].mean()),
                     "observed_rate": float(yt.mean())})

    # Save the calibration comparison for all three models.
    pd.DataFrame(rows).to_csv(OUT_DIR / "calibration_effect.csv", index=False)

    print(f"Wrote results to {OUT_DIR}")


# Run the additional evaluation when this file is executed directly.
if __name__ == "__main__":
    main()
