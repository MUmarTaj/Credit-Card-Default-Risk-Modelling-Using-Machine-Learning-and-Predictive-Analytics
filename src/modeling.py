# Trains and evaluates the machine learning models.
# Selects the best model and decision threshold.

"""Train a small set of classifiers, calibrate them, and pick a cost-based threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DEPLOYED_COST_FN,
    DEPLOYED_COST_FP,
    EDU_LABELS,
    MAR_LABELS,
    MIN_RECALL,
    MODEL_FEATURES,
    SEED,
    SEX_LABELS,
    TEST_SIZE,
    VAL_FRACTION_OF_TRAIN,
)
from src.features import protected_matrix


# Store the main settings used for each model.
PARAM_NOTES = {
    "logistic_regression": "Standardised inputs, class_weight balanced, C=1, lbfgs.",
    "decision_tree": "max_depth 5, min_samples_leaf 80, class_weight balanced.",
    "random_forest": "100 trees, max_depth 10, min_samples_leaf 20, class_weight balanced_subsample.",
    "baseline": "Predicts the fit-set default rate for every customer and never flags a default.",
}


def make_pipeline(name: str) -> Pipeline:
    # Select the machine learning algorithm and its settings.
    if name == "logistic_regression":
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=SEED,
        )
    elif name == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=80,
            class_weight="balanced",
            random_state=SEED,
        )
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=SEED,
        )
    else:
        raise ValueError(name)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def risk_tier(probability: float, threshold: float) -> str:
    # Convert the predicted probability into a simple risk category.
    if probability >= threshold:
        return "High"
    if probability >= threshold / 2:
        return "Medium"
    return "Low"


def select_threshold(
    y_true,
    proba,
    cost_fn: float = DEPLOYED_COST_FN,
    cost_fp: float = DEPLOYED_COST_FP,
    min_recall: float = MIN_RECALL,
) -> tuple[dict, pd.DataFrame, str]:
    """Pick a probability cut on one dataset.

    Among cuts with default recall at or above `min_recall`, choose the lowest
    expected cost. Cost is cost_fn * missed defaults + cost_fp * false alarms.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)

    # Test different probability thresholds.
    candidates = np.round(np.arange(0.02, 0.99, 0.01), 2)
    rows = []
    for threshold in candidates:
        pred = proba >= threshold
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum())
        tn = int((~pred & (y_true == 0)).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "expected_cost": float(cost_fn * fn + cost_fp * fp),
            }
        )
    frame = pd.DataFrame(rows)

    # Choose the lowest-cost threshold that meets the minimum recall.
    eligible = frame[frame["recall"] >= min_recall - 1e-12]
    if len(eligible):
        eligible = eligible.sort_values(
            ["expected_cost", "precision", "threshold"],
            ascending=[True, False, False],
        )
        best = eligible.iloc[0]
        rule = (
            f"Lowest expected cost on the validation split among thresholds "
            f"with default recall at least {min_recall:.0%} "
            f"(missed default costs {cost_fn:g}, false alarm costs {cost_fp:g})."
        )
    else:
        ordered = frame.sort_values(["recall", "expected_cost"], ascending=[False, True])
        best = ordered.iloc[0]
        rule = (
            f"No threshold reached default recall {min_recall:.0%}. "
            "Using the cut with the highest recall."
        )
    return best.to_dict(), frame, rule


def evaluate(y_true, proba, threshold: float) -> dict:
    # Calculate model performance using the selected threshold.
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = proba >= threshold
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    tn = int((~pred & (y_true == 0)).sum())
    precision = precision_score(y_true, pred, zero_division=0)
    recall = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "precision_default": float(precision),
        "recall_default": float(recall),
        "f1_default": float(f1),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _importances(name: str, pipe: Pipeline) -> pd.DataFrame:
    # Extract the importance of each feature from the trained model.
    clf = pipe.named_steps["clf"]
    if name == "logistic_regression":
        signed = clf.coef_.ravel()
        importance = np.abs(signed)
        kind = "standardised coefficient"
    else:
        signed = np.full(len(MODEL_FEATURES), np.nan)
        importance = clf.feature_importances_
        kind = "gini importance"
    return pd.DataFrame(
        {
            "model_name": name,
            "feature": MODEL_FEATURES,
            "importance": importance.astype(float),
            "signed": signed.astype(float),
            "kind": kind,
        }
    )


def _calibration_bins(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    # Group predicted probabilities to compare them with actual default rates.
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    try:
        categories = pd.qcut(proba, q=n_bins, duplicates="drop")
    except ValueError:
        categories = pd.Series(["all"] * len(proba))
    frame = pd.DataFrame({"y": y_true, "p": proba, "bin": pd.Series(categories).to_numpy()})
    rows = []
    for _, part in frame.groupby("bin", observed=True):
        rows.append(
            {
                "mean_predicted": float(part["p"].mean()),
                "fraction_positive": float(part["y"].mean()),
                "n": int(len(part)),
            }
        )
    out = pd.DataFrame(rows).sort_values("mean_predicted").reset_index(drop=True)
    out.insert(0, "bin_id", out.index)
    return out


def _age_band(age: pd.Series) -> pd.Series:
    # Group customer ages into bands for fairness analysis.
    return pd.cut(
        age,
        bins=[0, 25, 30, 35, 40, 50, 200],
        labels=["25 and under", "26–30", "31–35", "36–40", "41–50", "51 and over"],
        right=True,
    )


def _group_rows(attribute: str, labels: pd.Series, y_true, proba, pred) -> list[dict]:
    # Calculate model results separately for each customer group.
    rows = []
    frame = pd.DataFrame({"label": labels.astype(str), "y": y_true, "p": proba, "pred": pred})
    for label, part in frame.groupby("label"):
        if label in {"nan", "NaN"}:
            continue
        positives = part["y"] == 1
        negatives = ~positives
        recall = float(part.loc[positives, "pred"].mean()) if positives.any() else None
        fpr = float(part.loc[negatives, "pred"].mean()) if negatives.any() else None
        rows.append(
            {
                "attribute": attribute,
                "group_name": label,
                "n": int(len(part)),
                "defaults": int(positives.sum()),
                "default_rate": float(part["y"].mean()),
                "avg_score": float(part["p"].mean()),
                "flag_rate": float(part["pred"].mean()),
                "default_recall": recall,
                "false_positive_rate": fpr,
            }
        )
    return rows


def _error_profiles(customers: pd.DataFrame, y_true, pred) -> pd.DataFrame:
    # Identify correct predictions and the two types of prediction errors.
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(int)
    outcome = np.full(len(y_true), "TN", dtype=object)
    outcome[(pred == 1) & (y_true == 1)] = "TP"
    outcome[(pred == 1) & (y_true == 0)] = "FP"
    outcome[(pred == 0) & (y_true == 1)] = "FN"
    frame = customers.copy()
    frame["outcome"] = outcome
    rows = []
    labels = {
        "TP": "Flagged and defaulted",
        "FN": "Missed default",
        "FP": "False alarm",
        "TN": "Not flagged and paid",
    }
    for code, title in labels.items():
        part = frame[frame["outcome"] == code]
        rows.append(
            {
                "outcome": title,
                "n": int(len(part)),
                "mean_limit": float(part["limit_bal"].mean()) if len(part) else None,
                "mean_late_count": float(part["late_count"].mean()) if len(part) else None,
                "mean_util": float(part["util_recent_raw"].mean()) if len(part) else None,
                "mean_age": float(part["age"].mean()) if len(part) else None,
                "share_female": float((part["sex"] == 2).mean()) if len(part) else None,
            }
        )
    return pd.DataFrame(rows)


def score_features(features: pd.DataFrame, artifact: dict) -> np.ndarray:
    # Use the saved model and calibration to calculate default probabilities.
    matrix = features[artifact["features"]].to_numpy(dtype=float)
    raw = artifact["pipeline"].predict_proba(matrix)[:, 1]
    calibrated = artifact["isotonic"].predict(raw)
    return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)


def run_study(customers: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Fit the models. The test split is not used to choose the model or the threshold."""
    # Combine customer information with the calculated model features.
    overlap = [col for col in features.columns if col in customers.columns and col != "customer_id"]
    merged = customers.merge(features.drop(columns=overlap), on="customer_id", how="inner").reset_index(drop=True)
    y = merged["default_next_month"].to_numpy(dtype=int)
    x = merged[MODEL_FEATURES].to_numpy(dtype=float)
    index = np.arange(len(merged))

    # Split the data into training, validation and test sets.
    train_idx, test_idx = train_test_split(
        index, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    fit_idx, val_idx = train_test_split(
        train_idx,
        test_size=VAL_FRACTION_OF_TRAIN,
        stratify=y[train_idx],
        random_state=SEED,
    )
    split = np.full(len(merged), "train_fit", dtype=object)
    split[val_idx] = "validation"
    split[test_idx] = "test"
    merged["data_split"] = split

    # Set up cross-validation and the models to compare.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    runs = []
    fitted = {}
    model_names = ["logistic_regression", "decision_tree", "random_forest"]

    base_rate = float(y[fit_idx].mean())
    # A constant score does not rank anyone. The classifier always predicts "no default".
    base_test = np.full(len(test_idx), base_rate)
    runs.append(
        {
            "model_name": "baseline",
            "cv_auc_mean": 0.5,
            "cv_auc_std": 0.0,
            "roc_auc": 0.5,
            "pr_auc": float(y[test_idx].mean()),
            "brier": float(brier_score_loss(y[test_idx], base_test)),
            "precision_default": 0.0,
            "recall_default": 0.0,
            "f1_default": 0.0,
            "threshold": 1.0,
            "tp": 0,
            "fp": 0,
            "tn": int((y[test_idx] == 0).sum()),
            "fn": int((y[test_idx] == 1).sum()),
            "selected": 0,
            "notes": PARAM_NOTES["baseline"],
        }
    )

    importance_frames = []
    for name in model_names:
        print(f"Training {name}...", flush=True)
        pipe = make_pipeline(name)
        scores = cross_val_score(
            pipe, x[fit_idx], y[fit_idx], cv=cv, scoring="roc_auc", n_jobs=1
        )
        pipe.fit(x[fit_idx], y[fit_idx])
        raw_val = pipe.predict_proba(x[val_idx])[:, 1]

        # Calibrate predicted probabilities using the validation data.
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(raw_val, y[val_idx])
        cal_val = isotonic.predict(raw_val)

        # Select a threshold using validation data, then evaluate on the test data.
        best, _, rule = select_threshold(y[val_idx], cal_val)
        cal_test = isotonic.predict(pipe.predict_proba(x[test_idx])[:, 1])
        metrics = evaluate(y[test_idx], cal_test, best["threshold"])
        runs.append(
            {
                "model_name": name,
                "cv_auc_mean": float(scores.mean()),
                "cv_auc_std": float(scores.std()),
                "selected": 0,
                "notes": PARAM_NOTES[name] + " " + rule,
                **metrics,
            }
        )
        fitted[name] = {
            "pipeline": pipe,
            "isotonic": isotonic,
            "cal_val": cal_val,
            "rule": rule,
            "cv_auc_mean": float(scores.mean()),
        }
        importance_frames.append(_importances(name, pipe))

    # Select the model with the highest average cross-validation ROC-AUC.
    candidates = [row for row in runs if row["model_name"] != "baseline"]
    winner_name = max(candidates, key=lambda row: row["cv_auc_mean"])["model_name"]
    for row in runs:
        row["selected"] = int(row["model_name"] == winner_name)

    winner = fitted[winner_name]
    raw_all = winner["pipeline"].predict_proba(x)[:, 1]
    cal_all = np.clip(winner["isotonic"].predict(raw_all), 0.0, 1.0)
    threshold = float(next(row["threshold"] for row in runs if row["model_name"] == winner_name))
    predictions = pd.DataFrame(
        {
            "customer_id": merged["customer_id"].to_numpy(),
            "model_name": winner_name,
            "probability": cal_all,
            "threshold": threshold,
            "predicted_default": (cal_all >= threshold).astype(int),
            "risk_tier": [risk_tier(float(p), threshold) for p in cal_all],
        }
    )

    # Prepare test-set predictions for fairness and error analysis.
    test_customers = merged.iloc[test_idx].reset_index(drop=True)
    test_proba = cal_all[test_idx]
    test_pred = (test_proba >= threshold).astype(int)
    fairness_rows = []
    fairness_rows += _group_rows("Sex", test_customers["sex"].map(SEX_LABELS), y[test_idx], test_proba, test_pred)
    fairness_rows += _group_rows(
        "Education", test_customers["education"].map(EDU_LABELS), y[test_idx], test_proba, test_pred
    )
    fairness_rows += _group_rows(
        "Marital status", test_customers["marriage"].map(MAR_LABELS), y[test_idx], test_proba, test_pred
    )
    fairness_rows += _group_rows("Age band", _age_band(test_customers["age"]), y[test_idx], test_proba, test_pred)

    # Compare different costs for missed defaults and false alarms.
    cost_rows = []
    for ratio in (1.0, 3.0, 5.0):
        best, _, _ = select_threshold(
            y[val_idx], winner["cal_val"], cost_fn=ratio, cost_fp=1.0, min_recall=MIN_RECALL
        )
        cost_rows.append(
            {
                "cost_ratio": f"{ratio:g}:1",
                "threshold": best["threshold"],
                "precision_default": best["precision"],
                "recall_default": best["recall"],
                "fp": int(best["fp"]),
                "fn": int(best["fn"]),
                "expected_cost": best["expected_cost"],
            }
        )

    # Compare performance with a separate model that also includes protected attributes.
    print("Comparing a model that also sees protected attributes...", flush=True)
    protected_x, _ = protected_matrix(merged, merged)
    side = make_pipeline(winner_name)
    side.fit(protected_x[fit_idx], y[fit_idx])
    side_auc = float(roc_auc_score(y[test_idx], side.predict_proba(protected_x[test_idx])[:, 1]))
    deployed_auc = float(next(row["roc_auc"] for row in runs if row["model_name"] == winner_name))

    # Store reference values to help explain customer scores.
    reference = pd.DataFrame(
        [
            {"feature": "late_count", "label": "Late months in six", "median": float(merged["late_count"].median()), "p75": float(merged["late_count"].quantile(0.75))},
            {"feature": "max_delay", "label": "Worst repayment status", "median": float(merged["max_delay"].median()), "p75": float(merged["max_delay"].quantile(0.75))},
            {"feature": "util_recent_raw", "label": "Recent bill / limit", "median": float(merged["util_recent_raw"].median()), "p75": float(merged["util_recent_raw"].quantile(0.75))},
            {"feature": "pay_ratio_recent_raw", "label": "Recorded payment relative to the same-month statement amount", "median": float(merged["pay_ratio_recent_raw"].median()), "p75": float(merged["pay_ratio_recent_raw"].quantile(0.75))},
            {"feature": "limit_bal", "label": "Credit limit", "median": float(merged["limit_bal"].median()), "p75": float(merged["limit_bal"].quantile(0.75))},
        ]
    )

    # Save the selected model, calibration method and project results.
    artifact = {
        "pipeline": winner["pipeline"],
        "isotonic": winner["isotonic"],
        "threshold": threshold,
        "features": list(MODEL_FEATURES),
        "model_name": winner_name,
        "rule": winner["rule"],
    }
    meta = {
        "selected_model": winner_name,
        "threshold": f"{threshold:.2f}",
        "threshold_rule": winner["rule"],
        "test_auc": f"{deployed_auc:.4f}",
        "test_auc_with_protected": f"{side_auc:.4f}",
        "auc_target": "0.75",
        "meets_auc_target": "yes" if deployed_auc >= 0.75 else "no",
        "min_recall": f"{MIN_RECALL:.2f}",
        "cost_fn": f"{DEPLOYED_COST_FN:g}",
        "cost_fp": f"{DEPLOYED_COST_FP:g}",
        "n_rows": str(len(merged)),
        "n_fit": str(len(fit_idx)),
        "n_validation": str(len(val_idx)),
        "n_test": str(len(test_idx)),
        "default_rate": f"{float(y.mean()):.6f}",
        "seed": str(SEED),
        "baseline_rate": f"{base_rate:.6f}",
    }
    return {
        "splits": merged[["customer_id", "data_split"]],
        "runs": pd.DataFrame(runs),
        "predictions": predictions,
        "importance": pd.concat(importance_frames, ignore_index=True),
        "fairness": pd.DataFrame(fairness_rows),
        "error_profiles": _error_profiles(test_customers, y[test_idx], test_pred),
        "calibration": _calibration_bins(y[test_idx], test_proba),
        "costs": pd.DataFrame(cost_rows),
        "reference": reference,
        "artifact": artifact,
        "meta": meta,
    }
