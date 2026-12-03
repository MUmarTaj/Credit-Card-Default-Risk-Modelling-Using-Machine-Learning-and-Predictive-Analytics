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

OUT_DIR = ROOT / "outputs" / "extra"
MODELS = ["logistic_regression", "decision_tree", "random_forest"]
N_BOOT = 1000


def recreate():
    customers, _ = clean_frame(read_raw())
    features = add_features(customers)
    overlap = [c for c in features.columns if c in customers.columns and c != "customer_id"]
    merged = customers.merge(features.drop(columns=overlap), on="customer_id").reset_index(drop=True)
    y = merged["default_next_month"].to_numpy(dtype=int)
    x = merged[MODEL_FEATURES].to_numpy(dtype=float)
    index = np.arange(len(merged))
    train_idx, test_idx = train_test_split(index, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    fit_idx, val_idx = train_test_split(
        train_idx, test_size=VAL_FRACTION_OF_TRAIN, stratify=y[train_idx], random_state=SEED
    )
    fitted = {}
    for name in MODELS:
        pipe = make_pipeline(name)
        pipe.fit(x[fit_idx], y[fit_idx])
        raw_val = pipe.predict_proba(x[val_idx])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val, y[val_idx])
        best, _, _ = select_threshold(y[val_idx], iso.predict(raw_val))
        raw_test = pipe.predict_proba(x[test_idx])[:, 1]
        fitted[name] = {
            "pipe": pipe,
            "threshold": float(best["threshold"]),
            "raw_test": raw_test,
            "cal_test": np.clip(iso.predict(raw_test), 0, 1),
        }
    return x, y, fit_idx, val_idx, test_idx, fitted


def metric_set(y, p, t):
    m = evaluate(y, p, t)
    return {k: m[k] for k in ["roc_auc", "pr_auc", "brier", "precision_default", "recall_default", "f1_default"]}


def bootstrap_ci(y, fitted, rng):
    rows = []
    n = len(y)
    draws = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    for name in MODELS:
        p, t = fitted[name]["cal_test"], fitted[name]["threshold"]
        point = metric_set(y, p, t)
        samples = {k: [] for k in point}
        for idx in draws:
            if y[idx].min() == y[idx].max():
                continue
            for k, v in metric_set(y[idx], p[idx], t).items():
                samples[k].append(v)
        for k, v in point.items():
            lo, hi = np.percentile(samples[k], [2.5, 97.5])
            rows.append({"model_name": name, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows), draws


def mcnemar(y, a_pred, b_pred):
    a_ok, b_ok = a_pred == y, b_pred == y
    n01 = int((a_ok & ~b_ok).sum())  # A right, B wrong
    n10 = int((~a_ok & b_ok).sum())  # A wrong, B right
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    p_chi = float(chi2.sf(stat, 1))
    p_exact = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) else 1.0
    return n01, n10, float(stat), p_chi, p_exact


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    x, y, fit_idx, val_idx, test_idx, fitted = recreate()
    yt = y[test_idx]

    # 0. Consistency with the stored study
    conn = sqlite3.connect(DB_PATH)
    stored = pd.read_sql("SELECT * FROM model_runs", conn).set_index("model_name")
    conn.close()
    check = []
    for name in MODELS:
        m = evaluate(yt, fitted[name]["cal_test"], fitted[name]["threshold"])
        for k in ["roc_auc", "recall_default", "precision_default", "threshold", "tp", "fp"]:
            check.append({"model_name": name, "metric": k, "recreated": m[k], "stored": stored.loc[name, k],
                          "abs_diff": abs(float(m[k]) - float(stored.loc[name, k]))})
    check = pd.DataFrame(check)
    check.to_csv(OUT_DIR / "consistency_check.csv", index=False)
    print("Max difference from stored model_runs:", check["abs_diff"].max())

    # 1. Bootstrap confidence intervals
    ci, draws = bootstrap_ci(yt, fitted, rng)
    ci.to_csv(OUT_DIR / "bootstrap_ci.csv", index=False)

    # 2. McNemar between every pair of calibrated models at their own thresholds
    rows = []
    preds = {n: (fitted[n]["cal_test"] >= fitted[n]["threshold"]).astype(int) for n in MODELS}
    pairs = [("random_forest", "logistic_regression"), ("random_forest", "decision_tree"), ("decision_tree", "logistic_regression")]
    for a, b in pairs:
        n01, n10, stat, p_chi, p_exact = mcnemar(yt, preds[a], preds[b])
        rows.append({"model_a": a, "model_b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10,
                     "chi2_cc": stat, "p_chi2": p_chi, "p_exact": p_exact})
    pd.DataFrame(rows).to_csv(OUT_DIR / "mcnemar.csv", index=False)

    # 3. Paired bootstrap of AUC differences (same resamples for both models)
    rows = []
    for rival in ["logistic_regression", "decision_tree"]:
        diffs = []
        for idx in draws:
            if yt[idx].min() == yt[idx].max():
                continue
            diffs.append(roc_auc_score(yt[idx], fitted["random_forest"]["cal_test"][idx])
                         - roc_auc_score(yt[idx], fitted[rival]["cal_test"][idx]))
        diffs = np.array(diffs)
        point = roc_auc_score(yt, fitted["random_forest"]["cal_test"]) - roc_auc_score(yt, fitted[rival]["cal_test"])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"comparison": f"random_forest - {rival}", "auc_difference": point, "ci_low": lo, "ci_high": hi,
                     "share_of_draws_rf_better": float((diffs > 0).mean())})
    pd.DataFrame(rows).to_csv(OUT_DIR / "paired_auc_difference.csv", index=False)

    # 4. Repeated stratified cross-validation on the fit split only
    rows = []
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    for name in MODELS:
        scores = cross_val_score(make_pipeline(name), x[fit_idx], y[fit_idx], cv=rcv, scoring="roc_auc", n_jobs=1)
        rows.append({"model_name": name, "folds": len(scores), "auc_mean": scores.mean(), "auc_std": scores.std(),
                     "auc_min": scores.min(), "auc_max": scores.max()})
    pd.DataFrame(rows).to_csv(OUT_DIR / "repeated_cv.csv", index=False)

    # 5. Permutation importance of the deployed random forest on the test split
    perm = permutation_importance(fitted["random_forest"]["pipe"], x[test_idx], yt, scoring="roc_auc",
                                  n_repeats=10, random_state=SEED, n_jobs=1)
    pd.DataFrame({"feature": MODEL_FEATURES, "auc_drop_mean": perm.importances_mean,
                  "auc_drop_std": perm.importances_std}).sort_values("auc_drop_mean", ascending=False) \
        .to_csv(OUT_DIR / "permutation_importance.csv", index=False)

    # 6. Brier before and after calibration on the test split
    rows = []
    for name in MODELS:
        rows.append({"model_name": name,
                     "brier_uncalibrated": brier_score_loss(yt, fitted[name]["raw_test"]),
                     "brier_calibrated": brier_score_loss(yt, fitted[name]["cal_test"]),
                     "mean_predicted_uncalibrated": float(fitted[name]["raw_test"].mean()),
                     "mean_predicted_calibrated": float(fitted[name]["cal_test"].mean()),
                     "observed_rate": float(yt.mean())})
    pd.DataFrame(rows).to_csv(OUT_DIR / "calibration_effect.csv", index=False)
    print(f"Wrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()
