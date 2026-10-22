"""
Phase 6 - Modeling.

Trains classifiers on the splits from splits.py and reports the full metric
suite required by the evaluation protocol in PROJECT_PLAN.md (Risk 5 - never
report accuracy alone; §6 - the ten non-negotiables). Two things are enforced
structurally, not just by convention:

1. **Every transform is fit inside the fold, on training data only** (Risk 7 -
   preprocessing leakage). The scaler is part of the `sklearn.Pipeline`, so
   `.fit()` never sees the test fold.
2. **The headline metric is subject-level, not epoch-level** (Risk 2). Each
   subject's epochs may vote independently, but a subject is one data point in
   every reported metric - a model is not allowed to look more confident just
   because one person contributed 200 epochs and another contributed 20.

Models, deliberately simple given ~230 subjects (Risk 8 - small-N overfitting):
regularized Logistic Regression as the primary, interpretable baseline, plus
SVM (RBF) and Random Forest for comparison. No deep learning here - see
PROJECT_PLAN.md's reasoning for treating that as optional, not the goal.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import features as feat_mod
from .splits import RANDOM_SEED, Fold

POSITIVE_LABEL = "PD"


def build_models() -> dict:
    """
    Every model wrapped in a Pipeline with its own StandardScaler, so scaling
    is fit fresh inside each fold rather than once on the whole dataset.
    class_weight="balanced" addresses the PD:HC imbalance (Risk 5) directly in
    the loss rather than leaving it for the metrics to merely reveal.
    """
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, class_weight="balanced",  # L2 is the default penalty
                max_iter=2000, random_state=RANDOM_SEED,
            )),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="rbf", C=1.0, class_weight="balanced",
                probability=True, random_state=RANDOM_SEED,
                # SVC's default max_iter=-1 (no cap) can run for a very long time on
                # ~11k-sample folds if the classes aren't cleanly separable. Capping
                # it bounds worst-case training time; if this is ever hit, treat the
                # resulting fit as under-converged rather than a final result.
                max_iter=20_000,
            )),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),  # no-op for RF, kept for a uniform interface
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=8, class_weight="balanced",
                random_state=RANDOM_SEED, n_jobs=-1,
            )),
        ]),
    }


def aggregate_to_subject_level(
    subject_uids: np.ndarray, y_true: np.ndarray, y_proba: np.ndarray
) -> pd.DataFrame:
    """
    Collapse per-epoch predictions to one row per subject via mean predicted
    probability (equivalent to soft-voting across that subject's epochs).

    This is the Risk 2 counter-measure in its evaluation form: without this
    step, a subject who happens to contribute more epochs would silently carry
    more weight in every metric than a subject who contributes fewer.
    """
    frame = pd.DataFrame({"subject_uid": subject_uids, "y_true": y_true, "y_proba": y_proba})
    grouped = frame.groupby("subject_uid").agg(
        y_true=("y_true", "first"), y_proba=("y_proba", "mean")
    )
    grouped["y_pred"] = (grouped["y_proba"] >= 0.5).map({True: POSITIVE_LABEL, False: "HC"})
    return grouped.reset_index()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """The full metric suite from the evaluation protocol - never accuracy alone."""
    y_true_bin = (np.asarray(y_true) == POSITIVE_LABEL).astype(int)
    y_pred_bin = (np.asarray(y_pred) == POSITIVE_LABEL).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")  # recall on PD
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")  # recall on HC

    try:
        auc = roc_auc_score(y_true_bin, y_proba)
    except ValueError:
        auc = float("nan")  # only one class present in this fold's test set

    majority_class = pd.Series(y_true).mode().iloc[0]
    majority_baseline = (np.asarray(y_true) == majority_class).mean()

    return {
        "n_subjects": len(y_true),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": auc,
        "sensitivity_pd_recall": sensitivity,
        "specificity_hc_recall": specificity,
        "f1_pd": f1_score(y_true_bin, y_pred_bin, zero_division=0),
        "majority_class_baseline": majority_baseline,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run_fold(frame: pd.DataFrame, fold: Fold, model_name: str, model) -> dict:
    """Fit one model on one fold's training epochs, evaluate at the subject level."""
    feature_cols = feat_mod.feature_columns(frame)
    train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]

    X_train, y_train = train[feature_cols].to_numpy(), train["group"].to_numpy()
    X_test = test[feature_cols].to_numpy()

    started = time.time()
    fitted = model.fit(X_train, y_train)
    print(f"  [{model_name}] {fold.name}: fit on {len(X_train)} epochs in {time.time() - started:.1f}s",
          flush=True)
    proba = fitted.predict_proba(X_test)
    pd_col = list(fitted.classes_).index(POSITIVE_LABEL)

    subject_level = aggregate_to_subject_level(
        test["subject_uid"].to_numpy(), test["group"].to_numpy(), proba[:, pd_col]
    )
    metrics = compute_metrics(
        subject_level["y_true"].to_numpy(),
        subject_level["y_pred"].to_numpy(),
        subject_level["y_proba"].to_numpy(),
    )
    metrics.update({"fold": fold.name, "model": model_name})
    return metrics


def run_all(frame: pd.DataFrame, folds: dict) -> pd.DataFrame:
    """
    Run every model over every fold in `folds` (a {"cv": [Fold,...], "lodo": Fold}
    mapping from splits.run) and return one row of metrics per model x fold.
    """
    rows = []
    models = build_models()

    for model_name, model_template in models.items():
        for fold in folds["cv"]:
            rows.append(run_fold(frame, fold, model_name, model_template))
        rows.append(run_fold(frame, folds["lodo"], model_name, model_template))

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-fold metrics into per-model summaries: mean +/- std across the
    5 CV folds (Experiment A), plus the single LODO number (Experiment B) shown
    alongside it so the generalization gap (Risk 4) is visible at a glance.
    """
    cv = results[results["fold"].str.startswith("cv_fold")]
    lodo = results[results["fold"].str.startswith("lodo")]

    metric_cols = ["balanced_accuracy", "roc_auc", "sensitivity_pd_recall",
                    "specificity_hc_recall", "f1_pd"]

    rows = []
    for model_name in results["model"].unique():
        cv_rows = cv[cv["model"] == model_name]
        lodo_row = lodo[lodo["model"] == model_name].iloc[0]
        row = {"model": model_name}
        for col in metric_cols:
            row[f"cv_{col}_mean"] = cv_rows[col].mean()
            row[f"cv_{col}_std"] = cv_rows[col].std()
            row[f"lodo_{col}"] = lodo_row[col]
        row["cv_majority_baseline_mean"] = cv_rows["majority_class_baseline"].mean()
        row["lodo_majority_baseline"] = lodo_row["majority_class_baseline"]
        rows.append(row)

    return pd.DataFrame(rows)
