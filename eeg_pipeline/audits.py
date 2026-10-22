"""
Phase 7 - Confound audits & interpretability.

Phase 6 produced accuracy numbers. This module is what earns the right to call
them trustworthy, implementing the three audits the evaluation protocol in
PROJECT_PLAN.md treats as non-negotiable (Risk 1, Risk 3, Risk 8):

1. **Dataset-origin adversarial check** (Risk 1). Train a classifier to predict
   *which dataset* a recording came from, using the exact same features and
   subject-grouped CV as the real PD-vs-HC models. If site is highly
   predictable, the features still carry hardware/site fingerprints, and the
   PD-vs-HC result may be partly (or entirely) a site-detector in disguise.

2. **Age/sex-only baseline** (Risk 3). Train the same classifiers using only
   age and sex - no EEG at all. Whatever accuracy that reaches is the floor
   the real EEG model must clearly beat to claim it learned something about
   the brain rather than demographics.

3. **Permutation test** (Risk 8). Shuffle the PD/HC labels (subject-wise, so a
   subject's epochs stay consistently mislabeled together) and rerun the full
   CV procedure many times to build a null distribution. The fraction of
   shuffles that score as well as the real labels is the empirical p-value -
   the strongest single defense of a result from ~230 subjects.

4. **Grouped permutation importance** (interpretability). Which feature
   families and scalp regions the model depends on when predicting the
   held-out dataset - see grouped_permutation_importance().

Every audit reuses eeg_pipeline.splits and eeg_pipeline.models so the exact
same evaluation machinery (subject grouping, subject-level aggregation, metric
suite) is applied to the confound checks as to the real result - otherwise the
audits themselves would not be a fair comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from . import models as models_mod
from . import splits as splits_mod
from .splits import RANDOM_SEED

# Kept modest given ~230 subjects: each permutation refits every CV fold, so
# cost scales linearly with this number. 200 is enough for a p-value with a
# resolution of 0.005, which is more than sufficient to distinguish "real
# signal" from "chance" at the effect sizes in Phase 6's results.
N_PERMUTATIONS = 200


def dataset_origin_audit(frame: pd.DataFrame, model_name: str = "logistic_regression") -> dict:
    """
    Risk 1: can the model tell datasets apart using the same features that
    supposedly encode PD-vs-HC? Uses the same subject-grouped CV as the real
    experiment, just with `dataset` swapped in as the label.
    """
    feature_cols = models_mod.feat_mod.feature_columns(frame)
    frame = frame.copy()
    frame["_dataset_label"] = frame["dataset"]

    skf_folds = splits_mod.subject_grouped_kfold(frame, n_splits=5, seed=RANDOM_SEED)
    model_template = models_mod.build_models()[model_name]

    accuracies = []
    for fold in skf_folds:
        train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]
        X_train, y_train = train[feature_cols].to_numpy(), train["_dataset_label"].to_numpy()
        X_test, y_test = test[feature_cols].to_numpy(), test["_dataset_label"].to_numpy()

        fitted = model_template.fit(X_train, y_train)
        y_pred = fitted.predict(X_test)
        accuracies.append(balanced_accuracy_score(y_test, y_pred))

    n_classes = frame["_dataset_label"].nunique()
    chance = 1.0 / n_classes
    return {
        "audit": "dataset_origin",
        "model": model_name,
        "n_classes": n_classes,
        "balanced_accuracy_mean": float(np.mean(accuracies)),
        "balanced_accuracy_std": float(np.std(accuracies)),
        "chance_level": chance,
        "verdict": (
            "CONCERNING - features carry strong site fingerprints"
            if np.mean(accuracies) > chance + 0.30
            else "acceptable - close to chance"
        ),
    }


def demographic_only_baseline(frame: pd.DataFrame, model_name: str = "logistic_regression") -> dict:
    """
    Risk 3: what accuracy does age + sex alone achieve at predicting PD-vs-HC?
    This is the floor the real EEG-feature model must clearly beat.
    """
    demo = frame.copy()
    demo["_sex_code"] = (demo["sex"].fillna("U") == "M").astype(float)
    demo_cols = ["age", "_sex_code"]
    demo = demo.dropna(subset=["age"])

    skf_folds = splits_mod.subject_grouped_kfold(demo, n_splits=5, seed=RANDOM_SEED)
    model_template = models_mod.build_models()[model_name]

    fold_metrics = []
    for fold in skf_folds:
        train, test = demo.iloc[fold.train_idx], demo.iloc[fold.test_idx]
        X_train, y_train = train[demo_cols].to_numpy(), train["group"].to_numpy()
        X_test = test[demo_cols].to_numpy()

        fitted = model_template.fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)
        pd_col = list(fitted.classes_).index(models_mod.POSITIVE_LABEL)

        subject_level = models_mod.aggregate_to_subject_level(
            test["subject_uid"].to_numpy(), test["group"].to_numpy(), proba[:, pd_col]
        )
        fold_metrics.append(
            balanced_accuracy_score(subject_level["y_true"], subject_level["y_pred"])
        )

    return {
        "audit": "demographic_only_baseline",
        "model": model_name,
        "balanced_accuracy_mean": float(np.mean(fold_metrics)),
        "balanced_accuracy_std": float(np.std(fold_metrics)),
        "n_folds": len(fold_metrics),
    }


def _shuffle_labels_by_subject(frame: pd.DataFrame, seed: int) -> pd.Series:
    """
    Permute PD/HC labels at the subject level (all of a subject's epochs get
    the same shuffled label together) - shuffling per-epoch instead would let
    a model "cheat" the null distribution by recognizing which epochs belong
    to the same (still-identifiable) subject.
    """
    rng = np.random.default_rng(seed)
    subjects = frame.drop_duplicates("subject_uid")[["subject_uid", "group"]].reset_index(drop=True)
    shuffled_labels = rng.permutation(subjects["group"].to_numpy())
    mapping = dict(zip(subjects["subject_uid"], shuffled_labels))
    return frame["subject_uid"].map(mapping)


def permutation_test(
    frame: pd.DataFrame,
    observed_balanced_accuracy: float,
    model_name: str = "logistic_regression",
    n_permutations: int = N_PERMUTATIONS,
    seed: int = RANDOM_SEED,
    progress_every: int = 20,
) -> dict:
    """
    Risk 8: build a null distribution by refitting on subject-wise-shuffled
    labels `n_permutations` times, using a *single* subject-grouped train/test
    split per shuffle (rather than the full 5-fold CV used for the real
    result). This is a deliberate cost trade-off: a full 5-fold refit per
    permutation would take ~4 hours at 200 permutations, which is impractical
    for a project at this stage; one split per permutation cuts that to
    roughly 10-15 minutes while 200 permutations still resolves the p-value
    to 0.005 - the noise this trades away is per-permutation score variance,
    which washes out across 200 draws of the null distribution.

    The empirical p-value is the fraction of shuffles that scored >= the real,
    correctly-labelled result - i.e. how often a model this good arises from
    labels with no true relationship to the EEG at all.
    """
    feature_cols = models_mod.feat_mod.feature_columns(frame)
    model_template = models_mod.build_models()[model_name]
    null_scores = []

    for i in range(n_permutations):
        shuffled = frame.copy()
        shuffled["group"] = _shuffle_labels_by_subject(shuffled, seed=seed + i)

        # One split per permutation (see cost trade-off above) - just the
        # first fold of a fresh subject-grouped split, reseeded per iteration
        # so different permutations don't all draw the identical split.
        fold = next(iter(splits_mod.subject_grouped_kfold(shuffled, n_splits=5, seed=seed + i)))
        train, test = shuffled.iloc[fold.train_idx], shuffled.iloc[fold.test_idx]
        X_train, y_train = train[feature_cols].to_numpy(), train["group"].to_numpy()
        X_test = test[feature_cols].to_numpy()

        fitted = model_template.fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)
        pd_col = list(fitted.classes_).index(models_mod.POSITIVE_LABEL)
        subject_level = models_mod.aggregate_to_subject_level(
            test["subject_uid"].to_numpy(), test["group"].to_numpy(), proba[:, pd_col]
        )
        null_scores.append(
            balanced_accuracy_score(subject_level["y_true"], subject_level["y_pred"])
        )

        if (i + 1) % progress_every == 0:
            print(f"    permutation {i + 1}/{n_permutations}", flush=True)

    null_scores = np.array(null_scores)
    p_value = float((null_scores >= observed_balanced_accuracy).sum() + 1) / (n_permutations + 1)

    return {
        "audit": "permutation_test",
        "model": model_name,
        "n_permutations": n_permutations,
        "observed_balanced_accuracy": observed_balanced_accuracy,
        "null_mean": float(null_scores.mean()),
        "null_std": float(null_scores.std()),
        "p_value": p_value,
        "verdict": "significant (p < 0.05)" if p_value < 0.05 else "NOT significant",
    }


# ---------------------------------------------------------------------------
# Interpretability - which features does the model actually rely on?
# ---------------------------------------------------------------------------
# Scalp regions for grouping the 30 harmonized channels. FC/CP electrodes are
# counted as central because they sit over the sensorimotor strip, which is
# where PD-related beta changes are expected.
CHANNEL_REGIONS = {
    "frontal": ["Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4", "CP5", "CP1", "CP2", "CP6"],
    "temporal": ["T7", "T8"],
    "parietal": ["P7", "P3", "Pz", "P4", "P8"],
    "occipital": ["PO3", "PO4", "O1", "Oz", "O2"],
}
N_IMPORTANCE_REPEATS = 30


def _feature_groups(feature_cols: list) -> dict:
    """Map ("family", name) and ("region", name) -> list of feature columns."""
    region_of = {ch: region for region, chans in CHANNEL_REGIONS.items() for ch in chans}
    groups = {}
    for col in feature_cols:
        family, channel = col.rsplit("_", 1)
        groups.setdefault(("family", family), []).append(col)
        groups.setdefault(("region", region_of[channel]), []).append(col)
    return groups


def _subject_scores(fitted, test: pd.DataFrame, X_test: np.ndarray) -> tuple:
    proba = fitted.predict_proba(X_test)
    pd_col = list(fitted.classes_).index(models_mod.POSITIVE_LABEL)
    subject_level = models_mod.aggregate_to_subject_level(
        test["subject_uid"].to_numpy(), test["group"].to_numpy(), proba[:, pd_col]
    )
    y_true = (subject_level["y_true"] == models_mod.POSITIVE_LABEL).astype(int)
    auc = roc_auc_score(y_true, subject_level["y_proba"])
    bacc = balanced_accuracy_score(subject_level["y_true"], subject_level["y_pred"])
    return auc, bacc


def grouped_permutation_importance(
    frame: pd.DataFrame,
    model_name: str = "logistic_regression",
    n_repeats: int = N_IMPORTANCE_REPEATS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Grouped permutation importance on the leave-one-dataset-out test set.

    The model is fit once on the training datasets, then for each feature
    *group* (a feature family such as beta_rel across all channels, or every
    feature from one scalp region) those columns are shuffled together across
    the held-out ds002778 epochs, and the drop in subject-level ROC-AUC and
    balanced accuracy is recorded. Shuffling a whole group at once, rather
    than one column at a time, matters here: the 360 features are heavily
    correlated (the same band on neighbouring channels), so single-column
    importance would be near zero everywhere as correlated columns stand in
    for each other.

    Measured on held-out data, so it describes what generalizes to an unseen
    site, not what the model memorized. With 31 test subjects balanced
    accuracy moves in coarse steps; AUC is the smoother ranking signal.
    Regions differ in channel count, so region importance partly reflects size.
    """
    feature_cols = models_mod.feat_mod.feature_columns(frame)
    fold = splits_mod.leave_one_dataset_out_split(frame)
    train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]

    fitted = models_mod.build_models()[model_name].fit(
        train[feature_cols].to_numpy(), train["group"].to_numpy()
    )
    X_test = test[feature_cols].to_numpy()
    base_auc, base_bacc = _subject_scores(fitted, test, X_test)

    rng = np.random.default_rng(seed)
    rows = []
    for (grouping, name), cols in _feature_groups(feature_cols).items():
        col_idx = [feature_cols.index(c) for c in cols]
        auc_drops, bacc_drops = [], []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            # One row permutation shared by every column in the group, so the
            # group's internal structure survives and only its link to the
            # labels is broken.
            X_perm[:, col_idx] = X_test[rng.permutation(len(X_test))][:, col_idx]
            auc, bacc = _subject_scores(fitted, test, X_perm)
            auc_drops.append(base_auc - auc)
            bacc_drops.append(base_bacc - bacc)
        rows.append({
            "grouping": grouping,
            "group": name,
            "n_features": len(cols),
            "auc_drop_mean": float(np.mean(auc_drops)),
            "auc_drop_std": float(np.std(auc_drops)),
            "bacc_drop_mean": float(np.mean(bacc_drops)),
            "bacc_drop_std": float(np.std(bacc_drops)),
            "baseline_auc": base_auc,
            "baseline_balanced_accuracy": base_bacc,
            "model": model_name,
        })

    return (pd.DataFrame(rows)
            .sort_values(["grouping", "auc_drop_mean"], ascending=[True, False])
            .reset_index(drop=True))
