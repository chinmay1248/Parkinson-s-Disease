"""
Phase 5 - Leakage-safe experiment design.

Turns the epoch-level feature table into well-defined train/test splits for
Phase 6, implementing the counter-measures for two risks in PROJECT_PLAN.md:

Risk 2 (subject-level leakage): all epochs are grouped by `subject_uid` so a
subject's epochs are never split across train and test. `assert_no_subject_leakage`
makes this a hard check, not an assumption.

Risk 6 (medication-state confound): a PD subject in ds002778 or ds003490
contributes epochs from BOTH an ON- and an OFF-medication recording, merged
under one `subject_uid` (verified directly: e.g. ds002778/sub-pd14 has 135 OFF
epochs and 93 ON epochs). Training on both mixed together blurs whatever
medication does to the signal. `select_primary_analysis_epochs` keeps only the
OFF-medication epochs for such subjects (or the subject's only recording, where
there is no ON/OFF distinction at all, e.g. every ds004584 subject) before any
split is built - so the medication axis is controlled from the start rather
than discovered as a problem after modelling.

Two split schemes are provided, matching Risk 4 in the plan:
  * Experiment A - subject-grouped stratified K-fold over the pooled data.
  * Experiment B - leave-one-dataset-out: train on the pooled training
    datasets, test on ds002778 only (a site/hardware the model never saw).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config

RANDOM_SEED = 42


def select_primary_analysis_epochs(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one medication state per subject for the primary analysis (Risk 6):
    OFF-medication epochs where an ON/OFF distinction exists, and every epoch
    for subjects/datasets where it does not (controls; ds004584, which does not
    document a medication state at all).

    ON-medication epochs are dropped here, not deleted from features.parquet -
    they remain available for a secondary ON-vs-OFF-vs-HC experiment later.
    """
    keep = frame["medication"].isna() | (frame["medication"] == "OFF")
    dropped = (~keep).sum()
    if dropped:
        print(f"select_primary_analysis_epochs: dropping {dropped} ON-medication epochs "
              f"({frame.loc[~keep, 'subject_uid'].nunique()} subjects affected)")
    return frame.loc[keep].reset_index(drop=True)


def assert_no_subject_leakage(frame: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """
    Hard check that no subject_uid appears on both sides of a split. This is a
    correctness assertion, not a warning - a leak here invalidates every metric
    downstream, so it must fail loudly rather than be logged and ignored.
    """
    train_subjects = set(frame.iloc[train_idx]["subject_uid"])
    test_subjects = set(frame.iloc[test_idx]["subject_uid"])
    overlap = train_subjects & test_subjects
    assert not overlap, f"Subject leakage detected: {sorted(overlap)[:5]}... ({len(overlap)} subject(s))"


@dataclass
class Fold:
    """One train/test split: row indices into the feature frame, plus a label."""

    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def subject_grouped_kfold(frame: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_SEED) -> list:
    """
    Experiment A: subject-grouped, label-stratified K-fold over the pooled data.

    StratifiedGroupKFold keeps every subject's epochs in a single fold (via
    `groups=subject_uid`) while still trying to balance the PD:HC ratio across
    folds (via `y=group`). Each fold's split is verified leakage-free before
    being returned.
    """
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for i, (train_idx, test_idx) in enumerate(
        skf.split(frame, y=frame["group"], groups=frame["subject_uid"])
    ):
        assert_no_subject_leakage(frame, train_idx, test_idx)
        folds.append(Fold(name=f"cv_fold_{i}", train_idx=train_idx, test_idx=test_idx))
    return folds


def leave_one_dataset_out_split(frame: pd.DataFrame, test_dataset: str = "ds002778") -> Fold:
    """
    Experiment B: train on every other dataset, test on `test_dataset` only.

    This is the generalization test (Risk 4) - ds002778 is a site, hardware,
    and population the model never sees during training, so performance here
    (rather than Experiment A's number) is the honest answer to "does this
    generalize."
    """
    train_idx = np.flatnonzero((frame["dataset"] != test_dataset).to_numpy())
    test_idx = np.flatnonzero((frame["dataset"] == test_dataset).to_numpy())
    assert_no_subject_leakage(frame, train_idx, test_idx)
    return Fold(name=f"lodo_{test_dataset}", train_idx=train_idx, test_idx=test_idx)


def describe_split(frame: pd.DataFrame, fold: Fold) -> str:
    """Human-readable summary of one split's subject and class composition."""
    train, test = frame.iloc[fold.train_idx], frame.iloc[fold.test_idx]

    def _summary(chunk: pd.DataFrame) -> str:
        subs = chunk.drop_duplicates("subject_uid")
        n_pd = (subs["group"] == "PD").sum()
        n_hc = (subs["group"] == "HC").sum()
        return f"{len(subs)} subjects ({n_pd} PD / {n_hc} HC), {len(chunk)} epochs"

    return f"{fold.name}: train={_summary(train)} | test={_summary(test)}"


def run(frame: pd.DataFrame) -> dict:
    """
    Build both experiment split schemes on the primary-analysis subset of
    `frame`, printing a diagnostic summary and verifying every split is
    leakage-free. Returns {"cv": [Fold, ...], "lodo": Fold}.
    """
    print("=" * 72)
    print("PHASE 5 - EXPERIMENT DESIGN (SPLITS)")
    print("=" * 72)

    primary = select_primary_analysis_epochs(frame)
    print(f"\nPrimary-analysis epochs: {len(primary)} (from {len(frame)} total)")
    print(f"Subjects: {primary['subject_uid'].nunique()}  "
          f"({(primary.drop_duplicates('subject_uid')['group'] == 'PD').sum()} PD / "
          f"{(primary.drop_duplicates('subject_uid')['group'] == 'HC').sum()} HC)")

    print("\n--- Experiment A: subject-grouped stratified K-fold ---")
    cv_folds = subject_grouped_kfold(primary)
    for fold in cv_folds:
        print(" ", describe_split(primary, fold))

    print("\n--- Experiment B: leave-one-dataset-out (test = ds002778) ---")
    lodo_fold = leave_one_dataset_out_split(primary)
    print(" ", describe_split(primary, lodo_fold))

    print("\nAll splits verified leakage-free (no subject_uid on both sides).")
    return {"primary_frame": primary, "cv": cv_folds, "lodo": lodo_fold}
