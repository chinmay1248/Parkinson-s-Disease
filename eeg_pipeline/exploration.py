"""
STEP 1 - Dataset Exploration.

Reads participants.tsv and the on-disk folder layout of ds002778 and
produces:
    - printed summaries (subject counts, columns, dtypes, describe())
    - results/dataset_summary.csv        one row per subject: group,
                                          demographics, sessions found on disk
    - results/participant_statistics.csv descriptive statistics of the
                                          numeric participant fields, per group
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, io_utils


def load_participants(dataset_dir: Path) -> pd.DataFrame:
    """Read participants.tsv and attach a derived, human-readable 'group' column."""
    participants_path = dataset_dir / "participants.tsv"
    if not participants_path.exists():
        raise FileNotFoundError(f"participants.tsv not found at: {participants_path}")

    df = pd.read_csv(participants_path, sep="\t")
    df["group"] = df["participant_id"].apply(io_utils.group_from_subject_id)
    return df


def print_participant_overview(participants: pd.DataFrame) -> None:
    """Print the headline numbers and column overview requested in Step 1."""
    n_total = len(participants)
    n_pd = int((participants["group"] == config.GROUP_LABELS["pd"]).sum())
    n_hc = int((participants["group"] == config.GROUP_LABELS["hc"]).sum())

    print("=" * 72)
    print("STEP 1 - DATASET EXPLORATION")
    print("=" * 72)
    print(f"Total number of subjects       : {n_total}")
    print(f"Parkinson's subjects (PD)      : {n_pd}")
    print(f"Healthy Control subjects (HC)  : {n_hc}")

    print(f"\nMetadata columns available ({len(participants.columns)}):")
    for col in participants.columns:
        print(f"  - {col:<20s} dtype={participants[col].dtype}")

    print("\nDataframe summary (participants.tsv, describe(include='all')):")
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(participants.describe(include="all").to_string())


def build_dataset_summary(dataset_dir: Path, participants: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per subject describing what is actually present on disk:
    which session folders exist and how many EEG files were found in them.
    This is the bridge between *declared* metadata (participants.tsv) and
    the *actual* file layout that Step 2 validates in detail.
    """
    rows = []
    for subject_id in io_utils.discover_subjects(dataset_dir):
        sessions = io_utils.discover_sessions(dataset_dir, subject_id)
        n_eeg_files = sum(
            io_utils.find_eeg_file(dataset_dir, subject_id, ses) is not None for ses in sessions
        )

        participant_row = participants.loc[participants["participant_id"] == subject_id]
        in_tsv = not participant_row.empty

        rows.append(
            {
                "participant_id": subject_id,
                "group": io_utils.group_from_subject_id(subject_id),
                "age": participant_row["age"].iloc[0] if in_tsv else None,
                "gender": participant_row["gender"].iloc[0] if in_tsv else None,
                "n_sessions_found": len(sessions),
                "sessions": ";".join(sessions) if sessions else "",
                "n_eeg_files_found": n_eeg_files,
                "in_participants_tsv": in_tsv,
            }
        )
    return pd.DataFrame(rows)


def build_participant_statistics(participants: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics (count/mean/std/min/max/...) of numeric columns, per group."""
    numeric_cols = participants.select_dtypes(include="number").columns.tolist()
    stats = participants.groupby("group")[numeric_cols].describe()
    stats.columns = ["_".join(col) for col in stats.columns]
    return stats.reset_index()


def run(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Step 1 end-to-end. Returns (participants_df, dataset_summary_df)."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    participants = load_participants(dataset_dir)
    print_participant_overview(participants)

    dataset_summary = build_dataset_summary(dataset_dir, participants)
    dataset_summary.to_csv(config.DATASET_SUMMARY_CSV, index=False)
    print(f"\nSaved dataset summary        -> {config.DATASET_SUMMARY_CSV}")

    participant_stats = build_participant_statistics(participants)
    participant_stats.to_csv(config.PARTICIPANT_STATISTICS_CSV, index=False)
    print(f"Saved participant statistics -> {config.PARTICIPANT_STATISTICS_CSV}")

    return participants, dataset_summary
