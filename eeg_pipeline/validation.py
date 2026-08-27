"""
STEP 2 - Dataset Validation.

For every subject/session combination discovered on disk:
    1. Verify the *_eeg.bdf file exists.
    2. Attempt to load it with MNE (any failure is treated as "corrupted /
       unreadable" and reported, never raised - one bad file must not abort
       a batch job over 30+ subjects).
    3. Extract channel count, sampling frequency, recording duration and
       channel names.
    4. Cross-reference the *_channels.tsv sidecar for channels flagged
       'bad'.

Afterwards, channel counts and sampling rates are compared across every
readable recording to flag any inconsistency, and everything is written to
results/validation_report.csv (one row per subject/session).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, io_utils


def validate_dataset(dataset_dir: Path) -> pd.DataFrame:
    """Validate every discovered EEG recording and return one row per session."""
    print("\n" + "=" * 72)
    print("STEP 2 - DATASET VALIDATION")
    print("=" * 72)

    rows = []
    for subject_id in io_utils.discover_subjects(dataset_dir):
        sessions = io_utils.discover_sessions(dataset_dir, subject_id)

        if not sessions:
            rows.append(
                {
                    "participant_id": subject_id,
                    "session": None,
                    "group": io_utils.group_from_subject_id(subject_id),
                    "file_found": False,
                    "readable": False,
                    "error": "No session folder found on disk",
                    "n_channels": None,
                    "sfreq": None,
                    "duration_sec": None,
                    "channel_names": None,
                    "bad_channels": "",
                }
            )
            print(f"  {subject_id}: MISSING (no session folder)")
            continue

        for session_id in sessions:
            bdf_path = io_utils.find_eeg_file(dataset_dir, subject_id, session_id)
            result = io_utils.safe_read_raw_bdf(subject_id, session_id, bdf_path, preload=False)

            # Cross-reference the BIDS channels.tsv 'status' column (curator-declared
            # bad channels) with anything MNE itself flagged in raw.info['bads'].
            bad_channels: list[str] = []
            channels_tsv = io_utils.find_channels_tsv(dataset_dir, subject_id, session_id)
            if channels_tsv is not None:
                bad_channels = io_utils.read_bad_channels(channels_tsv)
            if result.ok and result.raw.info["bads"]:
                bad_channels = sorted(set(bad_channels) | set(result.raw.info["bads"]))

            rows.append(
                {
                    "participant_id": subject_id,
                    "session": session_id,
                    "group": io_utils.group_from_subject_id(subject_id),
                    "file_found": bdf_path is not None,
                    "readable": result.ok,
                    "error": result.error,
                    "n_channels": len(result.raw.ch_names) if result.ok else None,
                    "sfreq": result.raw.info["sfreq"] if result.ok else None,
                    "duration_sec": round(result.raw.n_times / result.raw.info["sfreq"], 3) if result.ok else None,
                    "channel_names": ",".join(result.raw.ch_names) if result.ok else None,
                    "bad_channels": ";".join(bad_channels) if bad_channels else "",
                }
            )

            status = "OK" if result.ok else f"FAILED ({result.error})"
            print(f"  {subject_id}/{session_id}: {status}")

    return pd.DataFrame(rows)


def check_consistency(report: pd.DataFrame) -> None:
    """Print a cross-subject consistency check (channel counts, sampling rates, bad channels)."""
    print("\n--- Consistency checks across all discovered recordings ---")

    missing = report[~report["file_found"]]
    unreadable = report[report["file_found"] & ~report["readable"]]
    ok = report[report["readable"]]

    print(f"Missing files        : {len(missing)}")
    if not missing.empty:
        print("  " + ", ".join(f"{r.participant_id}/{r.session}" for r in missing.itertuples()))

    print(f"Corrupted/unreadable : {len(unreadable)}")
    if not unreadable.empty:
        print("  " + ", ".join(f"{r.participant_id}/{r.session} ({r.error})" for r in unreadable.itertuples()))

    if ok.empty:
        print("\nNo readable recordings - cannot check channel/sampling-rate consistency.")
        return

    n_channels_counts = ok["n_channels"].value_counts()
    modal_n_channels = n_channels_counts.idxmax()
    print(f"\nChannel counts observed : {dict(n_channels_counts)}")
    if len(n_channels_counts) > 1:
        outliers = ok[ok["n_channels"] != modal_n_channels]
        print(f"  WARNING: {len(outliers)} recording(s) differ from the modal count ({modal_n_channels}):")
        print("  " + ", ".join(f"{r.participant_id}/{r.session}={r.n_channels}" for r in outliers.itertuples()))
    else:
        print(f"  Consistent across all readable recordings: {modal_n_channels} channels.")

    sfreq_counts = ok["sfreq"].value_counts()
    modal_sfreq = sfreq_counts.idxmax()
    print(f"\nSampling rates observed : {dict(sfreq_counts)}")
    if len(sfreq_counts) > 1:
        outliers = ok[ok["sfreq"] != modal_sfreq]
        print(f"  WARNING: {len(outliers)} recording(s) differ from the modal rate ({modal_sfreq} Hz):")
        print("  " + ", ".join(f"{r.participant_id}/{r.session}={r.sfreq}" for r in outliers.itertuples()))
    else:
        print(f"  Consistent across all readable recordings: {modal_sfreq} Hz.")

    with_bads = ok[ok["bad_channels"].fillna("") != ""]
    print(f"\nRecordings with bad channels flagged : {len(with_bads)}")
    if not with_bads.empty:
        print("  " + ", ".join(f"{r.participant_id}/{r.session}: {r.bad_channels}" for r in with_bads.itertuples()))
    else:
        print("  None - every channel is marked 'good' in the BIDS sidecars.")


def run(dataset_dir: Path) -> pd.DataFrame:
    """Execute Step 2 end-to-end. Returns the validation report dataframe."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report = validate_dataset(dataset_dir)
    check_consistency(report)

    report.to_csv(config.VALIDATION_REPORT_CSV, index=False)
    print(f"\nSaved validation report -> {config.VALIDATION_REPORT_CSV}")
    return report
