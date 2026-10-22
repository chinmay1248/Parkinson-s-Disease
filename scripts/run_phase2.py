#!/usr/bin/env python
"""
run_phase2.py - Phase 2: multi-dataset acquisition, validation and harmonization.

Extends the Phase 1 (single-dataset) pipeline across every dataset configured in
``eeg_pipeline.config.DATASET_ROLES``. It answers the questions that everything
downstream depends on:

  * What recordings do we actually have, per dataset, per group?
  * Do they all load, and with what channel counts / sampling rates / durations?
  * Which channels are shared across all datasets (the harmonized montage)?
  * Are the PD and HC groups age-matched? (Risk 3 groundwork - measured here so
    the confound is known before a single model is trained.)

Outputs
-------
  results/multi_dataset_inventory.csv   one row per recording, with metadata
  results/multi_dataset_validation.csv  one row per recording, with load results
  results/harmonization_report.txt      shared channel set + what was dropped

Usage
-----
    python scripts/run_phase2.py
    python scripts/run_phase2.py --skip-validation   # inventory + harmonization only (fast)
"""

from __future__ import annotations

import argparse
import sys
import traceback
import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore")

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, datasets, harmonization


def print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def build_inventory() -> pd.DataFrame:
    """Discover every recording across all available datasets."""
    print_header("PHASE 2 - DATASET INVENTORY")

    available, missing = {}, []
    for name, root in config.get_dataset_dirs().items():
        adapter = datasets.build_adapter(name, root)
        if adapter.available():
            available[name] = root
        else:
            missing.append((name, root))

    for name, root in missing:
        print(f"  [missing] {name}: not found at {root} - skipped")

    if not available:
        raise FileNotFoundError("No datasets found on disk.")

    recordings = datasets.collect_recordings(available)
    inv = datasets.recordings_to_frame(recordings)
    inv["role"] = inv["dataset"].map(config.DATASET_ROLES)

    print(f"\nDiscovered {len(inv)} recordings from {inv['dataset'].nunique()} dataset(s).\n")

    # Subject-level counts are what matter for sample size; recording counts are
    # inflated by the PD subjects who were recorded twice (ON and OFF medication).
    per_dataset = (
        inv.groupby(["dataset", "role", "group"])
        .agg(subjects=("subject_uid", "nunique"), recordings=("subject_uid", "size"))
        .reset_index()
    )
    print(per_dataset.to_string(index=False))

    totals = inv.groupby("group")["subject_uid"].nunique()
    print(f"\nPooled unique subjects: PD={totals.get('PD', 0)}  HC={totals.get('HC', 0)}  "
          f"total={inv['subject_uid'].nunique()}")

    # Sanity check on the grouping key that all later CV splits rely on.
    collisions = inv.groupby("subject_uid")["dataset"].nunique()
    assert (collisions == 1).all(), "subject_uid collides across datasets - splits would leak!"
    print("subject_uid uniqueness check: OK (no cross-dataset collisions)")

    return inv


def report_age_balance(inv: pd.DataFrame) -> None:
    """
    Report PD vs HC age distributions (Risk 3).

    If PD subjects are systematically older than controls, a classifier can score
    well by detecting age-related EEG slowing rather than Parkinson's. Measuring
    it now means the confound is known before any model is trained.
    """
    print_header("AGE BALANCE CHECK (Risk 3)")

    subjects = inv.drop_duplicates(subset="subject_uid")
    rows = []
    for dataset, chunk in subjects.groupby("dataset"):
        pd_ages = chunk.loc[chunk["group"] == "PD", "age"].dropna()
        hc_ages = chunk.loc[chunk["group"] == "HC", "age"].dropna()
        if pd_ages.empty or hc_ages.empty:
            continue
        diff = pd_ages.mean() - hc_ages.mean()
        rows.append(
            {
                "dataset": dataset,
                "PD_n": len(pd_ages),
                "PD_age": f"{pd_ages.mean():.1f} +/- {pd_ages.std():.1f}",
                "HC_n": len(hc_ages),
                "HC_age": f"{hc_ages.mean():.1f} +/- {hc_ages.std():.1f}",
                "diff": f"{diff:+.1f}",
            }
        )

    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
        print(
            "\n'diff' is mean PD age minus mean HC age. Values near zero mean the groups\n"
            "are well matched. A positive value is the dangerous direction (PD older),\n"
            "because age-related EEG slowing then mimics the disease effect."
        )
    else:
        print("  No age data available.")


def validate_recordings(inv: pd.DataFrame) -> pd.DataFrame:
    """Attempt to load every recording's header and extract its basic properties."""
    print_header("MULTI-DATASET VALIDATION")

    adapters = {name: datasets.build_adapter(name, root) for name, root in config.get_dataset_dirs().items()}
    rows, failures = [], 0

    recordings = datasets.collect_recordings(
        {n: r for n, r in config.get_dataset_dirs().items() if adapters[n].available()}
    )

    for i, rec in enumerate(recordings, 1):
        entry = {
            "dataset": rec.dataset,
            "subject_uid": rec.subject_uid,
            "session": rec.session,
            "group": rec.group,
            "medication": rec.medication,
        }
        try:
            # preload=False reads only the header, which keeps this fast over
            # hundreds of multi-hundred-megabyte recordings.
            raw = adapters[rec.dataset].load_raw(rec, preload=False)
            entry.update(
                readable=True,
                error=None,
                n_channels=len(raw.ch_names),
                sfreq=float(raw.info["sfreq"]),
                duration_sec=round(raw.n_times / raw.info["sfreq"], 2),
                channel_names=",".join(raw.ch_names),
            )
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
            failures += 1
            entry.update(
                readable=False,
                error=f"{type(exc).__name__}: {exc}",
                n_channels=None,
                sfreq=None,
                duration_sec=None,
                channel_names=None,
            )
            print(f"  [fail] {rec.recording_uid}: {exc}")

        rows.append(entry)
        if i % 25 == 0:
            print(f"  ...validated {i}/{len(recordings)}")

    report = pd.DataFrame(rows)
    ok = report[report["readable"]]

    print(f"\nReadable: {len(ok)}/{len(report)}   Failed: {failures}")
    if not ok.empty:
        print("\nPer dataset:")
        summary = (
            ok.groupby("dataset")
            .agg(
                n=("subject_uid", "size"),
                channels=("n_channels", lambda s: sorted(s.unique())),
                sfreq=("sfreq", lambda s: sorted(s.unique())),
                dur_min=("duration_sec", "min"),
                dur_max=("duration_sec", "max"),
            )
            .reset_index()
        )
        print(summary.to_string(index=False))

    return report


def build_harmonization_report(validation: pd.DataFrame) -> str:
    """Compute the shared channel montage across datasets and describe it."""
    print_header("CHANNEL HARMONIZATION (Risk 1)")

    ok = validation[validation["readable"]]
    if ok.empty:
        return "No readable recordings - harmonization not possible."

    # Use each dataset's most common channel list as its representative montage.
    channel_sets = {}
    for dataset, chunk in ok.groupby("dataset"):
        names = chunk["channel_names"].mode().iloc[0].split(",")
        # Restore the electrode that served as the recording reference, so it is
        # counted as shared (it is recoverable during harmonization).
        restored = harmonization.MISSING_REFERENCE.get(dataset)
        if restored and restored not in names:
            names = names + [restored]
        channel_sets[dataset] = names

    common = harmonization.compute_common_channels(channel_sets)
    text = harmonization.describe_harmonization(channel_sets, common)
    print(text)

    motor = [ch for ch in config.MOTOR_CHANNELS if ch in common]
    print(f"\nMotor cortex channels retained: {motor if motor else 'NONE - investigate!'}")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-validation", action="store_true",
                        help="Only build the inventory and skip opening EEG files.")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        inv = build_inventory()
    except Exception:
        print("\n[FATAL] Could not build the dataset inventory.", file=sys.stderr)
        traceback.print_exc()
        return 1

    inv.to_csv(config.MULTI_DATASET_INVENTORY_CSV, index=False)
    print(f"\nSaved inventory -> {config.MULTI_DATASET_INVENTORY_CSV}")

    report_age_balance(inv)

    if args.skip_validation:
        print("\n--skip-validation set; stopping before file validation.")
        return 0

    validation = validate_recordings(inv)
    validation.to_csv(config.MULTI_DATASET_VALIDATION_CSV, index=False)
    print(f"\nSaved validation report -> {config.MULTI_DATASET_VALIDATION_CSV}")

    text = build_harmonization_report(validation)
    config.HARMONIZATION_REPORT_TXT.write_text(text, encoding="utf-8")
    print(f"\nSaved harmonization report -> {config.HARMONIZATION_REPORT_TXT}")

    print("\nPhase 2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
