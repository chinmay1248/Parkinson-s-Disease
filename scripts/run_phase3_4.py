#!/usr/bin/env python
"""
run_phase3_4.py - Phase 3 (preprocessing) + Phase 4 (feature extraction).

Combined into one script rather than two, because there is no reason to persist
intermediate cleaned-epoch files to disk: each recording is loaded, cleaned, and
turned into feature rows in one pass, and only the final feature table is worth
keeping. This keeps disk usage on a cloud notebook to "raw EEG in, one small
parquet file out" rather than an intermediate multi-gigabyte epoch cache.

For every recording across every available dataset:
  1. Load + harmonize (channels / reference / sampling rate) - eeg_pipeline.harmonization
  2. Filter, ICA-clean, epoch, reject bad epochs               - eeg_pipeline.preprocessing
  3. Extract per-epoch spectral/entropy/Hjorth features        - eeg_pipeline.features

A recording that fails at any step is skipped with its error logged, never
aborting the run - the same graceful-degradation approach as Phase 1/2.

Outputs
-------
  results/features.parquet          one row per epoch, ready for modelling
  results/preprocessing_report.csv  per-recording QC: epochs kept/dropped, errors

Usage
-----
    python scripts/run_phase3_4.py
    python scripts/run_phase3_4.py --limit 10       # smoke-test on the first 10 recordings
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd

warnings.simplefilter("ignore")

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, datasets, features, harmonization, preprocessing


def print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def load_common_channels() -> list:
    """
    Reuse the channel set Phase 2 already computed, so Phase 3/4 harmonizes to
    exactly the same montage that was validated and reported earlier - never
    recompute it independently and risk the two phases silently disagreeing.
    """
    if not config.HARMONIZATION_REPORT_TXT.exists():
        raise FileNotFoundError(
            f"{config.HARMONIZATION_REPORT_TXT} not found - run run_phase2.py first."
        )
    text = config.HARMONIZATION_REPORT_TXT.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith(("Channel", "-", "Target", "Shared", "ds")):
            channels = line.split()
            if channels:
                return channels
    raise ValueError("Could not parse the shared channel list from the harmonization report.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N recordings (smoke test).")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print_header("PHASE 3+4 - PREPROCESSING & FEATURE EXTRACTION")

    channels = load_common_channels()
    print(f"Harmonized montage ({len(channels)} channels): {' '.join(channels)}")

    dataset_dirs = config.get_dataset_dirs()
    adapters = {name: datasets.build_adapter(name, root) for name, root in dataset_dirs.items()}
    available = {name: root for name, root in dataset_dirs.items() if adapters[name].available()}

    if not available:
        print("[FATAL] No datasets found on disk.", file=sys.stderr)
        return 1

    recordings = datasets.collect_recordings(available)
    if args.limit:
        recordings = recordings[: args.limit]
    print(f"\nProcessing {len(recordings)} recording(s)...\n")

    feature_frames, qc_rows = [], []
    started = time.time()

    for i, rec in enumerate(recordings, 1):
        adapter = adapters[rec.dataset]
        result = preprocessing.preprocess_recording(adapter, rec, channels)

        qc_rows.append(
            {
                "recording_uid": rec.recording_uid,
                "dataset": rec.dataset,
                "subject_uid": rec.subject_uid,
                "group": rec.group,
                "ok": result.ok,
                "n_epochs_kept": result.n_epochs_kept,
                "n_epochs_dropped": result.n_epochs_dropped,
                "n_ica_excluded": result.n_ica_excluded,
                "error": result.error,
            }
        )

        if result.ok:
            frame = features.extract_recording_features(result.epochs, rec)
            feature_frames.append(frame)
            status = f"ok  {result.n_epochs_kept} epochs kept, {result.n_epochs_dropped} dropped"
        else:
            status = f"FAIL  {result.error}"

        if i % 10 == 0 or i == len(recordings) or not result.ok:
            elapsed = time.time() - started
            print(f"  [{i}/{len(recordings)}] {rec.recording_uid}: {status}  ({elapsed:.0f}s elapsed)")

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(config.RESULTS_DIR / "preprocessing_report.csv", index=False)

    ok_count = qc["ok"].sum()
    print_header("SUMMARY")
    print(f"Recordings processed : {len(qc)}")
    print(f"Succeeded            : {ok_count}")
    print(f"Failed                : {len(qc) - ok_count}")
    if ok_count < len(qc):
        print("\nFailures:")
        print(qc.loc[~qc["ok"], ["recording_uid", "error"]].to_string(index=False))

    if not feature_frames:
        print("\n[FATAL] No recordings produced usable features.", file=sys.stderr)
        return 1

    all_features = pd.concat(feature_frames, ignore_index=True)
    n_features = len(features.feature_columns(all_features))
    print(f"\nFeature table: {len(all_features)} epochs x {n_features} features "
          f"from {all_features['subject_uid'].nunique()} subjects")
    print(all_features.groupby(["dataset", "group"])["subject_uid"].nunique().to_string())

    out_path = config.RESULTS_DIR / "features.parquet"
    all_features.to_parquet(out_path, index=False)
    size_mb = out_path.stat().st_size / 1_048_576
    print(f"\nSaved features -> {out_path} ({size_mb:.1f} MB)")

    total_min = (time.time() - started) / 60
    print(f"\nPhase 3+4 complete in {total_min:.1f} min.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
