#!/usr/bin/env python
"""
run_phase1.py
===============

Entry point for the ds002778 (UC San Diego resting-state PD EEG) dataset
exploration / validation / visualization pipeline.

Scope (deliberately, per project brief): dataset exploration, dataset
validation and initial EEG visualization ONLY. No preprocessing (filtering,
artifact rejection, epoching) and no machine learning happen here - this
script is meant to be the reliable foundation that a later preprocessing
pipeline module is added on top of, using the same `eeg_pipeline` package.

Usage
-----
    python scripts/run_phase1.py
    python scripts/run_phase1.py --dataset ds002778 --results results

Each stage is wrapped in its own try/except so that a failure in, say,
visualization does not discard the exploration/validation results that
were already computed and saved.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, exploration, quality, validation, visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=config.DATASET_DIR,
        help=f"Path to the ds002778 dataset folder (default: {config.DATASET_DIR})",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=config.RESULTS_DIR,
        help=f"Output folder for CSVs and plots (default: {config.RESULTS_DIR})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Allow --dataset / --results to override the defaults from config.py
    # without having to edit that module.
    config.DATASET_DIR = args.dataset
    config.RESULTS_DIR = args.results
    config.DATASET_SUMMARY_CSV = config.RESULTS_DIR / "dataset_summary.csv"
    config.PARTICIPANT_STATISTICS_CSV = config.RESULTS_DIR / "participant_statistics.csv"
    config.VALIDATION_REPORT_CSV = config.RESULTS_DIR / "validation_report.csv"
    config.RAW_EEG_PLOTS_DIR = config.RESULTS_DIR / "raw_EEG_plots"
    config.PSD_PLOTS_DIR = config.RESULTS_DIR / "PSD_plots"
    config.MONTAGE_PLOTS_DIR = config.RESULTS_DIR / "montage_plots"
    config.DURATION_DISTRIBUTION_PNG = config.RESULTS_DIR / "duration_distribution.png"
    config.CHANNEL_DISTRIBUTION_PNG = config.RESULTS_DIR / "channel_distribution.png"
    config.QUALITY_REPORT_TXT = config.RESULTS_DIR / "quality_report.txt"

    if not args.dataset.exists():
        print(f"ERROR: dataset folder not found: {args.dataset}", file=sys.stderr)
        return 1

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    participants = None
    validation_report = None

    # ---- Step 1: Dataset Exploration ----------------------------------
    try:
        participants, _dataset_summary = exploration.run(args.dataset)
    except Exception:
        print("\n[FATAL] Step 1 (exploration) failed - cannot continue without participants.tsv.", file=sys.stderr)
        traceback.print_exc()
        return 1

    # ---- Step 2: Dataset Validation ------------------------------------
    try:
        validation_report = validation.run(args.dataset)
    except Exception:
        print("\n[FATAL] Step 2 (validation) failed.", file=sys.stderr)
        traceback.print_exc()
        return 1

    # ---- Step 3: EEG Visualization + additional analysis ---------------
    try:
        visualization.run(args.dataset, validation_report)
    except Exception:
        print("\n[error] Step 3 (visualization) raised an unexpected error; "
              "exploration/validation results were still saved.", file=sys.stderr)
        traceback.print_exc()

    # ---- Quality report + final research summary ------------------------
    try:
        quality.run(participants, validation_report)
    except Exception:
        print("\n[error] Quality report generation failed.", file=sys.stderr)
        traceback.print_exc()

    print("\nPipeline finished. See the 'results' folder for CSVs and plots:")
    print(f"  {config.RESULTS_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
