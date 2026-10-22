#!/usr/bin/env python
"""
run_phase5.py - Phase 5: leakage-safe experiment design.

Loads results/features.parquet, applies the medication-state filter (Risk 6),
builds both experiment split schemes (subject-grouped K-fold and
leave-one-dataset-out), verifies every split is leakage-free, and writes a
summary report. The splits themselves are not persisted as index arrays -
given features.parquet and a fixed random seed, eeg_pipeline.splits
regenerates them identically, so the report exists for transparency/review,
not because it's needed to reproduce the splits.

Usage
-----
    python scripts/run_phase5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, splits


def build_report(frame: pd.DataFrame, result: dict) -> pd.DataFrame:
    """One row per fold, describing its subject/epoch/class composition."""
    rows = []

    def _side(chunk: pd.DataFrame) -> dict:
        subs = chunk.drop_duplicates("subject_uid")
        return {
            "n_subjects": len(subs),
            "n_pd": int((subs["group"] == "PD").sum()),
            "n_hc": int((subs["group"] == "HC").sum()),
            "n_epochs": len(chunk),
        }

    for fold in [*result["cv"], result["lodo"]]:
        train = frame.iloc[fold.train_idx]
        test = frame.iloc[fold.test_idx]
        row = {"fold": fold.name}
        row.update({f"train_{k}": v for k, v in _side(train).items()})
        row.update({f"test_{k}": v for k, v in _side(test).items()})
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> int:
    features_path = config.RESULTS_DIR / "features.parquet"
    if not features_path.exists():
        print(f"[FATAL] {features_path} not found - run run_phase3_4.py first.", file=sys.stderr)
        return 1

    frame = pd.read_parquet(features_path)
    result = splits.run(frame)

    report = build_report(result["primary_frame"], result)
    out_path = config.RESULTS_DIR / "splits_report.csv"
    report.to_csv(out_path, index=False)
    print(f"\nSaved splits report -> {out_path}")

    print("\nPhase 5 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
