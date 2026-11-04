#!/usr/bin/env python
"""
train_final_model.py - Fit the final, deployable model on ALL available data.

Every model in Phase 6 (models.py) is only ever fit inside a CV/LODO fold and
then discarded - that is correct for *evaluation* (it is what makes the
reported accuracy honest) but it means no single trained model ever gets
saved to disk. This script trains one final copy of the chosen model
(logistic_regression - Phase 6's best generalizer, and the model already
vetted by Phase 7's confound audits) on every OFF-medication epoch from all
three datasets, and saves it so predict_patient.py has something to load.

This model is NOT itself re-evaluated here - its accuracy is exactly what was
already measured, honestly, in Phase 6/7 on held-out folds. Training on 100%
of the data afterward is standard practice for the final deployed artifact:
you evaluate on splits, then refit on everything once you trust the number.

With --exclude-dataset, the named dataset is left out of training and the
model is saved separately as results/holdout_model_no_<dataset>.joblib. Every
recording in that dataset is then genuinely unseen, which is what a fair
single-patient demo with predict_patient.py needs (this is the same setup as
Phase 6's leave-one-dataset-out experiment).

Usage:
    python scripts/train_final_model.py
    python scripts/train_final_model.py --exclude-dataset ds002778
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, features as feat_mod, harmonization, models as models_mod, splits

MODEL_NAME = "logistic_regression"
OUT_PATH = config.RESULTS_DIR / "final_model.joblib"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exclude-dataset", choices=["ds002778", "ds003490", "ds004584"], default=None,
                        help="Leave this dataset out of training (for a fair held-out demo)")
    args = parser.parse_args()

    features_path = config.RESULTS_DIR / "features.parquet"
    if not features_path.exists():
        print(f"[FATAL] {features_path} not found - run run_phase3_4.py first.", file=sys.stderr)
        return 1

    frame = pd.read_parquet(features_path)
    primary = splits.select_primary_analysis_epochs(frame)
    out_path = OUT_PATH
    if args.exclude_dataset:
        primary = primary[primary["dataset"] != args.exclude_dataset].reset_index(drop=True)
        out_path = config.RESULTS_DIR / f"holdout_model_no_{args.exclude_dataset}.joblib"
    feature_cols = feat_mod.feature_columns(primary)

    model = models_mod.build_models()[MODEL_NAME]
    X = primary[feature_cols].to_numpy()
    y = primary["group"].to_numpy()
    model.fit(X, y)

    # The exact 30 channels the feature table was built on - derived from the
    # actual feature columns (not the theoretical 32-channel CHANNEL_ORDER),
    # since PO3/PO4 didn't survive the cross-dataset intersection in Phase 2.
    prefix = "delta_rel_"
    trained_channels = [c[len(prefix):] for c in feature_cols if c.startswith(prefix)]
    channels = [ch for ch in harmonization.CHANNEL_ORDER if ch in trained_channels]

    bundle = {
        "model_name": MODEL_NAME,
        "model": model,
        "feature_columns": feature_cols,
        "channels": channels,
        "positive_label": models_mod.POSITIVE_LABEL,
        "n_training_epochs": len(primary),
        "n_training_subjects": primary["subject_uid"].nunique(),
        "trained_on_datasets": sorted(primary["dataset"].unique().tolist()),
    }
    joblib.dump(bundle, out_path)

    print(f"Trained {MODEL_NAME} on {bundle['n_training_epochs']} epochs "
          f"from {bundle['n_training_subjects']} subjects across {bundle['trained_on_datasets']}.")
    print(f"Saved -> {out_path}")
    if args.exclude_dataset:
        print(f"\nEvery {args.exclude_dataset} recording is unseen by this model - test with:\n"
              f"  python scripts/predict_patient.py --model {out_path.relative_to(config.PROJECT_ROOT).as_posix()} "
              f"--eeg <file>")
        return 0
    print("\nReminder: this model's honest accuracy is the Phase 6/7 result "
          "(~69% CV / 73.5% LODO balanced accuracy, confound-audited) - "
          "training on all data does not change or re-measure that number.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
