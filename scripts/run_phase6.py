#!/usr/bin/env python
"""
run_phase6.py - Phase 6: model training & evaluation.

Trains Logistic Regression, SVM (RBF), and Random Forest across both
experiment schemes from Phase 5:
    Experiment A - subject-grouped 5-fold CV (within-pool performance)
    Experiment B - leave-one-dataset-out (generalization to ds002778)

Every metric is computed at the subject level (one vote per person, via mean
predicted probability across their epochs - see models.aggregate_to_subject_level),
per the evaluation protocol's non-negotiables. This script does not yet run the
confound audits or the permutation test (Risk 1, Risk 8) - those are Phase 7.

Outputs
-------
  results/model_results_per_fold.csv   every model x every fold, full metrics
  results/model_summary.csv            per-model CV mean+/-std vs LODO, side by side

Usage
-----
    python scripts/run_phase6.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, models, splits


def main() -> int:
    features_path = config.RESULTS_DIR / "features.parquet"
    if not features_path.exists():
        print(f"[FATAL] {features_path} not found - run run_phase3_4.py first.", file=sys.stderr)
        return 1

    print("=" * 72)
    print("PHASE 6 - MODEL TRAINING & EVALUATION")
    print("=" * 72)

    frame = pd.read_parquet(features_path)
    split_result = splits.run(frame)
    primary = split_result["primary_frame"]

    print("\n--- Training models ---")
    started = time.time()
    per_fold = models.run_all(primary, split_result)
    elapsed = time.time() - started
    print(f"Trained {per_fold['model'].nunique()} models x {per_fold['fold'].nunique()} folds "
          f"in {elapsed:.1f}s")

    per_fold_path = config.RESULTS_DIR / "model_results_per_fold.csv"
    per_fold.to_csv(per_fold_path, index=False)
    print(f"Saved -> {per_fold_path}")

    summary = models.summarize(per_fold)
    summary_path = config.RESULTS_DIR / "model_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 72)
    print("RESULTS SUMMARY  (balanced accuracy, subject-level)")
    print("=" * 72)
    display = summary[[
        "model",
        "cv_balanced_accuracy_mean", "cv_balanced_accuracy_std",
        "lodo_balanced_accuracy",
        "cv_majority_baseline_mean", "lodo_majority_baseline",
    ]].round(3)
    display.columns = ["model", "CV_mean", "CV_std", "LODO", "CV_baseline", "LODO_baseline"]
    print(display.to_string(index=False))

    print(
        "\nCV = subject-grouped 5-fold cross-validation on the pooled training data.\n"
        "LODO = trained on ds004584+ds003490, tested on ds002778 (never seen in training).\n"
        "*_baseline = accuracy of always predicting the majority class - the floor any\n"
        "  result must clearly beat to have learned something.\n"
        "A large CV-vs-LODO gap is expected and is itself a finding (Risk 4), not a bug.\n"
        "These numbers are not yet confound-audited - that is Phase 7, which is required\n"
        "before treating any of this as a trustworthy result."
    )

    print(f"\nSaved model summary -> {summary_path}")
    print("\nPhase 6 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
