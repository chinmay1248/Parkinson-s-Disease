#!/usr/bin/env python
"""
run_interpretability.py - Phase 7 (part 2): which features the model relies on.

Fits the audited model on the leave-one-dataset-out training data and measures
grouped permutation importance on the held-out ds002778 subjects: how much
subject-level ROC-AUC and balanced accuracy drop when one feature family (e.g.
beta_rel across all channels) or one scalp region is shuffled. See
eeg_pipeline.audits.grouped_permutation_importance for the method.

Outputs
-------
  results/feature_importance.csv   one row per feature family / scalp region

Usage
-----
    python scripts/run_interpretability.py
    python scripts/run_interpretability.py --n-repeats 10   # faster, noisier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import audits, config, splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="logistic_regression",
                        choices=["logistic_regression", "svm_rbf", "random_forest"])
    parser.add_argument("--n-repeats", type=int, default=audits.N_IMPORTANCE_REPEATS)
    args = parser.parse_args()

    features_path = config.RESULTS_DIR / "features.parquet"
    if not features_path.exists():
        print(f"[FATAL] {features_path} not found - run run_phase3_4.py first.", file=sys.stderr)
        return 1

    print("=" * 72)
    print("PHASE 7 - INTERPRETABILITY (grouped permutation importance, LODO test set)")
    print("=" * 72)

    frame = pd.read_parquet(features_path)
    primary = splits.select_primary_analysis_epochs(frame)
    importance = audits.grouped_permutation_importance(primary, model_name=args.model,
                                                       n_repeats=args.n_repeats)

    first = importance.iloc[0]
    print(f"Model: {args.model}   baseline on ds002778: AUC = {first['baseline_auc']:.3f}, "
          f"balanced accuracy = {first['baseline_balanced_accuracy']:.3f}\n")
    for grouping in ["family", "region"]:
        print(f"--- by {grouping} (drop when shuffled; higher = more relied on) ---")
        for _, row in importance[importance["grouping"] == grouping].iterrows():
            print(f"  {row['group']:<20} AUC drop {row['auc_drop_mean']:+.3f} +/- {row['auc_drop_std']:.3f}   "
                  f"bal.acc drop {row['bacc_drop_mean']:+.3f}")
        print()

    out_path = config.RESULTS_DIR / "feature_importance.csv"
    importance.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
