#!/usr/bin/env python
"""
run_phase7.py - Phase 7: confound audits & interpretability.

Runs the three audits that decide whether Phase 6's accuracy numbers are
trustworthy (PROJECT_PLAN.md's evaluation protocol, items 6-8):
    1. Dataset-origin adversarial check (Risk 1)
    2. Age/sex-only baseline (Risk 3)
    3. Permutation test (Risk 8)

Uses logistic_regression as the audited model - it was Phase 6's best
generalizer on the leave-one-dataset-out experiment (73.5% vs SVM's 67.9% and
Random Forest's 67.5%), so it is the most defensible candidate for "the
result," and therefore the one worth the scrutiny.

Usage
-----
    python scripts/run_phase7.py
    python scripts/run_phase7.py --n-permutations 50   # faster, coarser p-value
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import audits, config, splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="logistic_regression",
                        choices=["logistic_regression", "svm_rbf", "random_forest"])
    parser.add_argument("--n-permutations", type=int, default=audits.N_PERMUTATIONS)
    args = parser.parse_args()

    features_path = config.RESULTS_DIR / "features.parquet"
    if not features_path.exists():
        print(f"[FATAL] {features_path} not found - run run_phase3_4.py first.", file=sys.stderr)
        return 1

    print("=" * 72)
    print("PHASE 7 - CONFOUND AUDITS")
    print("=" * 72)
    print(f"Audited model: {args.model}\n")

    frame = pd.read_parquet(features_path)
    primary = splits.select_primary_analysis_epochs(frame)

    results = {}

    print("--- Audit 1/3: dataset-origin adversarial check (Risk 1) ---")
    started = time.time()
    origin = audits.dataset_origin_audit(primary, model_name=args.model)
    print(f"  balanced accuracy = {origin['balanced_accuracy_mean']:.3f} +/- "
          f"{origin['balanced_accuracy_std']:.3f}  (chance = {origin['chance_level']:.3f})")
    print(f"  verdict: {origin['verdict']}  ({time.time() - started:.0f}s)\n")
    results["dataset_origin"] = origin

    print("--- Audit 2/3: age/sex-only baseline (Risk 3) ---")
    started = time.time()
    demo = audits.demographic_only_baseline(primary, model_name=args.model)
    print(f"  balanced accuracy (age+sex only) = {demo['balanced_accuracy_mean']:.3f} +/- "
          f"{demo['balanced_accuracy_std']:.3f}  ({time.time() - started:.0f}s)\n")
    results["demographic_baseline"] = demo

    # The observed accuracy the permutation test judges against: Phase 6's
    # real CV result for this model, read back from its saved summary so the
    # comparison uses the exact number already reported, not a recomputation.
    model_summary_path = config.RESULTS_DIR / "model_summary.csv"
    if not model_summary_path.exists():
        print(f"[FATAL] {model_summary_path} not found - run run_phase6.py first.", file=sys.stderr)
        return 1
    summary = pd.read_csv(model_summary_path)
    observed = summary.loc[summary["model"] == args.model, "cv_balanced_accuracy_mean"].iloc[0]

    print(f"--- Audit 3/3: permutation test (Risk 8), {args.n_permutations} permutations ---")
    print(f"  (this is the slow one - expect roughly "
          f"{args.n_permutations * 3 / 60:.0f}-{args.n_permutations * 4 / 60:.0f} minutes)")
    started = time.time()
    perm = audits.permutation_test(
        primary, observed_balanced_accuracy=observed, model_name=args.model,
        n_permutations=args.n_permutations,
    )
    elapsed = time.time() - started
    print(f"  observed = {perm['observed_balanced_accuracy']:.3f}  "
          f"null = {perm['null_mean']:.3f} +/- {perm['null_std']:.3f}")
    print(f"  p-value = {perm['p_value']:.4f}  -> {perm['verdict']}  ({elapsed / 60:.1f} min)\n")
    results["permutation_test"] = perm

    report = pd.DataFrame([
        {"audit": "dataset_origin", **origin},
        {"audit": "demographic_baseline", **demo},
        {"audit": "permutation_test", **perm},
    ])
    out_path = config.RESULTS_DIR / "confound_audit_report.csv"
    report.to_csv(out_path, index=False)

    print("=" * 72)
    print("PHASE 7 SUMMARY")
    print("=" * 72)
    print(f"1. Dataset-origin check : {origin['balanced_accuracy_mean']:.3f} vs chance "
          f"{origin['chance_level']:.3f}  -> {origin['verdict']}")
    print(f"2. Age/sex-only floor   : {demo['balanced_accuracy_mean']:.3f}  "
          f"(the real model must clearly beat this)")
    print(f"3. Permutation p-value  : {perm['p_value']:.4f}  -> {perm['verdict']}")
    print(f"\nSaved -> {out_path}")
    print("\nPhase 7 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
