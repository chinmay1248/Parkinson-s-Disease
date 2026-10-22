#!/usr/bin/env python
"""
run_all.py - Reproduce the whole project with one command.

Runs every stage in order, each as its own process (exactly as if run by hand),
and stops at the first failure so a later stage never runs on stale inputs.

Stages 1-3 need the raw EEG datasets (see README) and are the slow ones - on a
home connection, run them on Colab and start here from stage 4 once
results/features.parquet is in place.

    stage  script
    1      run_phase1.py            Phase 1   explore / validate ds002778
    2      run_phase2.py            Phase 2   inventory + harmonize all datasets
    3      run_phase3_4.py          Phase 3+4 preprocess + features.parquet
    4      run_phase5.py            Phase 5   leakage-safe splits
    5      run_phase6.py            Phase 6   train + evaluate models
    6      run_phase7.py            Phase 7   confound audits
    7      run_interpretability.py  Phase 7   feature importance
    8      train_final_model.py     Phase 8   final model
    9      make_visualizations.py   Phase 8   figures/

Usage
-----
    python scripts/run_all.py               # everything
    python scripts/run_all.py --from 4      # skip the raw-EEG stages
    python scripts/run_all.py --from 4 --to 5
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
STAGES = [
    "run_phase1.py",
    "run_phase2.py",
    "run_phase3_4.py",
    "run_phase5.py",
    "run_phase6.py",
    "run_phase7.py",
    "run_interpretability.py",
    "train_final_model.py",
    "make_visualizations.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", type=int, default=1, help="First stage to run (1-%d)" % len(STAGES))
    parser.add_argument("--to", dest="end", type=int, default=len(STAGES), help="Last stage to run")
    args = parser.parse_args()
    if not 1 <= args.start <= args.end <= len(STAGES):
        parser.error(f"need 1 <= --from <= --to <= {len(STAGES)}")

    started_all = time.time()
    for stage in range(args.start, args.end + 1):
        script = STAGES[stage - 1]
        print(f"\n{'#' * 72}\n# Stage {stage}/{len(STAGES)}: {script}\n{'#' * 72}", flush=True)
        started = time.time()
        # Run from the repo root so relative paths behave as in the README.
        result = subprocess.run([sys.executable, str(SCRIPTS_DIR / script)], cwd=SCRIPTS_DIR.parent)
        if result.returncode != 0:
            print(f"\n[FATAL] {script} failed (exit {result.returncode}) - stopping.", file=sys.stderr)
            return result.returncode
        print(f"[ok] {script} ({(time.time() - started) / 60:.1f} min)", flush=True)

    print(f"\nAll stages {args.start}-{args.end} finished in {(time.time() - started_all) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
