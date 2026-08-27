"""
Central configuration for the ds002778 Parkinson's EEG exploration pipeline.

Keeping every path and "magic value" in one module means later pipeline
stages (filtering, epoching, feature extraction, ML, ...) can import the
same configuration instead of re-declaring it, which keeps the whole
project consistent as it grows.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, i.e. the parent of this package)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "ds002778"
RESULTS_DIR = PROJECT_ROOT / "results"

# Step 1 outputs
DATASET_SUMMARY_CSV = RESULTS_DIR / "dataset_summary.csv"
PARTICIPANT_STATISTICS_CSV = RESULTS_DIR / "participant_statistics.csv"

# Step 2 outputs
VALIDATION_REPORT_CSV = RESULTS_DIR / "validation_report.csv"

# Step 3 outputs
RAW_EEG_PLOTS_DIR = RESULTS_DIR / "raw_EEG_plots"
PSD_PLOTS_DIR = RESULTS_DIR / "PSD_plots"
MONTAGE_PLOTS_DIR = RESULTS_DIR / "montage_plots"
DURATION_DISTRIBUTION_PNG = RESULTS_DIR / "duration_distribution.png"
CHANNEL_DISTRIBUTION_PNG = RESULTS_DIR / "channel_distribution.png"
QUALITY_REPORT_TXT = RESULTS_DIR / "quality_report.txt"

# ---------------------------------------------------------------------------
# Dataset-specific constants
# ---------------------------------------------------------------------------
# ds002778 was recorded on a Biosemi ActiveTwo system with the standard
# 32-channel 10-20 layout, 8 auxiliary "EXG" electrodes (exact placement is
# not documented in the BIDS sidecars, so they are treated as generic
# auxiliary/misc channels rather than guessed at) and one digital trigger
# ("Status") channel -> 41 channels total. See any *_eeg.json sidecar.
MONTAGE_NAME = "biosemi32"
AUX_CHANNEL_PREFIX = "EXG"
TRIGGER_CHANNEL = "Status"
EXPECTED_SFREQ = 512.0
EXPECTED_N_CHANNELS = 41

# Sensorimotor channels of particular interest for Parkinson's beta-band
# studies (over left/right/central motor cortex).
MOTOR_CHANNELS = ["C3", "Cz", "C4"]

# BIDS subject-id prefix -> human-readable group label.
GROUP_LABELS = {"pd": "Parkinsons", "hc": "Healthy Control"}


# ---------------------------------------------------------------------------
# Phase 2 - multi-dataset configuration
# ---------------------------------------------------------------------------
# New datasets are downloaded into data/. ds002778 predates that convention and
# still lives at the project root, so each dataset is resolved independently:
# data/<name> is preferred, with the project root as a fallback. This keeps the
# Phase 1 pipeline working unchanged while new datasets follow the plan layout.
# The data directory can be redirected with the PD_EEG_DATA_DIR environment
# variable. This is what lets the identical code run unmodified on a laptop and
# in a cloud notebook (Colab/Kaggle), where the datasets live somewhere else
# entirely - no code edits, no per-environment branches.
DATA_DIR = Path(os.environ.get("PD_EEG_DATA_DIR", PROJECT_ROOT / "data"))


def resolve_dataset_dir(name: str) -> Path:
    """Return the on-disk location of a dataset, preferring data/<name>."""
    candidate = DATA_DIR / name
    if candidate.exists():
        return candidate
    return PROJECT_ROOT / name


# Every dataset in the pooled analysis, with its role.
#   train : pooled training/validation data
#   test  : held out entirely for leave-one-dataset-out evaluation (Risk 4)
DATASET_ROLES = {
    "ds004584": "train",
    "ds003490": "train",
    "ds002778": "test",
}

def get_dataset_dirs() -> dict:
    """
    Resolve every dataset directory *now*.

    Prefer this over the module-level DATASET_DIRS snapshot: in a notebook the
    datasets are usually downloaded after this module is first imported, so a
    value captured at import time would still point at the pre-download
    fallback location.
    """
    return {name: resolve_dataset_dir(name) for name in DATASET_ROLES}


# Snapshot taken at import time; kept for convenience/backwards compatibility.
DATASET_DIRS = get_dataset_dirs()

# Phase 2 outputs
MULTI_DATASET_INVENTORY_CSV = RESULTS_DIR / "multi_dataset_inventory.csv"
MULTI_DATASET_VALIDATION_CSV = RESULTS_DIR / "multi_dataset_validation.csv"
HARMONIZATION_REPORT_TXT = RESULTS_DIR / "harmonization_report.txt"
