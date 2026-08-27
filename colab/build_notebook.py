"""
Generate the Colab notebook for this project.

The notebook is generated from this script rather than hand-written so the
JSON stays valid and the cell contents can be kept under version control and
regenerated whenever the pipeline changes.

    python colab/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "PD_EEG_Pipeline_Colab.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


CELLS = [
    md(
        """
# Parkinson's Disease Detection from EEG — Cloud Pipeline

Runs the heavy stages of the project (dataset download, validation,
harmonization, and later preprocessing + feature extraction) on Colab, where the
OpenNeuro S3 download is 1–2 orders of magnitude faster than a home connection.

**How to use this notebook**

1. `Runtime → Change runtime type → CPU` (no GPU needed — the planned models are
   logistic regression / SVM / random forest, which are CPU-bound and fast).
2. Run the cells top to bottom.
3. The final cell saves a small features file to Google Drive; everything after
   that (model training, confound audits) runs fine on a laptop.

**Important:** Colab storage is wiped when the session ends. The ~9 GB of raw
EEG is *disposable* — it can always be re-downloaded in minutes. The only
artifact worth preserving is the small features table.
        """
    ),
    md("## 1. Install dependencies"),
    code(
        """
# MNE is not preinstalled on Colab. The rest usually are, but pin them anyway
# so the notebook behaves identically for every team member.
!pip install -q "mne>=1.6" "pandas>=2.0" "scikit-learn>=1.3" pyarrow
import mne, pandas, sklearn
print("mne", mne.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__)
        """
    ),
    md(
        """
## 2. Get the project code

Two options — pick whichever your team is using.

**Option A (recommended): clone from GitHub.** Push this project to a repo once,
then every teammate and every fresh Colab session gets the identical code with
one command.

**Option B: upload `eeg_pipeline.zip`.** Use the file browser on the left, or the
upload cell below. You will need to redo this each session, which is why Option A
is worth the ten minutes of setup.
        """
    ),
    code(
        """
# --- Option A: clone from GitHub (edit the URL, then run) ---
# !git clone https://github.com/<your-username>/<your-repo>.git project
# %cd project

# --- Option B: upload eeg_pipeline.zip from your machine ---
import os
from pathlib import Path

if not Path("eeg_pipeline").exists():
    from google.colab import files
    print("Select eeg_pipeline.zip from your computer...")
    uploaded = files.upload()
    for name in uploaded:
        if name.endswith(".zip"):
            !unzip -q -o "{name}"
            print("unzipped", name)

assert Path("eeg_pipeline").exists(), "eeg_pipeline/ not found - use Option A or B above"
print("code ready:", sorted(p.name for p in Path("eeg_pipeline").glob("*.py")))
        """
    ),
    md(
        """
## 3. Point the pipeline at Colab storage

`PD_EEG_DATA_DIR` is the one environment variable that makes the identical code
run unmodified on a laptop and here — no code edits, no per-machine branches.
        """
    ),
    code(
        """
import os
os.environ["PD_EEG_DATA_DIR"] = "/content/data"

from eeg_pipeline import config
print("data dir:", config.DATA_DIR)
print("free disk:")
!df -h /content | tail -1
        """
    ),
    md(
        """
## 4. Download the datasets

Pulled straight from OpenNeuro's public S3 bucket in parallel. Expect a few
minutes rather than the several hours the same transfer takes on a home
connection.

Re-running this cell is safe — files already present are skipped, so an
interrupted download resumes where it stopped.
        """
    ),
    code(
        """
from pathlib import Path
from eeg_pipeline import fetch

DATA = Path("/content/data")

# ds002778 is the held-out external test set (Risk 4 in PROJECT_PLAN.md).
# ds004584 + ds003490 are the pooled training data.
for ds in ["ds002778", "ds004584", "ds003490"]:
    fetch.download_dataset(ds, DATA / ds, workers=16)

!du -sh /content/data/*
        """
    ),
    md(
        """
## 5. Phase 2 — inventory, validation, harmonization

Confirms what was downloaded, that every recording opens, how the PD/HC groups
compare on age (Risk 3), and which channels are shared across all three datasets
(Risk 1).
        """
    ),
    code(
        """
!python run_phase2.py
        """
    ),
    code(
        """
# Inspect the Phase 2 outputs directly.
import pandas as pd

inv = pd.read_csv("results/multi_dataset_inventory.csv")
print("Unique subjects per dataset and group:")
print(inv.drop_duplicates("subject_uid").groupby(["dataset", "group"]).size().to_string())

print("\\nHarmonized montage:")
print(open("results/harmonization_report.txt").read())
        """
    ),
    md(
        """
## 6. Phase 3 + 4 — preprocessing and feature extraction

*(Added once those modules exist — this is the next build step.)*

This is the expensive part: filtering, ICA artifact removal, epoching, and
spectral feature extraction across ~270 recordings. It runs once, and collapses
roughly 9 GB of raw EEG into a features table of a few tens of megabytes.
        """
    ),
    code(
        """
# Placeholder for Phase 3 + 4:
# !python run_phase3.py     # preprocess -> cleaned epochs
# !python run_phase4.py     # epochs -> results/features.parquet
        """
    ),
    md(
        """
## 7. Save the features (the only thing worth keeping)

Everything above is reproducible from scratch in minutes. The features table is
the artifact that all model training depends on, so persist it to Drive before
the session ends.
        """
    ),
    code(
        """
from pathlib import Path
import shutil

src = Path("results/features.parquet")
if src.exists():
    from google.colab import drive
    drive.mount("/content/drive")
    dest = Path("/content/drive/MyDrive/pd_eeg")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / src.name)
    # The Phase 2 reports are tiny and worth keeping alongside the features.
    for report in Path("results").glob("*.csv"):
        shutil.copy2(report, dest / report.name)
    print("saved to", dest)
    print(f"features size: {src.stat().st_size / 1048576:.1f} MB")
else:
    print("results/features.parquet not found - run Phase 4 first.")
        """
    ),
    md(
        """
## 8. Download results to your machine

Alternative to Drive: pull the artifacts straight down through the browser.
        """
    ),
    code(
        """
from google.colab import files
from pathlib import Path

for path in list(Path("results").glob("*.csv")) + list(Path("results").glob("*.parquet")):
    files.download(str(path))
        """
    ),
]

NOTEBOOK = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "cells": CELLS,
}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(NOTEBOOK, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
