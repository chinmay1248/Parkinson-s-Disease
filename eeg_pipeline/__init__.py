"""
eeg_pipeline
============

A small, extensible package for working with the OpenNeuro ds002778
resting-state EEG dataset (UC San Diego Parkinson's Disease dataset).

Current scope (no machine learning yet):
    1. exploration.py   - Step 1: dataset/participant exploration
    2. validation.py    - Step 2: EEG file/consistency validation
    3. visualization.py - Step 3: example EEG plots + dataset-level analysis

The modules are deliberately kept independent (exploration does not import
validation, etc.) and communicate only through pandas DataFrames / CSV files
in ``results/``. That separation is what lets a later preprocessing/ML stage
(e.g. ``eeg_pipeline/preprocessing.py``, ``eeg_pipeline/features.py``) be
added without having to touch this code.
"""
