#!/usr/bin/env python
"""
predict_patient.py - Run the trained model on ONE new patient's raw EEG file.

This is a research prototype, not a diagnostic tool. It reruns the same
processing chain the training pipeline uses (harmonize -> preprocess ->
extract features), then scores each epoch with the final saved model
(train_final_model.py) and reports one aggregated probability for the
subject.

Requirements on the input file:
  - Resting-state, eyes-open EEG, standard 10-20 channel naming
    (Fp1, Fz, Cz, C3, C4, Oz, etc.) - whatever electrode layout the recording
    system uses, as long as channel names match the 10-20 system.
  - At least the 30 channels listed in the saved model bundle. Missing
    channels are a hard error (see harmonization.pick_common_channels) rather
    than a silent, misleading prediction.
  - A format MNE can read: .bdf, .edf, .set (EEGLAB), or .fif.

Usage:
    python scripts/predict_patient.py --eeg path/to/recording.edf
    python scripts/predict_patient.py --eeg path/to/recording.bdf --age 67 --sex M

    # an independent dataset never used in training (Tel Aviv); its missing Cz
    # reference is detected and restored automatically (or pass --reference-channel Cz)
    python scripts/predict_patient.py --eeg data/ds007526/sub-001_task-rest_eeg.set

    # fair test on a patient the model never saw (see train_final_model.py --exclude-dataset)
    python scripts/predict_patient.py --model results/holdout_model_no_ds002778.joblib --eeg <ds002778 file>
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import mne
import numpy as np
import pandas as pd

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eeg_pipeline import config, datasets, features as feat_mod, harmonization, preprocessing

MODEL_PATH = config.RESULTS_DIR / "final_model.joblib"

READERS = {
    ".bdf": mne.io.read_raw_bdf,
    ".edf": mne.io.read_raw_edf,
    ".set": mne.io.read_raw_eeglab,
    ".fif": mne.io.read_raw_fif,
}


def load_raw(path: Path, channels: list, reference_channel: str | None = None):
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {sorted(READERS)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = reader(str(path), preload=True, verbose=False)
    # Some systems store EOG electrodes typed as EEG (EOG1..EOG4), and some
    # store the reference electrode as an all-zero placeholder (e.g. "VREF") -
    # neither belongs in the average reference.
    flat = [ch for ch, std in zip(raw.ch_names, raw.get_data().std(axis=1)) if std == 0]
    drop = [ch for ch in raw.ch_names
            if ch in datasets.NON_SCALP or ch.startswith(("EXG", "EOG")) or ch in flat]
    if drop:
        raw.drop_channels(drop)
    # A flat placeholder means the file was recorded against a reference
    # electrode it does not contain. If exactly one model channel is missing,
    # that is the reference - restore it without needing --reference-channel.
    missing = [ch for ch in channels if ch not in raw.ch_names]
    if reference_channel is None and flat and len(missing) == 1:
        reference_channel = missing[0]
        print(f"  {missing[0]} is missing and {flat} is a flat reference placeholder - "
              f"restoring {missing[0]} as the reference electrode")
    # Same reconstruction as harmonization.restore_reference_channel: the
    # electrode used as the recording reference is absent from the file.
    if reference_channel and reference_channel not in raw.ch_names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.add_reference_channels(raw, reference_channel, copy=False)
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eeg", required=True, type=Path, help="Path to the patient's raw EEG file")
    parser.add_argument("--age", type=float, default=None, help="Patient age (optional, informational only)")
    parser.add_argument("--sex", choices=["M", "F"], default=None, help="Patient sex (optional, informational only)")
    parser.add_argument("--model", type=Path, default=MODEL_PATH,
                        help="Saved model bundle (default: results/final_model.joblib)")
    parser.add_argument("--reference-channel", default=None,
                        help="Electrode the recording was referenced to, if it is missing from the file "
                             "(e.g. Cz for OpenNeuro ds007526)")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"[FATAL] {args.model} not found - run train_final_model.py first.", file=sys.stderr)
        return 1
    if not args.eeg.exists():
        print(f"[FATAL] EEG file not found: {args.eeg}", file=sys.stderr)
        return 1

    bundle = joblib.load(args.model)
    model, feature_cols, channels = bundle["model"], bundle["feature_columns"], bundle["channels"]
    positive_label = bundle["positive_label"]

    print(f"Loaded model: {bundle['model_name']} "
          f"(trained on {bundle['n_training_epochs']} epochs, {bundle['n_training_subjects']} subjects "
          f"from {', '.join(bundle['trained_on_datasets'])})")
    print(f"Processing {args.eeg.name} ...")

    try:
        raw = load_raw(args.eeg, channels, args.reference_channel)
        raw = harmonization.apply_average_reference(raw)
        raw = harmonization.pick_common_channels(raw, channels)
        raw = harmonization.resample_to_target(raw)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.filter(l_freq=preprocessing.BANDPASS[0], h_freq=preprocessing.BANDPASS[1], verbose=False)
            raw.notch_filter(preprocessing.NOTCH_FREQ, verbose=False)

        raw, n_ica_excluded = preprocessing._fit_ica_and_clean(raw)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            epochs = mne.make_fixed_length_epochs(
                raw, duration=preprocessing.EPOCH_LENGTH, overlap=preprocessing.EPOCH_OVERLAP,
                preload=True, verbose=False,
            )
        n_before = len(epochs)
        epochs.drop_bad(reject=dict(eeg=preprocessing.REJECT_PTP), verbose=False)
        n_after = len(epochs)
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL] Preprocessing failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if n_after == 0:
        print("[FATAL] Every epoch was rejected as artifact-contaminated - cannot predict.", file=sys.stderr)
        return 1

    print(f"  kept {n_after}/{n_before} clean 4s epochs ({n_ica_excluded} ICA components removed as blinks)")

    class _Rec:  # minimal stand-in, extract_recording_features only reads these attributes
        dataset, subject_uid, subject, session, recording_uid = "new_patient", "new_patient/sub-1", "sub-1", None, "new_patient/sub-1/single"
        group, age, sex, medication = None, args.age, args.sex, None

    epoch_features = feat_mod.extract_recording_features(epochs, _Rec())
    X = epoch_features[feature_cols].to_numpy()

    proba = model.predict_proba(X)
    pd_col = list(model.classes_).index(positive_label)
    epoch_pd_proba = proba[:, pd_col]

    subject_pd_proba = float(np.mean(epoch_pd_proba))
    prediction = positive_label if subject_pd_proba >= 0.5 else "HC"
    prediction_label = "Parkinson's (PD)" if prediction == positive_label else "Healthy Control (HC)"

    print("\n" + "=" * 60)
    print("PREDICTION")
    print("=" * 60)
    print(f"  Epochs scored          : {n_after}")
    print(f"  Mean P(Parkinson's)    : {subject_pd_proba:.3f}")
    print(f"  Epoch-level range      : {epoch_pd_proba.min():.3f} - {epoch_pd_proba.max():.3f}")
    print(f"  Prediction (0.5 cutoff): {prediction_label}")
    print("=" * 60)
    print("\nThis is a research prototype (validated at ~69-74% balanced accuracy on")
    print("held-out data, see docs/report/PROJECT_REPORT.md). It is NOT a diagnostic")
    print("tool and must never be used as a substitute for clinical evaluation by a")
    print("neurologist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
