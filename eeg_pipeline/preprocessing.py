"""
Phase 3 - Preprocessing.

Turns one harmonized recording into clean, fixed-length epochs, applying the
counter-measures for Risk 9 in PROJECT_PLAN.md (artifacts masquerading as
signal):

1. Band-pass filter (1-45 Hz) and mains notch filter - removes drift and
   powerline interference without touching the bands features.py analyses.
2. ICA-based blink/eye-movement removal. None of the three datasets offers a
   *consistent* dedicated EOG channel across the whole pool (ds004584 has
   none at all; ds002778's EXG channels are of undocumented individual
   purpose; ds003490's VEOG is dataset-specific) - and the harmonized montage
   in harmonization.py deliberately keeps only the shared scalp channels
   anyway. So blink components are identified the standard reference-free way:
   correlate each ICA component with the frontal electrodes (Fp1/Fp2), which
   sit almost on top of the eyes and pick up blinks strongly regardless of
   which system recorded the data.
3. Fixed-length epoching with a peak-to-peak amplitude rejection threshold,
   dropping the segments blinks/movement/muscle artifact still contaminate
   after ICA.

Each recording is processed independently, so a single subject's noisy data or
unusual montage can only cost that one recording - it never aborts the batch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import mne
import numpy as np

from . import harmonization

# Analysis band: wide enough for delta-gamma features, narrow enough to avoid
# slow drift below 1 Hz and the worst of muscle/EMG contamination above 45 Hz.
BANDPASS = (1.0, 45.0)

# Both US sites (UCSD, U. Iowa, UNM) use 60 Hz mains.
NOTCH_FREQ = 60.0

# Fixed-length epoching. 4 s balances spectral resolution (0.25 Hz bins) against
# having enough independent windows per ~2-3 minute recording; 50% overlap
# roughly doubles the epoch count at the cost of adjacent epochs not being
# fully independent - acceptable here since epochs are aggregated per subject
# before any train/test decision is made (Risk 2 - subject-level splitting).
EPOCH_LENGTH = 4.0
EPOCH_OVERLAP = 2.0

# Peak-to-peak rejection threshold (volts). 150 uV is a standard scalp-EEG
# starting point; comfortably rejects residual blink/movement/muscle bursts
# that ICA does not fully remove, without discarding genuine high-amplitude
# but clean activity.
REJECT_PTP = 150e-6

# Frontal channels used as an EOG proxy for automatic ICA blink detection -
# present in the harmonized 30-channel montage for every dataset.
FRONTAL_PROXY = ["Fp1", "Fp2"]

N_ICA_COMPONENTS = 15


@dataclass
class PreprocessResult:
    """Outcome of preprocessing one recording."""

    recording_uid: str
    ok: bool
    epochs: Optional["mne.Epochs"] = None
    n_epochs_kept: int = 0
    n_epochs_dropped: int = 0
    n_ica_excluded: int = 0
    error: Optional[str] = None


def _fit_ica_and_clean(raw, n_components: int = N_ICA_COMPONENTS):
    """Fit ICA and remove components correlated with frontal (blink-proxy) channels."""
    proxies = [ch for ch in FRONTAL_PROXY if ch in raw.ch_names]

    ica = mne.preprocessing.ICA(
        n_components=min(n_components, len(raw.ch_names) - 1),
        method="fastica",
        random_state=97,  # fixed seed: preprocessing must be reproducible run to run
        max_iter="auto",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica.fit(raw, verbose=False)

    excluded = []
    if proxies:
        for proxy in proxies:
            bad_idx, _scores = ica.find_bads_eog(raw, ch_name=proxy, verbose=False)
            excluded.extend(bad_idx)
        excluded = sorted(set(excluded))

    ica.exclude = excluded
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica.apply(raw, verbose=False)

    return raw, len(excluded)


def preprocess_recording(adapter, rec, channels: list, sfreq: float = harmonization.TARGET_SFREQ) -> PreprocessResult:
    """
    Run the full preprocessing chain on one recording: load -> harmonize ->
    filter -> ICA clean -> epoch -> reject. Never raises - failures are
    captured in the returned result so a batch run can continue past them.
    """
    try:
        raw = adapter.load_raw(rec, preload=True)
        raw = harmonization.harmonize(raw, rec.dataset, channels, sfreq)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.filter(l_freq=BANDPASS[0], h_freq=BANDPASS[1], verbose=False)
            raw.notch_filter(NOTCH_FREQ, verbose=False)

        raw, n_excluded = _fit_ica_and_clean(raw)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            epochs = mne.make_fixed_length_epochs(
                raw, duration=EPOCH_LENGTH, overlap=EPOCH_OVERLAP, preload=True, verbose=False
            )
        n_before = len(epochs)
        epochs.drop_bad(reject=dict(eeg=REJECT_PTP), verbose=False)
        n_after = len(epochs)

        return PreprocessResult(
            recording_uid=rec.recording_uid,
            ok=n_after > 0,
            epochs=epochs if n_after > 0 else None,
            n_epochs_kept=n_after,
            n_epochs_dropped=n_before - n_after,
            n_ica_excluded=n_excluded,
            error=None if n_after > 0 else "All epochs rejected",
        )
    except Exception as exc:  # noqa: BLE001 - one bad recording must not stop the batch
        return PreprocessResult(
            recording_uid=rec.recording_uid,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )
