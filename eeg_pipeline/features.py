"""
Phase 4 - Feature extraction.

Converts cleaned epochs (from preprocessing.py) into a flat feature table, one
row per epoch, ready for the modelling stages. Every feature is computed
per-channel on the harmonized 30-channel montage, so feature vectors line up
position-by-position across all three datasets regardless of which system or
electrode count the recording originally had.

Feature families, chosen to connect directly to the PD-EEG literature cited in
PROJECT_PLAN.md and the project brief:

  * Relative band power (delta/theta/alpha/beta/gamma) - PD is associated with
    increased theta, decreased alpha, and abnormal beta synchronization
    (project brief, Section 5.3). "Relative" (each band as a fraction of
    0.5-45 Hz total power) rather than absolute power is deliberate: it is
    far less sensitive to per-amplifier gain differences than absolute uV^2,
    which matters when pooling three different EEG systems (Risk 1).
  * Theta/alpha and theta/beta ratios - single summary numbers that directly
    encode the PD-associated shift described above.
  * Spectral entropy - a general measure of signal complexity/regularity.
  * Hjorth parameters (activity, mobility, complexity) - time-domain measures
    of signal frequency content and complexity, cheap to compute and widely
    used in EEG classification literature.
  * Aperiodic (1/f) exponent - a simple log-log linear fit to the power
    spectrum, approximating the aperiodic background separately from the
    oscillatory bands above. Included as a lightweight alternative to a full
    specparam/FOOOF fit (an optional dependency this project does not require).

All spectral features come from one Welch PSD computed per epoch, so this
module makes one PSD pass per epoch rather than one per feature family.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# Welch PSD settings. 2 s windows on a 4 s epoch give 2 averaged segments per
# epoch (50% overlap), trading some frequency resolution (0.5 Hz bins) for
# noise averaging, which matters more than resolution at these band widths.
WELCH_WINDOW_SEC = 2.0
WELCH_OVERLAP_FRAC = 0.5


def _welch_psd(data: np.ndarray, sfreq: float):
    """Welch PSD for one epoch, all channels at once. Returns (freqs, psd[ch, freq])."""
    nperseg = int(WELCH_WINDOW_SEC * sfreq)
    noverlap = int(nperseg * WELCH_OVERLAP_FRAC)
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, noverlap=noverlap, axis=-1)
    return freqs, psd


def _band_power(freqs: np.ndarray, psd: np.ndarray) -> dict:
    """Absolute power per band, per channel, via trapezoidal integration."""
    powers = {}
    for band, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        powers[band] = np.trapezoid(psd[:, mask], freqs[mask], axis=1)
    return powers


def _spectral_entropy(psd: np.ndarray) -> np.ndarray:
    """Shannon entropy of the normalized power spectrum, per channel."""
    psd_norm = psd / (psd.sum(axis=1, keepdims=True) + 1e-20)
    return -(psd_norm * np.log2(psd_norm + 1e-20)).sum(axis=1)


def _hjorth_parameters(data: np.ndarray):
    """
    Hjorth activity, mobility and complexity, per channel.

    activity   = variance of the signal
    mobility   = sqrt(var(diff) / var(signal))
    complexity = mobility(diff) / mobility(signal)
    """
    d1 = np.diff(data, axis=-1)
    d2 = np.diff(d1, axis=-1)

    var0 = data.var(axis=-1) + 1e-20
    var1 = d1.var(axis=-1)
    var2 = d2.var(axis=-1)

    activity = var0
    mobility = np.sqrt(var1 / var0)
    mobility_d1 = np.sqrt(var2 / (var1 + 1e-20))
    complexity = mobility_d1 / (mobility + 1e-20)
    return activity, mobility, complexity


def _aperiodic_exponent(freqs: np.ndarray, psd: np.ndarray, fit_range=(2.0, 40.0)) -> np.ndarray:
    """
    Lightweight 1/f exponent: slope of a log(power) ~ log(frequency) fit.

    This approximates what a full FOOOF/specparam decomposition reports as the
    aperiodic exponent, without adding that package as a dependency. It is a
    coarser estimate (no peak removal before fitting), so it should be treated
    as a general "how steep is the spectral background" indicator rather than
    a precise oscillation-free measurement.
    """
    mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1]) & (freqs > 0)
    log_f = np.log10(freqs[mask])
    log_p = np.log10(psd[:, mask] + 1e-20)

    # Per-channel least-squares fit of log_p = slope * log_f + intercept.
    slopes = np.empty(psd.shape[0])
    design = np.vstack([log_f, np.ones_like(log_f)]).T
    for ch in range(psd.shape[0]):
        slope, _intercept = np.linalg.lstsq(design, log_p[ch], rcond=None)[0]
        slopes[ch] = slope
    return -slopes  # report as a positive exponent, matching FOOOF convention


def extract_epoch_features(data: np.ndarray, sfreq: float, ch_names: list) -> dict:
    """
    Compute every feature for one epoch's data array (n_channels, n_times).
    Returns a flat {feature_name: value} dict, one entry per channel per feature.
    """
    freqs, psd = _welch_psd(data, sfreq)
    total_power = np.trapezoid(psd, freqs, axis=1) + 1e-20

    band_power = _band_power(freqs, psd)
    entropy = _spectral_entropy(psd)
    activity, mobility, complexity = _hjorth_parameters(data)
    exponent = _aperiodic_exponent(freqs, psd)

    row = {}
    for band, power in band_power.items():
        relative = power / total_power
        for ch, value in zip(ch_names, relative):
            row[f"{band}_rel_{ch}"] = value

    theta_power, alpha_power, beta_power = band_power["theta"], band_power["alpha"], band_power["beta"]
    theta_alpha = theta_power / (alpha_power + 1e-20)
    theta_beta = theta_power / (beta_power + 1e-20)
    for ch, ta, tb in zip(ch_names, theta_alpha, theta_beta):
        row[f"theta_alpha_ratio_{ch}"] = ta
        row[f"theta_beta_ratio_{ch}"] = tb

    for ch, value in zip(ch_names, entropy):
        row[f"spec_entropy_{ch}"] = value
    for ch, value in zip(ch_names, activity):
        row[f"hjorth_activity_{ch}"] = value
    for ch, value in zip(ch_names, mobility):
        row[f"hjorth_mobility_{ch}"] = value
    for ch, value in zip(ch_names, complexity):
        row[f"hjorth_complexity_{ch}"] = value
    for ch, value in zip(ch_names, exponent):
        row[f"aperiodic_exponent_{ch}"] = value

    return row


def extract_recording_features(epochs, rec) -> pd.DataFrame:
    """
    Extract features for every epoch of one recording, tagged with subject and
    label metadata so grouping (subject-level CV) and confound audits (age,
    dataset-origin) can be done directly from the resulting table.
    """
    data = epochs.get_data(copy=False)  # (n_epochs, n_channels, n_times)
    sfreq = epochs.info["sfreq"]
    ch_names = epochs.ch_names

    rows = []
    for i in range(data.shape[0]):
        row = extract_epoch_features(data[i], sfreq, ch_names)
        row.update(
            {
                "dataset": rec.dataset,
                "subject_uid": rec.subject_uid,
                "subject": rec.subject,
                "session": rec.session,
                "recording_uid": rec.recording_uid,
                "epoch_idx": i,
                "group": rec.group,
                "age": rec.age,
                "sex": rec.sex,
                "medication": rec.medication,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


# Columns that identify/describe a row rather than being model input features.
# Kept as a single source of truth so modelling code (Phase 5+) can reliably
# split "metadata" from "features" without guessing at column-name patterns.
METADATA_COLUMNS = [
    "dataset", "subject_uid", "subject", "session", "recording_uid",
    "epoch_idx", "group", "age", "sex", "medication",
]


def feature_columns(frame: pd.DataFrame) -> list:
    """Return every column in `frame` that is a feature (i.e. not metadata)."""
    return [c for c in frame.columns if c not in METADATA_COLUMNS]
