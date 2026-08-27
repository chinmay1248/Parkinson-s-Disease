"""
Phase 2 - Cross-dataset harmonization.

This module exists to defeat Risk 1 in PROJECT_PLAN.md: *site / hardware
leakage*. Pooled datasets were recorded on different amplifiers, with different
electrode montages, different sampling rates and - critically - different
reference electrodes. Any of those differences leaves a fingerprint that a
classifier can exploit to identify the recording *site* rather than the
disease. Because the datasets have different PD:HC ratios, guessing the site
partly solves the label, so the model is actively rewarded for cheating.

Four transformations bring every recording onto common ground:

1. **Reference reconstruction.** ds004584 is referenced to Pz, which means Pz
   carries no signal and is absent from its channel list, while the other two
   datasets have it. Adding Pz back as an explicit all-zero channel before
   re-referencing recovers it and lifts the shared montage from 31 to the full
   32 channels.
2. **Common average reference.** Removes the arbitrary hardware reference
   choice (Pz here, something else there), which is otherwise one of the
   strongest site fingerprints in the data.
3. **Common channel subset.** Reduce every recording to the intersection of all
   datasets' scalp channels, in one fixed order, so feature vectors are
   directly comparable position-by-position.
4. **Common sampling rate.** Resample to a single rate so that spectral
   features have identical frequency resolution everywhere.

Order matters: reference reconstruction must precede average referencing (so
the average is computed over a comparable electrode set), and channel selection
follows, so the average reference is computed over the full recorded montage
rather than the reduced one.
"""

from __future__ import annotations

import warnings

import mne

# Target sampling rate for the pooled analysis. 250 Hz divides cleanly below
# both 500 Hz (ds003490, ds004584) and 512 Hz (ds002778), and retains
# everything below the 125 Hz Nyquist - far above the 45 Hz analysis ceiling.
TARGET_SFREQ = 250.0

# Reference electrodes that are absent from a dataset's channel list because
# they were used as the recording reference. Adding them back as zeros lets
# the subsequent average reference put every dataset on equal footing.
MISSING_REFERENCE = {
    "ds004584": "Pz",
}

# Preferred anatomical ordering for the harmonized montage, so that feature
# vectors are laid out front-to-back and left-to-right in every dataset.
CHANNEL_ORDER = [
    "Fp1", "Fp2", "AF3", "AF4",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "PO3", "PO4", "O1", "Oz", "O2",
]


def compute_common_channels(channel_sets: dict, order: list = None) -> list:
    """
    Intersect the channel names of several datasets and return them in a stable,
    anatomically sensible order.

    Parameters
    ----------
    channel_sets : dict of {dataset_name: iterable of channel names}
    order : optional preferred ordering; names not listed are appended sorted.
    """
    if not channel_sets:
        return []

    order = CHANNEL_ORDER if order is None else order

    sets = [set(names) for names in channel_sets.values()]
    common = set.intersection(*sets) if sets else set()

    ordered = [ch for ch in order if ch in common]
    ordered += sorted(common - set(ordered))
    return ordered


def restore_reference_channel(raw, dataset: str):
    """
    Add back the electrode that was used as the recording reference.

    A referenced-to-Pz recording contains no Pz channel, because Pz minus Pz is
    zero by definition. MNE's ``add_reference_channels`` inserts it as an
    all-zero channel; after re-referencing to the common average it carries a
    real signal again, exactly like every other electrode.
    """
    ref = MISSING_REFERENCE.get(dataset)
    if ref and ref not in raw.ch_names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.add_reference_channels(raw, ref, copy=False)
    return raw


def apply_average_reference(raw):
    """Re-reference to the common average, neutralising the hardware reference."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def pick_common_channels(raw, channels: list):
    """
    Reduce a recording to the shared channel set, in the given order.

    Raises if a channel is missing rather than silently returning a shorter
    feature vector - a length mismatch discovered later, during modelling, is
    far harder to diagnose than a loud failure here.
    """
    missing = [ch for ch in channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"Recording is missing harmonized channels: {missing}")
    raw.pick(channels)
    raw.reorder_channels(channels)
    return raw


def resample_to_target(raw, sfreq: float = TARGET_SFREQ):
    """Resample so all datasets share one sampling rate (and thus one spectral grid)."""
    if abs(raw.info["sfreq"] - sfreq) > 1e-6:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.resample(sfreq, verbose=False)
    return raw


def harmonize(raw, dataset: str, channels: list, sfreq: float = TARGET_SFREQ):
    """
    Apply the full harmonization chain to one loaded recording.

    The step order is deliberate - see the module docstring.
    """
    raw = restore_reference_channel(raw, dataset)
    raw = apply_average_reference(raw)
    raw = pick_common_channels(raw, channels)
    raw = resample_to_target(raw, sfreq)
    return raw


def describe_harmonization(channel_sets: dict, common: list) -> str:
    """Human-readable report of what harmonization kept and discarded."""
    lines = [
        "Channel harmonization",
        "-" * 60,
        f"Target sampling rate : {TARGET_SFREQ:g} Hz",
        f"Shared channels      : {len(common)}",
        "  " + " ".join(common),
        "",
    ]
    for name, names in channel_sets.items():
        names = list(names)
        dropped = sorted(set(names) - set(common))
        restored = MISSING_REFERENCE.get(name)
        note = f"  (+{restored} restored from reference)" if restored else ""
        lines.append(f"{name}: {len(names)} scalp channels{note}")
        lines.append(f"  dropped {len(dropped)}: {' '.join(dropped) if dropped else '(none)'}")
    return "\n".join(lines)
