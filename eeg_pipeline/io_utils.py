"""
Low-level filesystem / MNE I/O helpers shared by every pipeline stage.

Isolating "how do I find and open a file" here means the exploration,
validation and visualization modules only ever talk about *what* to do with
a Raw object, never *how* to obtain one. That boundary is exactly what a
future preprocessing pipeline (filtering, epoching, ...) will want to build
on top of, without duplicating file-discovery logic.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mne
import pandas as pd

from . import config


def group_from_subject_id(subject_id: str) -> str:
    """Map a BIDS subject id (e.g. 'sub-pd11' or 'sub-hc1') to a group label."""
    prefix = subject_id.replace("sub-", "")[:2].lower()
    return config.GROUP_LABELS.get(prefix, "Unknown")


def discover_subjects(dataset_dir: Path) -> list[str]:
    """Return every 'sub-*' folder name in the dataset, sorted for determinism."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")
    return sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and p.name.startswith("sub-"))


def discover_sessions(dataset_dir: Path, subject_id: str) -> list[str]:
    """Return every 'ses-*' folder for a subject, sorted for determinism."""
    subject_dir = dataset_dir / subject_id
    if not subject_dir.exists():
        return []
    return sorted(p.name for p in subject_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))


def find_eeg_file(dataset_dir: Path, subject_id: str, session_id: str) -> Optional[Path]:
    """Locate the *_eeg.bdf file for one subject/session, if any."""
    eeg_dir = dataset_dir / subject_id / session_id / "eeg"
    if not eeg_dir.exists():
        return None
    matches = sorted(eeg_dir.glob("*_eeg.bdf"))
    return matches[0] if matches else None


def find_channels_tsv(dataset_dir: Path, subject_id: str, session_id: str) -> Optional[Path]:
    """Locate the *_channels.tsv sidecar for one subject/session, if any."""
    eeg_dir = dataset_dir / subject_id / session_id / "eeg"
    if not eeg_dir.exists():
        return None
    matches = sorted(eeg_dir.glob("*_channels.tsv"))
    return matches[0] if matches else None


def read_bad_channels(channels_tsv: Path) -> list[str]:
    """
    Read a BIDS channels.tsv sidecar and return the channel names whose
    'status' column is anything other than 'good' (e.g. 'bad'). Returns an
    empty list if the file is missing the column or cannot be parsed.
    """
    try:
        chans = pd.read_csv(channels_tsv, sep="\t")
    except Exception:
        return []
    if "status" not in chans.columns:
        return []
    bad = chans.loc[chans["status"].astype(str).str.lower() != "good", "name"]
    return bad.tolist()


@dataclass
class RawLoadResult:
    """Outcome of one attempt to load an EEG recording, success or failure."""

    subject_id: str
    session_id: str
    bdf_path: Optional[Path]
    raw: Optional["mne.io.BaseRaw"] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.raw is not None


def safe_read_raw_bdf(
    subject_id: str,
    session_id: str,
    bdf_path: Optional[Path],
    preload: bool = False,
) -> RawLoadResult:
    """
    Attempt to load a BDF file with MNE, catching *any* exception so that one
    corrupted/unreadable recording never crashes a batch job over 30+
    subjects. Callers should check ``result.ok`` before using ``result.raw``.
    """
    if bdf_path is None:
        return RawLoadResult(subject_id, session_id, bdf_path, error="EEG file not found")
    if not bdf_path.exists():
        return RawLoadResult(subject_id, session_id, bdf_path, error=f"Path does not exist: {bdf_path}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_bdf(bdf_path, preload=preload, verbose=False)
        return RawLoadResult(subject_id, session_id, bdf_path, raw=raw)
    except Exception as exc:  # noqa: BLE001 - deliberately broad: any I/O or parsing failure counts as "corrupted"
        return RawLoadResult(subject_id, session_id, bdf_path, error=f"{type(exc).__name__}: {exc}")
