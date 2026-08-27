"""
Phase 2 - Multi-dataset adapters.

Each public dataset stores the *same* underlying thing (resting-state EEG plus
a PD/HC label) in a different way: different file formats, different session
conventions, different participant-table column names, and - in one case - both
eyes-open and eyes-closed data inside a single recording. This module hides all
of that behind one uniform interface so every later stage (preprocessing,
feature extraction, modelling) can treat all three datasets identically.

The key output is a list of :class:`Recording` objects. Each one carries
everything the ML stages need, most importantly ``subject_uid`` - a *globally*
unique subject identifier. All three datasets number their subjects from
``sub-001``, so without a dataset-qualified id three different people would
collide into one group and the subject-level split guarantee (Risk 2 in
PROJECT_PLAN.md) would silently break.

Verified dataset facts (see PROJECT_PLAN.md section 3):
  ds002778  Biosemi BDF, 512 Hz, 32 scalp + 8 EOG (EXG) + trigger.
            PD subjects have ses-off / ses-on; HC have ses-hc. Eyes open.
  ds004584  EEGLAB .set, 500 Hz, 63 channels, referenced to Pz (so Pz is NOT
            present as a data channel). No sessions. Eyes open throughout.
  ds003490  EEGLAB .set, 500 Hz, 63 EEG + VEOG + X/Y/Z accelerometer.
            ses-01/ses-02 with medication state counterbalanced PER SUBJECT
            (read it from participants.tsv - never assume ses-01 == OFF).
            The Rest recording contains BOTH an eyes-closed and an eyes-open
            block; only the eyes-open span is comparable to the other datasets.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import mne
import pandas as pd

# Canonical group labels used from Phase 2 onwards. The exploration/validation
# modules (Phase 1) use longer human-readable labels; these short ones are what
# the modelling code keys on.
PD = "PD"
HC = "HC"

# Channels that are never scalp EEG and must be dropped before harmonization.
# X/Y/Z in ds003490 are a hand accelerometer - if left in, a model could
# trivially "detect" Parkinson's from tremor recorded by an accelerometer
# rather than from the EEG, which would invalidate the premise of the project.
NON_SCALP = {"VEOG", "HEOG", "EOG", "X", "Y", "Z", "Status", "STI 014"}


@dataclass
class Recording:
    """One continuous resting-state EEG recording, from any dataset."""

    dataset: str
    subject: str                      # dataset-local id, e.g. "sub-001"
    session: Optional[str]
    group: str                        # PD or HC
    path: Path
    fmt: str                          # "bdf" | "eeglab"
    age: Optional[float] = None
    sex: Optional[str] = None
    medication: Optional[str] = None  # "ON" | "OFF" | None (controls / n/a)
    crop: Optional[tuple] = None      # (tmin, tmax) eyes-open span, seconds
    extra: dict = field(default_factory=dict)

    @property
    def subject_uid(self) -> str:
        """Globally unique subject id - the grouping key for all CV splits."""
        return f"{self.dataset}/{self.subject}"

    @property
    def recording_uid(self) -> str:
        return f"{self.dataset}/{self.subject}/{self.session or 'single'}"


def _read_tsv(path: Path) -> pd.DataFrame:
    """Read a BIDS .tsv as plain strings, so 'n/a' never becomes NaN silently."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


class DatasetAdapter(ABC):
    """Uniform interface over one BIDS EEG dataset."""

    name = "unknown"

    def __init__(self, root: Path):
        self.root = Path(root)

    def available(self) -> bool:
        return self.root.exists() and (self.root / "participants.tsv").exists()

    @abstractmethod
    def iter_recordings(self) -> Iterator[Recording]:
        """Yield every usable resting-state recording in this dataset."""

    def load_raw(self, rec: Recording, preload: bool = True):
        """
        Load a recording, drop non-scalp channels, and apply the eyes-open crop
        where one is defined. Format differences are resolved here so callers
        never need to know whether the source was BDF or EEGLAB.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if rec.fmt == "bdf":
                raw = mne.io.read_raw_bdf(rec.path, preload=preload, verbose=False)
            elif rec.fmt == "eeglab":
                raw = mne.io.read_raw_eeglab(rec.path, preload=preload, verbose=False)
            else:
                raise ValueError(f"Unsupported format: {rec.fmt}")

        drop = [ch for ch in raw.ch_names if ch in NON_SCALP or ch.startswith("EXG")]
        if drop:
            raw.drop_channels(drop)

        # Crop to the eyes-open block (ds003490 only). Done before any filtering
        # so that filter edge artifacts fall outside the analysed span.
        if rec.crop is not None:
            tmin, tmax = rec.crop
            tmax = min(tmax, raw.times[-1])
            if tmax > tmin:
                raw.crop(tmin=max(0.0, tmin), tmax=tmax)

        return raw


class Ds002778Adapter(DatasetAdapter):
    """UC San Diego resting-state PD dataset (Biosemi BDF). Held-out test set."""

    name = "ds002778"

    def iter_recordings(self) -> Iterator[Recording]:
        participants = _read_tsv(self.root / "participants.tsv").set_index("participant_id")

        subject_dirs = sorted(p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("sub-"))
        for subject_dir in subject_dirs:
            subject = subject_dir.name
            # Group comes from the id prefix: sub-pd* / sub-hc*.
            group = PD if subject.replace("sub-", "").startswith("pd") else HC
            row = participants.loc[subject] if subject in participants.index else None

            session_dirs = sorted(p for p in subject_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))
            for session_dir in session_dirs:
                session = session_dir.name
                eeg_dir = session_dir / "eeg"
                matches = sorted(eeg_dir.glob("*_eeg.bdf")) if eeg_dir.exists() else []
                if not matches:
                    continue

                # ses-off / ses-on encode medication state directly in the name.
                medication = {"ses-off": "OFF", "ses-on": "ON"}.get(session)

                yield Recording(
                    dataset=self.name,
                    subject=subject,
                    session=session,
                    group=group,
                    path=matches[0],
                    fmt="bdf",
                    age=float(row["age"]) if row is not None and row["age"] else None,
                    sex=row["gender"].strip().upper() if row is not None and row["gender"] else None,
                    medication=medication,
                )


class Ds004584Adapter(DatasetAdapter):
    """University of Iowa 'Rest eyes open' dataset (EEGLAB). Primary training data."""

    name = "ds004584"

    def iter_recordings(self) -> Iterator[Recording]:
        participants = _read_tsv(self.root / "participants.tsv").set_index("participant_id")

        for subject, row in participants.iterrows():
            eeg_dir = self.root / subject / "eeg"
            matches = sorted(eeg_dir.glob("*_task-Rest_eeg.set")) if eeg_dir.exists() else []
            if not matches:
                continue

            # GROUP column holds "PD" / "Control".
            group = PD if row["GROUP"].strip().upper() == "PD" else HC

            yield Recording(
                dataset=self.name,
                subject=subject,
                session=None,
                group=group,
                path=matches[0],
                fmt="eeglab",
                age=float(row["AGE"]) if row["AGE"] else None,
                sex=row["GENDER"].strip().upper() if row["GENDER"] else None,
                medication=None,  # medication state not differentiated in this dataset
                extra={"MOCA": row.get("MOCA", ""), "UPDRS": row.get("UPDRS", "")},
            )


class Ds003490Adapter(DatasetAdapter):
    """
    UNM oddball+rest dataset (EEGLAB).

    Two dataset-specific hazards are handled here:

    1. Each Rest recording contains an eyes-closed block AND an eyes-open block,
       in an order counterbalanced across subjects. Alpha power differs
       dramatically between the two, so only the eyes-open span is extracted -
       otherwise eye state, not the disease, could drive the features.
    2. Medication state is per-subject, not per-session: some subjects were ON
       at ses-01, others OFF. It is read from the sess1_Med / sess2_Med columns.
    """

    name = "ds003490"
    EYES_OPEN_MARKER = "eyes open"
    # Seconds trimmed from each end of the eyes-open block, so the transition
    # into and out of the spoken instruction is not included.
    EDGE_PAD = 2.0

    def _eyes_open_span(self, events_tsv: Path):
        """Return (tmin, tmax) of the eyes-open block from a BIDS events file."""
        if not events_tsv.exists():
            return None
        try:
            events = _read_tsv(events_tsv)
        except Exception:
            return None
        if "trial_type" not in events.columns or "onset" not in events.columns:
            return None

        mask = events["trial_type"].str.lower().str.startswith(self.EYES_OPEN_MARKER)
        onsets = pd.to_numeric(events.loc[mask, "onset"], errors="coerce").dropna()
        if onsets.empty:
            return None

        return (float(onsets.min()) + self.EDGE_PAD, float(onsets.max()) - self.EDGE_PAD)

    def iter_recordings(self) -> Iterator[Recording]:
        participants = _read_tsv(self.root / "participants.tsv").set_index("participant_id")

        for subject, row in participants.iterrows():
            subject_dir = self.root / subject
            if not subject_dir.exists():
                continue

            group = PD if row["Group"].strip().upper() == "PD" else HC
            # Map session -> medication state from this subject's own columns.
            med_by_session = {
                "ses-01": row.get("sess1_Med", "").strip().upper(),
                "ses-02": row.get("sess2_Med", "").strip().upper(),
            }

            session_dirs = sorted(p for p in subject_dir.iterdir() if p.is_dir() and p.name.startswith("ses-"))
            for session_dir in session_dirs:
                session = session_dir.name
                eeg_dir = session_dir / "eeg"
                matches = sorted(eeg_dir.glob("*_task-Rest_eeg.set")) if eeg_dir.exists() else []
                if not matches:
                    continue

                events_tsv = matches[0].with_name(matches[0].name.replace("_eeg.set", "_events.tsv"))
                crop = self._eyes_open_span(events_tsv)

                medication = med_by_session.get(session, "")
                medication = medication if medication in {"ON", "OFF"} else None

                yield Recording(
                    dataset=self.name,
                    subject=subject,
                    session=session,
                    group=group,
                    path=matches[0],
                    fmt="eeglab",
                    age=float(row["age"]) if row["age"] else None,
                    sex=(row["sex"].strip().upper()[:1] if row["sex"] else None),
                    medication=medication,
                    crop=crop,
                )


ADAPTERS = {
    Ds002778Adapter.name: Ds002778Adapter,
    Ds004584Adapter.name: Ds004584Adapter,
    Ds003490Adapter.name: Ds003490Adapter,
}


def build_adapter(name: str, root: Path) -> DatasetAdapter:
    if name not in ADAPTERS:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(ADAPTERS)}")
    return ADAPTERS[name](root)


def collect_recordings(roots: dict, skip_missing: bool = True) -> list:
    """Gather recordings from every configured dataset that is present on disk."""
    recordings = []
    for name, root in roots.items():
        adapter = build_adapter(name, root)
        if not adapter.available():
            if skip_missing:
                continue
            raise FileNotFoundError(f"Dataset '{name}' not found at {root}")
        recordings.extend(adapter.iter_recordings())
    return recordings


def recordings_to_frame(recordings: list) -> pd.DataFrame:
    """Flatten recordings into a dataframe for reporting and split construction."""
    return pd.DataFrame(
        [
            {
                "dataset": r.dataset,
                "subject": r.subject,
                "subject_uid": r.subject_uid,
                "session": r.session,
                "group": r.group,
                "age": r.age,
                "sex": r.sex,
                "medication": r.medication,
                "crop_start": r.crop[0] if r.crop else None,
                "crop_stop": r.crop[1] if r.crop else None,
                "format": r.fmt,
                "path": str(r.path),
            }
            for r in recordings
        ]
    )
