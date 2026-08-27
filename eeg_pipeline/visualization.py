"""
STEP 3 - EEG Visualization, plus additional dataset-level analysis plots.

For one example Parkinson's subject and one example Healthy Control subject
(the first alphabetically-sorted subject/session of each group that passed
Step 2 validation, so the choice is reproducible and known-good):
    - raw EEG trace plot
    - a dedicated plot of the C3 / Cz / C4 motor-cortex channels
    - power spectral density (PSD)
    - sensor montage, with motor-cortex channels highlighted

It also uses the full validation report (all subjects) to plot the
distribution of recording durations and channel counts across the dataset.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless/non-interactive backend: safe in any environment, incl. CI
import matplotlib.pyplot as plt
import mne
import pandas as pd

from . import config, io_utils

# Force the matplotlib-based raw browser (rather than an optional Qt backend)
# so that `show=False` reliably returns a static, savable Figure.
mne.viz.set_browser_backend("matplotlib", verbose=False)


def _prepare_raw_for_plotting(raw: "mne.io.BaseRaw") -> "mne.io.BaseRaw":
    """
    Assign sensible channel types and a standard montage so MNE's plotting
    functions (sensor layout, PSD, etc.) have electrode positions to work
    with. Auxiliary EXG channels and the digital trigger are excluded from
    the scalp montage because they are not part of the standard 10-20 layout.
    """
    type_map = {}
    for ch in raw.ch_names:
        if ch == config.TRIGGER_CHANNEL:
            type_map[ch] = "stim"
        elif ch.startswith(config.AUX_CHANNEL_PREFIX):
            type_map[ch] = "misc"
    if type_map:
        # MNE warns that reassigning e.g. EXG (EEG unit V) -> misc (unit NA) changes the
        # channel's unit; that is exactly the intended effect here, so the warning is expected.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            raw.set_channel_types(type_map, verbose=False)

    montage = mne.channels.make_standard_montage(config.MONTAGE_NAME)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_montage(montage, on_missing="ignore", verbose=False)
    return raw


def load_example_raw(dataset_dir: Path, subject_id: str, session_id: str) -> "mne.io.BaseRaw":
    """Load one subject/session fully into memory (preload=True) for plotting."""
    bdf_path = io_utils.find_eeg_file(dataset_dir, subject_id, session_id)
    if bdf_path is None:
        raise FileNotFoundError(f"No EEG file found for {subject_id}/{session_id}")
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
    return _prepare_raw_for_plotting(raw)


def plot_raw_signals(raw, subject_id: str, session_id: str, out_dir: Path) -> Path:
    """Save a static image of a 10-second window of raw scalp EEG."""
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    fig = raw.plot(
        picks=eeg_names,
        n_channels=len(eeg_names),
        duration=10,
        start=20,
        show=False,
        scalings="auto",
        title=f"Raw EEG - {subject_id} ({session_id})",
        show_scrollbars=False,
        show_scalebars=False,
    )
    # The MNE browser's `title=` sets the window title, not a visible figure
    # title, so add one explicitly for the saved static image, reserving
    # headroom above the traces so it doesn't overlap the plot border.
    fig.subplots_adjust(top=0.93)
    fig.suptitle(f"Raw EEG - {subject_id} ({session_id})")
    out_file = out_dir / f"{subject_id}_{session_id}_raw.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def plot_motor_channels(raw, subject_id: str, session_id: str, out_dir: Path) -> Optional[Path]:
    """Save a dedicated plot of the C3/Cz/C4 sensorimotor channels."""
    present = [ch for ch in config.MOTOR_CHANNELS if ch in raw.ch_names]
    if not present:
        print(f"  [warn] none of {config.MOTOR_CHANNELS} found in {subject_id}/{session_id} - skipping.")
        return None

    fig = raw.plot(
        picks=present,
        n_channels=len(present),
        duration=10,
        start=20,
        show=False,
        scalings="auto",
        title=f"Motor cortex channels (C3, Cz, C4) - {subject_id} ({session_id})",
        show_scrollbars=False,
        show_scalebars=False,
    )
    fig.subplots_adjust(top=0.9)
    fig.suptitle(f"Motor cortex channels (C3, Cz, C4) - {subject_id} ({session_id})")
    out_file = out_dir / f"{subject_id}_{session_id}_motor_channels.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def plot_psd(raw, subject_id: str, session_id: str, out_dir: Path) -> Path:
    """Compute and save the power spectral density (0.5-45 Hz) of the scalp EEG channels."""
    spectrum = raw.compute_psd(fmin=0.5, fmax=45, picks="eeg", verbose=False)
    fig = spectrum.plot(show=False, spatial_colors=True)
    fig.suptitle(f"Power Spectral Density - {subject_id} ({session_id})")
    out_file = out_dir / f"{subject_id}_{session_id}_psd.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def plot_montage(raw, subject_id: str, session_id: str, out_dir: Path) -> Path:
    """Plot sensor locations, highlighting the motor-cortex channels in a distinct color."""
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    motor_idx = [i for i, ch in enumerate(eeg_names) if ch in config.MOTOR_CHANNELS]
    other_idx = [i for i in range(len(eeg_names)) if i not in motor_idx]

    # ch_groups assigns each group its own color automatically (motor cortex vs. the rest).
    ch_groups = [motor_idx, other_idx] if motor_idx else None
    fig = raw.plot_sensors(show_names=True, show=False, kind="topomap", ch_type="eeg", ch_groups=ch_groups)
    fig.suptitle(
        f"Sensor montage - {subject_id} ({session_id})\n"
        f"(highlighted = motor cortex: {', '.join(config.MOTOR_CHANNELS)})"
    )
    out_file = out_dir / f"{subject_id}_{session_id}_montage.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def visualize_subject(dataset_dir: Path, subject_id: str, session_id: str) -> None:
    """Run the full Step-3 plotting suite for a single subject/session."""
    print(f"\n--- Visualizing {subject_id} / {session_id} ---")
    raw = load_example_raw(dataset_dir, subject_id, session_id)

    print(f"Channel names ({len(raw.ch_names)}): {raw.ch_names}")
    present_motor = [ch for ch in config.MOTOR_CHANNELS if ch in raw.ch_names]
    print(f"Motor cortex channels present: {present_motor}")

    for out_dir in (config.RAW_EEG_PLOTS_DIR, config.PSD_PLOTS_DIR, config.MONTAGE_PLOTS_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)

    raw_png = plot_raw_signals(raw, subject_id, session_id, config.RAW_EEG_PLOTS_DIR)
    motor_png = plot_motor_channels(raw, subject_id, session_id, config.RAW_EEG_PLOTS_DIR)
    psd_png = plot_psd(raw, subject_id, session_id, config.PSD_PLOTS_DIR)
    montage_png = plot_montage(raw, subject_id, session_id, config.MONTAGE_PLOTS_DIR)

    for label, path in [
        ("Raw EEG", raw_png),
        ("Motor channels", motor_png),
        ("PSD", psd_png),
        ("Montage", montage_png),
    ]:
        if path is not None:
            print(f"  Saved {label} plot -> {path}")


def pick_example_subjects(validation_report: pd.DataFrame) -> dict:
    """
    Pick one readable PD recording and one readable HC recording to
    visualize: the first subject/session (alphabetically) that passed
    Step-2 validation for each group, so the choice is reproducible.
    """
    ok = validation_report[validation_report["readable"]]
    examples = {}
    for group_key, group_label in (("pd", config.GROUP_LABELS["pd"]), ("hc", config.GROUP_LABELS["hc"])):
        candidates = ok[ok["group"] == group_label].sort_values(["participant_id", "session"])
        examples[group_key] = (
            (candidates.iloc[0]["participant_id"], candidates.iloc[0]["session"]) if not candidates.empty else None
        )
    return examples


def plot_duration_distribution(validation_report: pd.DataFrame) -> Path:
    """Histogram of recording durations, split by group (PD vs HC)."""
    ok = validation_report[validation_report["readable"]]
    fig, ax = plt.subplots(figsize=(9, 5))

    # Use one shared set of bin edges (spanning ALL readable recordings) for both
    # groups, otherwise matplotlib picks separate bin widths per call and the two
    # histograms become visually incomparable.
    all_durations = ok["duration_sec"].dropna()
    bins = 10 if all_durations.empty else pd.cut(all_durations, bins=10, retbins=True)[1]

    for group_label, color in [(config.GROUP_LABELS["hc"], "#2a9d8f"), (config.GROUP_LABELS["pd"], "#e76f51")]:
        durations = ok.loc[ok["group"] == group_label, "duration_sec"]
        if not durations.empty:
            ax.hist(durations, bins=bins, alpha=0.65, label=group_label, color=color)
    ax.set_xlabel("Recording duration (seconds)")
    ax.set_ylabel("Number of recordings")
    ax.set_title("Recording Duration Distribution")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.DURATION_DISTRIBUTION_PNG, dpi=150)
    plt.close(fig)
    return config.DURATION_DISTRIBUTION_PNG


def plot_channel_distribution(validation_report: pd.DataFrame) -> Path:
    """Bar chart of how many recordings have each observed channel count."""
    ok = validation_report[validation_report["readable"]]
    counts = ok["n_channels"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(counts.index.astype(str), counts.values, color="#4c78a8")
    ax.set_xlabel("Number of channels")
    ax.set_ylabel("Number of recordings")
    ax.set_title("Channel Count Distribution")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.CHANNEL_DISTRIBUTION_PNG, dpi=150)
    plt.close(fig)
    return config.CHANNEL_DISTRIBUTION_PNG


def run(dataset_dir: Path, validation_report: pd.DataFrame) -> None:
    """Execute Step 3 (example plots) plus the additional distribution plots."""
    print("\n" + "=" * 72)
    print("STEP 3 - EEG VISUALIZATION")
    print("=" * 72)

    examples = pick_example_subjects(validation_report)
    for group_key, example in examples.items():
        if example is None:
            print(f"  [warn] no readable recording found for group '{group_key}' - skipping its visualization.")
            continue
        subject_id, session_id = example
        try:
            visualize_subject(dataset_dir, subject_id, session_id)
        except Exception as exc:  # noqa: BLE001 - one bad example should not stop the pipeline
            print(f"  [error] failed to visualize {subject_id}/{session_id}: {exc}")

    print("\n--- Additional analysis (whole-dataset distributions) ---")
    dur_png = plot_duration_distribution(validation_report)
    print(f"  Saved duration distribution -> {dur_png}")
    chan_png = plot_channel_distribution(validation_report)
    print(f"  Saved channel distribution  -> {chan_png}")
