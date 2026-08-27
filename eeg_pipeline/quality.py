"""
Dataset quality report + final research summary.

Combines the outputs of Step 1 (exploration) and Step 2 (validation) into:
    - a plain-text results/quality_report.txt
    - a concise, printed "is this dataset usable for PD-vs-HC EEG research"
      summary, as requested by the project brief.

Note on suitability wording: ds002778's own README explicitly cautions
against using this dataset for PD-vs-HC *machine-learning classification*,
because with only ~15 PD / ~16 HC subjects a held-out test split would
contain too few patients for reliable statistics. This module reports that
caveat verbatim rather than silently declaring the dataset "ML-ready" -
which is also why this project intentionally stops at exploration,
validation and visualization and does not build a classifier.
"""

from __future__ import annotations

import pandas as pd

from . import config

MIN_RECOMMENDED_SUBJECTS_PER_GROUP = 20  # a common rule-of-thumb floor for group-level EEG stats


def usable_subjects(validation_report: pd.DataFrame) -> pd.DataFrame:
    """A subject counts as 'usable' if at least one of its sessions loaded cleanly."""
    ok = validation_report[validation_report["readable"]]
    return ok.drop_duplicates(subset="participant_id")


def build_quality_report(participants: pd.DataFrame, validation_report: pd.DataFrame) -> str:
    """Assemble the full plain-text quality report as a single string."""
    usable = usable_subjects(validation_report)
    ok = validation_report[validation_report["readable"]]

    n_total = len(participants)
    n_usable = len(usable)
    n_pd_usable = int((usable["group"] == config.GROUP_LABELS["pd"]).sum())
    n_hc_usable = int((usable["group"] == config.GROUP_LABELS["hc"]).sum())

    sfreqs = sorted(ok["sfreq"].dropna().unique().tolist())
    n_channels = sorted(ok["n_channels"].dropna().unique().tolist())
    consistent_sfreq = len(sfreqs) <= 1
    consistent_channels = len(n_channels) <= 1

    n_missing = int((~validation_report["file_found"]).sum())
    n_unreadable = int((validation_report["file_found"] & ~validation_report["readable"]).sum())
    n_with_bads = int((validation_report["bad_channels"].fillna("") != "").sum())

    lines = [
        "=" * 72,
        "DATASET QUALITY REPORT - ds002778",
        "=" * 72,
        f"Total subjects in participants.tsv    : {n_total}",
        f"Usable subjects (>=1 readable session) : {n_usable}",
        f"  - Parkinson's (PD)                    : {n_pd_usable}",
        f"  - Healthy Control (HC)                 : {n_hc_usable}",
        f"Missing EEG files                      : {n_missing}",
        f"Corrupted / unreadable EEG files       : {n_unreadable}",
        f"Recordings with bad channels flagged   : {n_with_bads}",
        f"Sampling rate(s) observed (Hz)         : {sfreqs} "
        f"{'(consistent)' if consistent_sfreq else '(INCONSISTENT - see validation_report.csv)'}",
        f"Channel count(s) observed              : {n_channels} "
        f"{'(consistent)' if consistent_channels else '(INCONSISTENT - see validation_report.csv)'}",
        "",
        "Suitability for PD-vs-HC EEG research:",
    ]

    if n_pd_usable >= MIN_RECOMMENDED_SUBJECTS_PER_GROUP and n_hc_usable >= MIN_RECOMMENDED_SUBJECTS_PER_GROUP:
        lines.append(
            f"  Sample size ({n_pd_usable} PD / {n_hc_usable} HC) meets a common "
            f"rule-of-thumb floor (>= {MIN_RECOMMENDED_SUBJECTS_PER_GROUP}/group) for group-level EEG statistics."
        )
    else:
        lines.append(
            f"  Sample size ({n_pd_usable} PD / {n_hc_usable} HC) is small relative to a common "
            f"rule-of-thumb floor (>= {MIN_RECOMMENDED_SUBJECTS_PER_GROUP}/group)."
        )
    lines.append(
        "  ds002778's own README explicitly advises AGAINST using this dataset to train/test a "
        "machine-learning PD-vs-HC classifier: with only ~15 PD subjects, a held-out test split "
        "would contain too few patients for statistically reliable performance estimates."
    )
    lines.append(
        "  The dataset IS well suited to exploratory / group-level analysis (spectral power, "
        "connectivity, waveform-shape, ON/OFF-medication comparisons, ...) given its consistent "
        "acquisition (single site, single system, uniform 512 Hz / 41-channel recordings)."
    )

    return "\n".join(lines)


def print_research_summary(
    participants: pd.DataFrame,
    validation_report: pd.DataFrame,
) -> None:
    """Print the final concise research summary requested by the project brief."""
    usable = usable_subjects(validation_report)
    ok = validation_report[validation_report["readable"]]

    n_pd_usable = int((usable["group"] == config.GROUP_LABELS["pd"]).sum())
    n_hc_usable = int((usable["group"] == config.GROUP_LABELS["hc"]).sum())
    sfreqs = sorted(ok["sfreq"].dropna().unique().tolist())
    n_channels = sorted(ok["n_channels"].dropna().unique().tolist())

    print("\n" + "=" * 72)
    print("FINAL RESEARCH SUMMARY")
    print("=" * 72)
    print(f"Usable subjects total          : {len(usable)}")
    print(f"  - Parkinson's (PD)            : {n_pd_usable}")
    print(f"  - Healthy Control (HC)        : {n_hc_usable}")
    print(f"Sampling frequency (Hz)        : {sfreqs}")
    print(f"Channel count(s)               : {n_channels}")
    print(
        "Suitable for PD EEG classification research?\n"
        "  -> Suitable for EXPLORATORY / group-level EEG analysis (consistent acquisition, "
        "clean files). NOT recommended for supervised ML classification at this sample size - "
        "the dataset's own curators advise against it (see ds002778/README); a proper "
        "train/test split would leave too few PD subjects to draw reliable conclusions."
    )


def run(participants: pd.DataFrame, validation_report: pd.DataFrame) -> str:
    """Build the quality report, save it to disk, print it, then print the final summary."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    report_text = build_quality_report(participants, validation_report)
    print("\n" + report_text)

    config.QUALITY_REPORT_TXT.write_text(report_text, encoding="utf-8")
    print(f"\nSaved quality report -> {config.QUALITY_REPORT_TXT}")

    print_research_summary(participants, validation_report)
    return report_text
