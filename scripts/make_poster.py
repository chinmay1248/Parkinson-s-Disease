#!/usr/bin/env python
"""
make_poster.py - Build the A1 landscape project poster.

Every chart is drawn from the project's own outputs (results/) and from the
ds002778 recordings, so the poster always matches the reported numbers.

Outputs
-------
  docs/poster/poster.pdf   vector, for printing
  docs/poster/poster.png   preview

Usage
-----
    python scripts/make_poster.py
"""

from __future__ import annotations

import sys
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from eeg_pipeline import config, splits  # noqa: E402

RESULTS = config.RESULTS_DIR
OUT_DIR = PROJECT_ROOT / "docs" / "poster"
PSD_CACHE = RESULTS / "poster_psd_ds002778.npz"
LOGO = OUT_DIR / "logo.png"

# --- Edit these two before printing ---
GUIDE = "Dr. Venkata Phanikrishna B."
LOGO_TEXT = "Institute\nlogo"

TITLE = "EEG-BASED DETECTION OF PARKINSON'S DISEASE\nUSING MACHINE LEARNING"
AUTHORS = ["Chinmay Patil (202411028)", "Mrunal Gurhale (202411041)", "Kartik Jadhav (202411045)"]

# --- Template palette: navy header, light-cyan panels ---
NAVY = "#2E3170"
PANEL = "#DDFBFD"
INK = "#1B1D3A"
MUTED = "#6B6F8A"
HC = "#0072B2"   # healthy control - blue (Okabe-Ito, matches figures/)
PD = "#D55E00"   # Parkinson's - vermillion
GREEN = "#009E73"
SERIF = "Georgia"

W, H = 33.11, 23.39  # A1 landscape, inches
BODY = 21
HEAD = 33

plt.rcParams.update({
    "font.family": SERIF,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#9AA0B8",
    "font.size": 15,
})


# ---------------------------------------------------------------------------
# Drawing helpers (all in figure coordinates, 0..1)
# ---------------------------------------------------------------------------
def panel(fig, x, y, w, h, title=None, fill=PANEL):
    fig.patches.append(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
        facecolor=fill, edgecolor=NAVY, linewidth=4, mutation_aspect=W / H, zorder=-10,
    ))  # below the chart axes, which sit at zorder 0
    if title:
        fig.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=HEAD,
                 fontweight="bold", color=INK)


def bullets(fig, x, y, items, width=58, size=BODY, gap=0.0042, line=0.0178, bullet="•"):
    """Write wrapped bullet points top-down from y; return the y below the last line."""
    for item in items:
        bold = item.startswith("**")
        text = item.strip("*")
        lines = textwrap.wrap(text, width)
        for i, ln in enumerate(lines):
            prefix = f"{bullet} " if i == 0 and bullet else ("   " if bullet else "")
            fig.text(x, y, prefix + ln, fontsize=size, va="top",
                     fontweight="bold" if bold else "normal")
            y -= line * size / BODY
        y -= gap
    return y


def node(fig, x, y, w, h, title, body, color=NAVY, title_size=17, body_size=13.5):
    fig.patches.append(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
        facecolor="white", edgecolor=color, linewidth=2.5, mutation_aspect=W / H, zorder=2,
    ))
    fig.patches.append(FancyBboxPatch(
        (x, y + h - 0.022), w, 0.022, boxstyle="round,pad=0,rounding_size=0.006",
        transform=fig.transFigure, facecolor=color, edgecolor=color, linewidth=2.5,
        mutation_aspect=W / H, zorder=3,
    ))
    fig.text(x + w / 2, y + h - 0.011, title, ha="center", va="center", fontsize=title_size,
             color="white", fontweight="bold", zorder=4)
    fig.text(x + w / 2, y + (h - 0.022) / 2, body, ha="center", va="center", fontsize=body_size,
             color=INK, zorder=4, linespacing=1.3)


def arrow(fig, start, end, color=NAVY, style="-|>", lw=3, rad=0.0):
    fig.patches.append(FancyArrowPatch(
        start, end, transform=fig.transFigure, arrowstyle=style, mutation_scale=28,
        color=color, linewidth=lw, connectionstyle=f"arc3,rad={rad}", zorder=5,
    ))


def clean_axes(ax, facecolor=PANEL):
    ax.set_facecolor(facecolor)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_subject_table() -> tuple[pd.DataFrame, int]:
    """Subjects and number of 4-s windows in the primary analysis (ON-medication excluded)."""
    cols = ["dataset", "subject_uid", "group", "medication"]
    frame = pd.read_parquet(RESULTS / "features.parquet", columns=cols)
    epochs = splits.select_primary_analysis_epochs(frame)
    return epochs.drop_duplicates("subject_uid"), len(epochs)


def ds002778_files():
    root = config.resolve_dataset_dir("ds002778")
    hc = sorted(root.glob("sub-hc*/ses-hc/eeg/*_eeg.bdf"))
    pd_off = sorted(root.glob("sub-pd*/ses-off/eeg/*_eeg.bdf"))
    return hc, pd_off


def _load_clean(path):
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_bdf(str(path), preload=True, verbose=False)
        raw.pick([ch for ch in raw.ch_names if not ch.startswith("EXG") and ch != "Status"])
        raw.set_eeg_reference("average", verbose=False)
        raw.filter(1.0, 45.0, verbose=False)
        raw.notch_filter(60.0, verbose=False)
    return raw


def group_psd():
    """Channel-averaged PSD for every ds002778 HC and PD (OFF-medication) subject, cached."""
    if PSD_CACHE.exists():
        cached = np.load(PSD_CACHE)
        return cached["freqs"], cached["hc"], cached["pd"]
    hc_files, pd_files = ds002778_files()
    spectra = {}
    for label, files in (("hc", hc_files), ("pd", pd_files)):
        rows = []
        for path in files:
            raw = _load_clean(path)
            psd = raw.compute_psd(method="welch", fmin=1.0, fmax=45.0, n_fft=1024, verbose=False)
            data, freqs = psd.get_data(return_freqs=True)
            rows.append(data.mean(axis=0) * 1e12)  # V^2/Hz -> uV^2/Hz
            print(f"  PSD {path.name}", flush=True)
        spectra[label] = np.array(rows)
    np.savez(PSD_CACHE, freqs=freqs, hc=spectra["hc"], pd=spectra["pd"])
    return freqs, spectra["hc"], spectra["pd"]


BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def band_power_by_subject() -> pd.DataFrame:
    """Relative power per band for every subject (mean over epochs and channels), in %."""
    cols = [c for c in pd.read_parquet(RESULTS / "features.parquet", columns=None).columns
            if c.split("_rel_")[0] in BANDS and "_rel_" in c]
    frame = pd.read_parquet(RESULTS / "features.parquet",
                            columns=cols + ["subject_uid", "group", "medication"])
    frame = splits.select_primary_analysis_epochs(frame)
    per_band = pd.DataFrame({b: frame[[c for c in cols if c.startswith(f"{b}_rel_")]].mean(axis=1)
                             for b in BANDS})
    per_band[["subject_uid", "group"]] = frame[["subject_uid", "group"]]
    return per_band.groupby(["subject_uid", "group"])[BANDS].mean().reset_index().assign(
        **{b: lambda d, b=b: d[b] * 100 for b in BANDS})


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def header(fig):
    fig.patches.append(plt.Rectangle((0, 0.855), 1, 0.145, transform=fig.transFigure,
                                     facecolor=NAVY, edgecolor="none", zorder=0))
    fig.text(0.53, 0.935, TITLE, ha="center", va="center", fontsize=54, color="white",
             family="Times New Roman", linespacing=1.25)
    fig.patches.append(Ellipse((0.062, 0.935), 0.11 * H / W, 0.11, transform=fig.transFigure,
                               facecolor="white", edgecolor="#C9CCE0", linewidth=3, zorder=1))
    if LOGO.exists():
        # Square axes over the white disc; clip the logo's white corners to a circle.
        size = 0.104
        ax = fig.add_axes([0.062 - size * H / W / 2, 0.935 - size / 2, size * H / W, size], zorder=5)
        img = ax.imshow(plt.imread(LOGO), extent=(0, 1, 0, 1))
        img.set_clip_path(Ellipse((0.5, 0.5), 1, 1, transform=ax.transAxes))
        ax.axis("off")
    else:
        fig.text(0.062, 0.935, LOGO_TEXT, ha="center", va="center", fontsize=17, color=MUTED, zorder=2)
    fig.patches.append(FancyBboxPatch(
        (0.14, 0.818), 0.72, 0.056, boxstyle="round,pad=0,rounding_size=0.018",
        transform=fig.transFigure, facecolor=PANEL, edgecolor=NAVY, linewidth=4,
        mutation_aspect=W / H, zorder=1,
    ))
    for i, name in enumerate(AUTHORS):
        fig.text(0.14 + 0.72 * (i + 0.5) / 3, 0.846, name, ha="center", va="center",
                 fontsize=32, fontweight="bold", color=NAVY, family="Times New Roman", zorder=2)


def abstract(fig, x, w):
    panel(fig, x, 0.6, w, 0.2, "Abstract")
    bullets(fig, x + 0.012, 0.765, [
        "Goal: detect Parkinson's Disease (PD) from a short resting-state EEG - "
        "a cheap, safe, non-invasive brain signal.",
        "3 public EEG datasets (228 subjects) pooled and harmonized; 360 brain-rhythm "
        "features per 4-second window.",
        "Models tested on unseen patients and an unseen hospital, then audited to prove "
        "they learned EEG signal, not age or recording site.",
    ], width=58, size=20)


def dataset(fig, x, w, subjects, n_windows):
    panel(fig, x, 0.33, w, 0.255, "Dataset")
    n_pd = int((subjects["group"] == "PD").sum())
    n_hc = int((subjects["group"] == "HC").sum())
    n_all = len(subjects)
    fig.text(x + w / 2, 0.535, "One combined resting-state EEG dataset", ha="center", va="center",
             fontsize=20, fontweight="bold", color=NAVY)

    bullets(fig, x + 0.015, 0.512, [
        f"{n_all} subjects in total.",
        f"{n_pd} people with Parkinson's ({n_pd / n_all:.0%}).",
        f"{n_hc} healthy people ({n_hc / n_all:.0%}).",
        f"{n_windows:,} clean 4-second EEG windows (~{n_windows * 4 / 3600:.0f} hours of recordings).",
        f"About {n_windows * 4 / 60 / n_all:.0f} minutes of clean EEG per person, eyes open, at rest.",
        "30 scalp electrodes, all resampled to 250 Hz.",
        "Pooled from 3 public OpenNeuro recordings (CC0 licence).",
    ], width=60, size=19, line=0.0178, gap=0.003)

    # one bar: PD vs HC share
    ax = fig.add_axes([x + 0.015, 0.345, w - 0.03, 0.022])
    ax.set_xlim(0, n_all)
    ax.axis("off")
    ax.barh(0, n_pd, color=PD, height=1)
    ax.barh(0, n_hc, left=n_pd, color=HC, height=1)
    ax.text(n_pd / 2, 0, f"Parkinson's  {n_pd / n_all:.0%}", ha="center", va="center", fontsize=18,
            color="white", fontweight="bold")
    ax.text(n_pd + n_hc / 2, 0, f"Healthy  {n_hc / n_all:.0%}", ha="center", va="center",
            fontsize=18, color="white", fontweight="bold")


def input_output(fig, x, w):
    panel(fig, x, 0.015, w, 0.3, "Input  &  Output")
    y0, h = 0.03, 0.235
    bw = (w - 0.06) / 3
    boxes = [
        ("INPUT", HC, "center", [
            "Resting-state EEG",
            "eyes open,",
            "~3 minutes",
            "",
            "30 scalp",
            "electrodes",
            "",
            "File: .bdf,",
            ".edf or .set",
            "",
            "Resampled",
            "to 250 Hz",
        ]),
        ("MODEL", NAVY, "left", [
            "1. Filter 1-45 Hz",
            "2. Remove blinks",
            "    (ICA)",
            "3. Cut 4-s windows",
            "4. Drop noisy",
            "    windows",
            "5. Extract 360",
            "    features",
            "6. Logistic",
            "    Regression",
            "    scores windows",
        ]),
        ("OUTPUT", PD, "center", [
            "A score per",
            "window:",
            "0 = healthy",
            "1 = PD",
            "",
            "Averaged over",
            "all the person's",
            "windows",
            "",
            "0.5 or more -> PD",
            "below 0.5 ->",
            "Healthy",
        ]),
    ]
    for i, (title, color, align, lines) in enumerate(boxes):
        bx = x + 0.015 + i * (bw + 0.015)
        node(fig, bx, y0, bw, h, title, "", color=color, title_size=24)
        body = "\n".join(lines)
        fig.text(bx + bw / 2, y0 + (h - 0.022) / 2, body, ha="center", va="center", fontsize=19,
                 color=INK, zorder=4, linespacing=1.4, multialignment=align)
    for i in range(2):
        x0 = x + 0.015 + (i + 1) * bw + i * 0.015
        arrow(fig, (x0 + 0.001, y0 + h / 2), (x0 + 0.014, y0 + h / 2))


def workflow(fig, x, w):
    panel(fig, x, 0.39, w, 0.355, "Workflow")
    steps = [
        ("1  Data", "3 OpenNeuro\ndatasets\n228 subjects", HC),
        ("2  Harmonize", "30 shared\nchannels, 250 Hz\navg. reference", HC),
        ("3  Preprocess", "1-45 Hz filter\nnotch filter\nICA blink removal", HC),
        ("4  Epoch", "4-s windows\nreject\n> 150 uV", HC),
        ("8  Audit", "age/sex\nbaseline\npermutation test", PD),
        ("7  Evaluate", "subject-level\nbalanced\naccuracy", PD),
        ("6  Train", "LogReg\nSVM\nRandom Forest", PD),
        ("5  Features", "360 per window\n12 types x\n30 channels", PD),
    ]
    bw, bh = (w - 0.07) / 4, 0.085
    rows_y = [0.615, 0.5]
    for i, (title, body, color) in enumerate(steps):
        r, c = divmod(i, 4)
        node(fig, x + 0.014 + c * (bw + 0.014), rows_y[r], bw, bh, title, body, color=color,
             title_size=22, body_size=19)
    for c in range(3):  # row 1 left -> right
        x0 = x + 0.014 + c * (bw + 0.014) + bw
        arrow(fig, (x0 + 0.001, rows_y[0] + bh / 2 - 0.011), (x0 + 0.013, rows_y[0] + bh / 2 - 0.011))
    for c in range(3):  # row 2 right -> left
        x0 = x + 0.014 + (c + 1) * (bw + 0.014)
        arrow(fig, (x0 - 0.001, rows_y[1] + bh / 2 - 0.011), (x0 - 0.013, rows_y[1] + bh / 2 - 0.011))
    xr = x + 0.014 + 3 * (bw + 0.014) + bw / 2
    arrow(fig, (xr, rows_y[0] - 0.001), (xr, rows_y[1] + bh + 0.001))

    # evaluation design strip
    fig.text(x + 0.015, 0.477, "How the model is tested (no patient is ever in both train and test):",
             fontsize=18, fontweight="bold", va="top")
    bullets(fig, x + 0.02, 0.454, [
        "Experiment A - 5-fold cross-validation, split by subject (all 228 people).",
        "Experiment B - leave-one-dataset-out: train on ds004584 + ds003490, "
        "test on ds002778, a hospital and EEG system the model never saw.",
    ], width=92, size=18)


def features(fig, x, w, bandpower=None):
    panel(fig, x, 0.015, w, 0.36, "Features")
    groups = [
        ("Band power", "Relative delta, theta, alpha, beta, gamma", "5", HC),
        ("Band ratios", "Theta / alpha,  theta / beta", "2", HC),
        ("Complexity", "Spectral entropy; Hjorth activity,\nmobility, complexity", "4", PD),
        ("Aperiodic", "1/f exponent (slope of the power spectrum)", "1", PD),
    ]
    top = 0.325
    for i, (name, desc, n, color) in enumerate(groups):
        yy = top - i * 0.036
        fig.patches.append(FancyBboxPatch(
            (x + 0.015, yy - 0.015), 0.075, 0.03, boxstyle="round,pad=0,rounding_size=0.005",
            transform=fig.transFigure, facecolor=color, edgecolor="none", mutation_aspect=W / H))
        fig.text(x + 0.0525, yy, name, ha="center", va="center", fontsize=21, color="white",
                 fontweight="bold")
        fig.text(x + 0.1, yy, desc, va="center", fontsize=23, linespacing=1.1)
        fig.text(x + w - 0.02, yy, f"{n} x 30 ch", va="center", ha="right", fontsize=21,
                 color=MUTED)
    fig.text(x + w / 2, top - 4 * 0.036 + 0.006, "= 12 feature types x 30 channels = 360 features per 4-s window",
             ha="center", va="center", fontsize=21, fontweight="bold", color=NAVY)

    # plain-language takeaway: Parkinson's brains run on slower rhythms
    if bandpower is None:
        return
    fig.text(x + w / 2, 0.152, "In plain words: a Parkinson's brain runs on slower rhythms",
             ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    hc = bandpower[bandpower["group"] == "HC"]
    pdg = bandpower[bandpower["group"] == "PD"]
    th_h, th_p = hc["theta"].mean(), pdg["theta"].mean()
    be_h, be_p = hc["beta"].mean(), pdg["beta"].mean()
    bullets(fig, x + 0.02, 0.128, [
        f"Slow waves (theta, 4-8 Hz) are MORE common in Parkinson's: "
        f"{th_h:.0f}% in healthy people vs {th_p:.0f}% in Parkinson's.",
        f"Fast waves (beta, 13-30 Hz) are LESS common in Parkinson's: "
        f"{be_h:.0f}% in healthy people vs {be_p:.0f}% in Parkinson's.",
        "Values are the share of total brain-wave power, averaged over all 228 people.",
    ], width=74, size=19.5, line=0.0175, gap=0.004)


def eeg_comparison(fig, x, w, bandpower, freqs, hc_psd, pd_psd):
    panel(fig, x, 0.44, w, 0.36, "Healthy vs Parkinson's EEG")
    # relative power per brain rhythm, all subjects
    ax = fig.add_axes([x + 0.05, 0.626, w - 0.08, 0.106])
    clean_axes(ax, "white")
    xs = np.arange(len(BANDS))
    ranges = {"delta": "1-4 Hz", "theta": "4-8 Hz", "alpha": "8-13 Hz", "beta": "13-30 Hz",
              "gamma": "30-45 Hz"}
    for offset, (grp, color, label) in zip((-0.2, 0.2), (("HC", HC, "Healthy"), ("PD", PD, "Parkinson's"))):
        sub = bandpower[bandpower["group"] == grp]
        mean, sem = sub[BANDS].mean(), sub[BANDS].std() / np.sqrt(len(sub))
        bars = ax.bar(xs + offset, mean, 0.38, yerr=sem, capsize=3, color=color,
                      label=f"{label} (n={len(sub)})")
        ax.bar_label(bars, fmt="%.0f", fontsize=15, padding=2)
    ax.set_xticks(xs, [f"{b.capitalize()}\n{ranges[b]}" for b in BANDS], fontsize=16)
    ax.set_ylabel("share of total power (%)", fontsize=16)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.tick_params(axis="y", labelsize=15)
    ax.legend(frameon=False, fontsize=16, loc="upper right")
    ax.set_title("Brain-rhythm power, all subjects (mean ± SEM)", fontsize=19, fontweight="bold")

    # group-average power spectrum
    ax = fig.add_axes([x + 0.05, 0.47, w - 0.08, 0.095])
    clean_axes(ax, "white")
    bands = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 45)]
    for j, (name, lo, hi) in enumerate(bands):
        ax.axvspan(lo, hi, color="#EEF1F8" if j % 2 == 0 else "white", zorder=0)
        ax.text((lo + hi) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=16, color=MUTED)
    for data, color, label in ((hc_psd, HC, f"Healthy (n={len(hc_psd)})"),
                               (pd_psd, PD, f"Parkinson's OFF (n={len(pd_psd)})")):
        logp = np.log10(data)
        mean, sem = logp.mean(0), logp.std(0) / np.sqrt(len(logp))
        ax.plot(freqs, 10 ** mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(freqs, 10 ** (mean - sem), 10 ** (mean + sem), color=color, alpha=0.2)
    ax.set_yscale("log")
    ax.set_xlim(1, 45)
    ax.set_xlabel("frequency (Hz)", fontsize=16)
    ax.set_ylabel("power (uV²/Hz)", fontsize=16)
    ax.tick_params(labelsize=15)
    ax.legend(frameon=False, fontsize=16, loc="upper right")
    fig.text(x + w / 2, 0.583, "Average power spectrum, ds002778 (mean ± SEM across subjects)",
             ha="center", fontsize=19, fontweight="bold")


def results(fig, x, w):
    panel(fig, x, 0.19, w, 0.235, "Results")
    summ = pd.read_csv(RESULTS / "model_summary.csv").set_index("model")
    audit = pd.read_csv(RESULTS / "confound_audit_report.csv").set_index("audit")
    lr = summ.loc["logistic_regression"]

    tiles = [(f"{lr['lodo_balanced_accuracy'] * 100:.1f}%", "accuracy on the\nunseen hospital"),
             (f"{lr['cv_balanced_accuracy_mean'] * 100:.1f}%", "cross-validated\naccuracy"),
             (f"{lr['lodo_roc_auc']:.2f}", "ROC-AUC\n(unseen hospital)"),
             (f"p = {audit.loc['permutation_test', 'p_value']:.3f}", "permutation test\n(200 shuffles)")]
    tw = (w - 0.05) / 4
    for i, (big, small) in enumerate(tiles):
        tx = x + 0.015 + i * (tw + 0.0067)
        fig.patches.append(FancyBboxPatch(
            (tx, 0.335), tw, 0.05, boxstyle="round,pad=0,rounding_size=0.005", transform=fig.transFigure,
            facecolor="white", edgecolor=NAVY, linewidth=2, mutation_aspect=W / H))
        fig.text(tx + tw / 2, 0.37, big, ha="center", va="center", fontsize=26, fontweight="bold",
                 color=NAVY)
        fig.text(tx + tw / 2, 0.347, small, ha="center", va="center", fontsize=15, color=INK,
                 linespacing=1.1)

    order = ["logistic_regression", "svm_rbf", "random_forest"]
    names = ["Logistic\nRegression", "SVM", "Random\nForest"]
    ax = fig.add_axes([x + 0.04, 0.222, w * 0.47, 0.098])
    clean_axes(ax)
    xs = np.arange(3)
    cv = summ.loc[order, "cv_balanced_accuracy_mean"] * 100
    lodo = summ.loc[order, "lodo_balanced_accuracy"] * 100
    b1 = ax.bar(xs - 0.2, cv, 0.38, color=HC, label="5-fold CV",
                yerr=summ.loc[order, "cv_balanced_accuracy_std"] * 100, capsize=3)
    b2 = ax.bar(xs + 0.2, lodo, 0.38, color=PD, label="Unseen hospital")
    ax.bar_label(b1, fmt="%.0f", fontsize=15, padding=2)
    ax.bar_label(b2, fmt="%.0f", fontsize=15, padding=2)
    ax.axhline(50, color=MUTED, linestyle="--", linewidth=1.2)
    ax.set_xticks(xs, names, fontsize=15)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("balanced acc. (%)", fontsize=16)
    ax.tick_params(axis="y", labelsize=15)
    ax.legend(frameon=False, fontsize=15, loc="upper center", ncol=2)

    demo = audit.loc["demographic_only_baseline", "balanced_accuracy_mean"] * 100
    bullets(fig, x + w * 0.62, 0.324, [
        "Logistic Regression generalized best to the unseen hospital.",
        f"Age + sex alone reach only {demo:.1f}% - the EEG model clearly beats it.",
        "Label-shuffle test: the result is very unlikely to be chance.",
    ], width=30, size=16, line=0.0172, gap=0.003)


def conclusion(fig, x, w):
    panel(fig, x, 0.015, w, 0.163, "Conclusion  &  References")
    y = bullets(fig, x + 0.012, 0.143, [
        "Resting-state EEG carries a real, cross-site Parkinson's signal (~70-74% accuracy).",
        "Honest evaluation matters more than a high number: subject-level splits + audits.",
        "Research prototype only - a screening aid, not a diagnostic tool.",
    ], width=68, size=18, line=0.017, gap=0.001)
    bullets(fig, x + 0.012, y - 0.003, [
        "[1] Rockhill et al., UC San Diego resting-state PD EEG, OpenNeuro ds002778.",
        "[2] Singh et al., Rest eyes open (PD), OpenNeuro ds004584.",
        "[3] Cavanagh, 3-stim oddball and rest in PD, OpenNeuro ds003490.",
        "[4] Gramfort et al., MNE-Python, Front. Neurosci. 2013.",
    ], width=80, size=15, line=0.0158, gap=0.0, bullet="")


def main() -> int:
    for need in ("features.parquet", "model_summary.csv", "confound_audit_report.csv"):
        if not (RESULTS / need).exists():
            print(f"[FATAL] results/{need} not found - run scripts/run_all.py first.", file=sys.stderr)
            return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Computing EEG spectra (cached after the first run)...")
    freqs, hc_psd, pd_psd = group_psd()
    bandpower = band_power_by_subject()
    subjects, n_windows = load_subject_table()

    fig = plt.figure(figsize=(W, H))
    fig.patch.set_facecolor("white")
    header(fig)

    cols = [(0.012, 0.29), (0.316, 0.368), (0.698, 0.29)]
    (lx, lw), (mx, mw), (rx, rw) = cols

    abstract(fig, lx, lw)
    dataset(fig, lx, lw, subjects, n_windows)
    input_output(fig, lx, lw)

    panel(fig, mx, 0.758, mw, 0.042)
    split = mx + mw * 0.47  # "Under the guidance of :" ends here, the bold name starts here
    fig.text(split, 0.779, "Under the guidance of : ", ha="right", va="center",
             fontsize=30, color=NAVY, family="Times New Roman")
    fig.text(split, 0.779, GUIDE, ha="left", va="center", fontsize=30, color=NAVY,
             family="Times New Roman", fontweight="bold")
    workflow(fig, mx, mw)
    features(fig, mx, mw, bandpower)

    eeg_comparison(fig, rx, rw, bandpower, freqs, hc_psd, pd_psd)
    results(fig, rx, rw)
    conclusion(fig, rx, rw)

    fig.savefig(OUT_DIR / "poster.pdf")
    fig.savefig(OUT_DIR / "poster.png", dpi=110)
    plt.close(fig)
    print(f"Saved -> {OUT_DIR / 'poster.pdf'}\n         {OUT_DIR / 'poster.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
