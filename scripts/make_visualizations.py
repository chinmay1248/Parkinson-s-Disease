#!/usr/bin/env python
"""
make_visualizations.py - Generate a complete visual walkthrough of the project:
patient characteristics, the EEG signal itself, the features derived from it,
and how the models were trained and evaluated.

Reads only from results/ (already-computed outputs) - does not reprocess any
raw EEG. Writes every figure into figures/.

Usage:
    python scripts/make_visualizations.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)

# Scripts live in scripts/; put the repo root on the path so `eeg_pipeline` imports.
sys.path.insert(0, str(PROJECT_ROOT))

# --- Fixed, colorblind-safe palette (Okabe-Ito), assigned by entity identity,
# never re-cycled per chart. ---
PD_COLOR = "#D55E00"       # vermillion - Parkinson's Disease
HC_COLOR = "#0072B2"       # blue - Healthy Control
DATASET_COLORS = {
    "ds002778": "#0072B2",
    "ds003490": "#D55E00",
    "ds004584": "#009E73",
}
MODEL_COLORS = {
    "logistic_regression": "#0072B2",
    "svm_rbf": "#D55E00",
    "random_forest": "#009E73",
}
INK = "#333333"
MUTED = "#767676"
GRID = "#DDDDDD"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "font.size": 11,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def strip_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
features = pd.read_parquet(RESULTS_DIR / "features.parquet")
model_summary = pd.read_csv(RESULTS_DIR / "model_summary.csv")
per_fold = pd.read_csv(RESULTS_DIR / "model_results_per_fold.csv")
confound = pd.read_csv(RESULTS_DIR / "confound_audit_report.csv")

subjects = features.drop_duplicates("subject_uid")[
    ["subject_uid", "dataset", "group", "age", "sex", "medication"]
].copy()

MODEL_ORDER = ["logistic_regression", "svm_rbf", "random_forest"]
MODEL_LABELS = {"logistic_regression": "Logistic\nRegression", "svm_rbf": "SVM\n(RBF)",
                "random_forest": "Random\nForest"}
DATASET_ORDER = ["ds002778", "ds003490", "ds004584"]


# ---------------------------------------------------------------------------
# 1. Dataset composition - subjects per dataset, PD vs HC
# ---------------------------------------------------------------------------
def fig_01_dataset_composition():
    counts = subjects.groupby(["dataset", "group"]).size().unstack(fill_value=0)
    counts = counts.reindex(DATASET_ORDER)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(counts))
    width = 0.36
    b1 = ax.bar(x - width / 2, counts["HC"], width, label="Healthy Control (HC)", color=HC_COLOR, zorder=3)
    b2 = ax.bar(x + width / 2, counts["PD"], width, label="Parkinson's (PD)", color=PD_COLOR, zorder=3)
    for bars in (b1, b2):
        ax.bar_label(bars, padding=3, color=INK, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(counts.index)
    ax.set_ylabel("Number of subjects")
    ax.set_title("Patient Cohort: Subjects per Dataset (Pooled = %d)" % len(subjects), fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    strip_axes(ax)
    fig.savefig(OUT_DIR / "01_dataset_composition.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Age distribution by group
# ---------------------------------------------------------------------------
def fig_02_age_distribution():
    age_df = subjects.dropna(subset=["age"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [age_df.loc[age_df["group"] == "HC", "age"], age_df.loc[age_df["group"] == "PD", "age"]]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, tick_labels=["Healthy Control", "Parkinson's"],
                     medianprops=dict(color="white", linewidth=2),
                     whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for patch, color in zip(bp["boxes"], [HC_COLOR, PD_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(color)

    # jittered raw points for transparency
    rng = np.random.default_rng(42)
    for i, (grp, color) in enumerate([("HC", HC_COLOR), ("PD", PD_COLOR)], start=1):
        vals = age_df.loc[age_df["group"] == grp, "age"]
        jitter = rng.normal(i, 0.05, size=len(vals))
        ax.scatter(jitter, vals, color=color, alpha=0.35, s=14, zorder=3)

    ax.set_ylabel("Age (years)")
    ax.set_title("Age Distribution: PD vs Healthy Control", fontweight="bold")
    strip_axes(ax)
    ax.spines["bottom"].set_visible(True)
    fig.savefig(OUT_DIR / "02_age_distribution.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Sex distribution by group
# ---------------------------------------------------------------------------
def fig_03_sex_distribution():
    sex_df = subjects.copy()
    sex_df["sex"] = sex_df["sex"].fillna("Unknown")
    counts = sex_df.groupby(["group", "sex"]).size().unstack(fill_value=0)
    counts = counts.reindex(["HC", "PD"])

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(counts))
    bottom = np.zeros(len(counts))
    sex_colors = {"M": "#0072B2", "F": "#D55E00", "Unknown": "#999999"}
    for sex in counts.columns:
        vals = counts[sex].to_numpy()
        ax.bar(x, vals, bottom=bottom, label=sex, color=sex_colors.get(sex, "#999999"),
               width=0.5, zorder=3, edgecolor="white", linewidth=1)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(["Healthy Control", "Parkinson's"])
    ax.set_ylabel("Number of subjects")
    ax.set_title("Sex Distribution by Group", fontweight="bold")
    ax.legend(frameon=False, title="Sex")
    strip_axes(ax)
    fig.savefig(OUT_DIR / "03_sex_distribution.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Band-power features: PD vs HC (the actual EEG signal difference)
# ---------------------------------------------------------------------------
def fig_04_band_power_comparison():
    bands = ["delta_rel", "theta_rel", "alpha_rel", "beta_rel", "gamma_rel"]
    band_labels = ["Delta\n(0.5-4Hz)", "Theta\n(4-8Hz)", "Alpha\n(8-13Hz)", "Beta\n(13-30Hz)", "Gamma\n(30-45Hz)"]

    epoch_means = features[["group"]].copy()
    for band in bands:
        cols = [c for c in features.columns if c.startswith(band + "_")]
        epoch_means[band] = features[cols].mean(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(bands))
    width = 0.35
    for offset, grp, color in [(-1, "HC", HC_COLOR), (1, "PD", PD_COLOR)]:
        vals = [epoch_means.loc[epoch_means["group"] == grp, b] for b in bands]
        bp = ax.boxplot(
            vals, positions=positions + offset * width / 2, widths=width * 0.9,
            patch_artist=True, showfliers=False,
            medianprops=dict(color="white", linewidth=1.6),
            whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
            patch.set_edgecolor(color)

    ax.set_xticks(positions)
    ax.set_xticklabels(band_labels)
    ax.set_ylabel("Relative band power (mean across 30 channels)")
    ax.set_title("EEG Band-Power Features: PD vs Healthy Control (per epoch)", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=HC_COLOR, alpha=0.85),
               plt.Rectangle((0, 0), 1, 1, color=PD_COLOR, alpha=0.85)]
    ax.legend(handles, ["Healthy Control", "Parkinson's"], frameon=False, loc="upper right")
    strip_axes(ax)
    ax.spines["bottom"].set_visible(True)
    fig.savefig(OUT_DIR / "04_band_power_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Theta/Alpha ratio - the specific PD-literature marker
# ---------------------------------------------------------------------------
def fig_05_theta_alpha_ratio():
    ratio_cols = [c for c in features.columns if c.startswith("theta_alpha_ratio_")]
    if not ratio_cols:
        return
    df = features[["group"]].copy()
    df["ratio"] = features[ratio_cols].mean(axis=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for grp, color, x in [("HC", HC_COLOR, 1), ("PD", PD_COLOR, 2)]:
        vals = df.loc[df["group"] == grp, "ratio"]
        parts = ax.violinplot([vals], positions=[x], showmedians=True, widths=0.7)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_edgecolor(color)
            pc.set_alpha(0.6)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            parts[key].set_color(color)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Healthy Control", "Parkinson's"])
    ax.set_ylabel("Theta / Alpha power ratio (mean across channels)")
    ax.set_title("Theta/Alpha Ratio - a Known PD Cortical-Slowing Marker", fontweight="bold")
    strip_axes(ax)
    ax.spines["bottom"].set_visible(True)
    fig.savefig(OUT_DIR / "05_theta_alpha_ratio.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Pipeline overview - schematic flow of the whole project
# ---------------------------------------------------------------------------
def fig_06_pipeline_overview():
    stages = [
        ("1. Acquire", "3 OpenNeuro\nEEG datasets\n(~228 subjects)", "#0072B2"),
        ("2. Harmonize", "Common channels,\naverage reference,\n250 Hz resample", "#0072B2"),
        ("3. Preprocess", "Band-pass 1-45Hz,\nnotch 60Hz,\nICA blink removal", "#009E73"),
        ("4. Feature\nExtraction", "Band power,\nentropy, Hjorth,\n1/f slope", "#009E73"),
        ("5. Split", "Subject-grouped\nCV + Leave-One-\nDataset-Out", "#CC79A7"),
        ("6. Train", "Logistic Regr.,\nSVM, Random\nForest", "#D55E00"),
        ("7. Audit", "Dataset-origin,\ndemographic,\npermutation tests", "#D55E00"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.4))
    ax.set_xlim(0, len(stages))
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_w, box_h = 0.86, 0.62
    for i, (title, desc, color) in enumerate(stages):
        cx = i + 0.5
        cy = 0.5
        rect = plt.Rectangle((cx - box_w / 2, cy - box_h / 2), box_w, box_h,
                              facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.8, zorder=3)
        ax.add_patch(rect)
        ax.text(cx, cy + 0.13, title, ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(cx, cy - 0.14, desc, ha="center", va="center", fontsize=8.5, color=MUTED, linespacing=1.5)
        if i < len(stages) - 1:
            ax.annotate("", xy=(cx + 0.5 + (1 - box_w) / 2 + 0.02, cy), xytext=(cx + box_w / 2, cy),
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))

    ax.set_title("End-to-End Pipeline: From Raw EEG to an Audited PD Classifier", fontweight="bold", fontsize=13, pad=14)
    fig.savefig(OUT_DIR / "06_pipeline_overview.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Model performance: CV vs LODO balanced accuracy
# ---------------------------------------------------------------------------
def fig_07_model_accuracy():
    summ = model_summary.set_index("model").reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(MODEL_ORDER))
    width = 0.36

    cv_vals = summ["cv_balanced_accuracy_mean"].to_numpy() * 100
    cv_err = summ["cv_balanced_accuracy_std"].to_numpy() * 100
    lodo_vals = summ["lodo_balanced_accuracy"].to_numpy() * 100

    b1 = ax.bar(x - width / 2, cv_vals, width, yerr=cv_err, capsize=4,
                label="Cross-Validation (5-fold)", color="#0072B2", zorder=3)
    b2 = ax.bar(x + width / 2, lodo_vals, width,
                label="Leave-One-Dataset-Out", color="#D55E00", zorder=3)
    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=9)

    baseline = summ["cv_majority_baseline_mean"].mean() * 100
    ax.axhline(baseline, color=MUTED, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(len(MODEL_ORDER) - 0.5, baseline + 1.2, f"Majority-class baseline (~{baseline:.0f}%)",
            color=MUTED, fontsize=9, ha="right")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Model Accuracy: Within-Cohort CV vs Cross-Site Generalization (LODO)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    strip_axes(ax)
    fig.savefig(OUT_DIR / "07_model_accuracy_cv_vs_lodo.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Sensitivity vs Specificity per model (LODO) - shows the trade-off
# ---------------------------------------------------------------------------
def fig_08_sensitivity_specificity():
    lodo = per_fold[per_fold["fold"].str.startswith("lodo")].set_index("model").reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    sens = lodo["sensitivity_pd_recall"].to_numpy() * 100
    spec = lodo["specificity_hc_recall"].to_numpy() * 100

    b1 = ax.bar(x - width / 2, sens, width, label="Sensitivity (PD recall)", color=PD_COLOR, zorder=3)
    b2 = ax.bar(x + width / 2, spec, width, label="Specificity (HC recall)", color=HC_COLOR, zorder=3)
    ax.bar_label(b1, fmt="%.0f%%", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.0f%%", padding=3, fontsize=9)

    ax.axhline(50, color=MUTED, linestyle="--", linewidth=1, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Sensitivity vs Specificity on the Unseen Dataset (LODO)", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    strip_axes(ax)
    fig.savefig(OUT_DIR / "08_sensitivity_vs_specificity_lodo.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Confusion matrix - best generalizing model (logistic regression, LODO)
# ---------------------------------------------------------------------------
def fig_09_confusion_matrix():
    row = per_fold[(per_fold["model"] == "logistic_regression") & (per_fold["fold"].str.startswith("lodo"))].iloc[0]
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    labels = ["Healthy Control", "Parkinson's"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else INK
            ax.text(j, i, str(val), ha="center", va="center", fontsize=20, fontweight="bold", color=color)
    ax.set_title("Logistic Regression - LODO Confusion Matrix\n(test dataset: ds002778, unseen during training)",
                 fontweight="bold", fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Subjects")
    fig.savefig(OUT_DIR / "09_confusion_matrix_lodo.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Confound audits - 3-panel summary
# ---------------------------------------------------------------------------
def fig_10_confound_audits():
    origin = confound[confound["audit"] == "dataset_origin"].iloc[0]
    demo = confound[confound["audit"] == "demographic_only_baseline"].iloc[0]
    perm = confound[confound["audit"] == "permutation_test"].iloc[0]
    real_cv = model_summary.loc[model_summary["model"] == "logistic_regression", "cv_balanced_accuracy_mean"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel A: dataset-origin check
    ax = axes[0]
    vals = [origin["chance_level"] * 100, origin["balanced_accuracy_mean"] * 100]
    bars = ax.bar(["Chance\n(3 datasets)", "Model"], vals, color=[MUTED, "#009E73"], width=0.55, zorder=3)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("A. Dataset-Origin Check\n(lower = better; site is NOT identifiable)", fontsize=10, fontweight="bold")
    strip_axes(ax)

    # Panel B: demographic-only floor vs real model
    ax = axes[1]
    vals = [demo["balanced_accuracy_mean"] * 100, real_cv * 100]
    bars = ax.bar(["Age + Sex\nonly", "Real EEG\nmodel"], vals, color=[MUTED, "#0072B2"], width=0.55, zorder=3)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 100)
    ax.set_title("B. Demographic-Only Floor\n(model must clearly beat this)", fontsize=10, fontweight="bold")
    strip_axes(ax)

    # Panel C: permutation null distribution vs observed
    ax = axes[2]
    null_mean, null_std = perm["null_mean"], perm["null_std"]
    xs = np.linspace(null_mean - 4 * null_std, max(perm["observed_balanced_accuracy"], null_mean + 4 * null_std), 300)
    ys = np.exp(-0.5 * ((xs - null_mean) / null_std) ** 2) / (null_std * np.sqrt(2 * np.pi))
    ax.fill_between(xs * 100, ys, color=MUTED, alpha=0.35, label="Null distribution\n(200 label shuffles)")
    ax.plot(xs * 100, ys, color=MUTED, linewidth=1.3)
    ax.axvline(perm["observed_balanced_accuracy"] * 100, color=PD_COLOR, linewidth=2.2,
               label=f"Observed = {perm['observed_balanced_accuracy']*100:.1f}%")
    ax.set_yticks([])
    ax.set_xlabel("Balanced accuracy (%)")
    ax.set_title(f"C. Permutation Test\np = {perm['p_value']:.3f} (significant, p<0.05)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    fig.suptitle("Phase 7 Confound Audits: Is the Result Trustworthy?", fontweight="bold", fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "10_confound_audits.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Feature space snapshot - PCA of features colored by group
# ---------------------------------------------------------------------------
def fig_11_pca_feature_space():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from eeg_pipeline import features as feat_mod

    feature_cols = feat_mod.feature_columns(features)

    X = features[feature_cols].to_numpy()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs = StandardScaler().fit_transform(X)
    pcs = PCA(n_components=2, random_state=42).fit_transform(Xs)

    fig, ax = plt.subplots(figsize=(7, 6))
    for grp, color in [("HC", HC_COLOR), ("PD", PD_COLOR)]:
        mask = (features["group"] == grp).to_numpy()
        ax.scatter(pcs[mask, 0], pcs[mask, 1], s=8, alpha=0.35, color=color,
                   label="Healthy Control" if grp == "HC" else "Parkinson's", zorder=3)

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Feature Space Overview (PCA of all 360 EEG features, per epoch)", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, loc="best")
    strip_axes(ax)
    ax.spines["bottom"].set_visible(True)
    fig.savefig(OUT_DIR / "11_pca_feature_space.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 12. Copy a representative real raw-EEG example for each group (from Phase 1)
# ---------------------------------------------------------------------------
def copy_sample_eeg_examples():
    src_raw = RESULTS_DIR / "raw_EEG_plots"
    src_psd = RESULTS_DIR / "PSD_plots"
    picks = [
        ("sub-hc1_ses-hc_raw.png", "12a_example_raw_eeg_healthy_control.png"),
        ("sub-pd11_ses-off_raw.png", "12b_example_raw_eeg_parkinsons.png"),
        ("sub-hc1_ses-hc_psd.png", "13a_example_psd_healthy_control.png"),
        ("sub-pd11_ses-off_psd.png", "13b_example_psd_parkinsons.png"),
    ]
    for name, newname in picks:
        for src in (src_raw, src_psd):
            candidate = src / name
            if candidate.exists():
                shutil.copy(candidate, OUT_DIR / newname)
                break


# ---------------------------------------------------------------------------
# 14. Interpretability - grouped permutation importance on the LODO test set
# ---------------------------------------------------------------------------
FAMILY_LABELS = {
    "delta_rel": "Delta power", "theta_rel": "Theta power", "alpha_rel": "Alpha power",
    "beta_rel": "Beta power", "gamma_rel": "Gamma power",
    "theta_alpha_ratio": "Theta/alpha ratio", "theta_beta_ratio": "Theta/beta ratio",
    "spec_entropy": "Spectral entropy", "aperiodic_exponent": "Aperiodic exponent",
    "hjorth_activity": "Hjorth activity", "hjorth_mobility": "Hjorth mobility",
    "hjorth_complexity": "Hjorth complexity",
}


def fig_14_feature_importance():
    path = RESULTS_DIR / "feature_importance.csv"
    if not path.exists():
        print(f"skipping figure 14 - {path.name} not found (run scripts/run_interpretability.py)")
        return
    imp = pd.read_csv(path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    panels = [("family", "A. By Feature Family", FAMILY_LABELS),
              ("region", "B. By Scalp Region", {})]
    for ax, (grouping, title, labels) in zip(axes, panels):
        part = imp[imp["grouping"] == grouping].sort_values("auc_drop_mean")
        vals = part["auc_drop_mean"].to_numpy()
        colors = ["#0072B2" if v > 0 else MUTED for v in vals]
        y = np.arange(len(part))
        ax.barh(y, vals, xerr=part["auc_drop_std"], color=colors, capsize=3, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([labels.get(g, g.capitalize()) for g in part["group"]])
        ax.axvline(0, color=INK, linewidth=0.8, zorder=4)
        ax.set_xlabel("Drop in subject-level ROC-AUC when shuffled")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)

    base_auc = imp["baseline_auc"].iloc[0]
    fig.suptitle(f"What the Model Relies On - Held-Out Dataset ds002778 (baseline AUC = {base_auc:.2f})\n"
                 "Blue = needed for generalization; grey (negative) = shuffling it helps, i.e. it does not transfer",
                 fontweight="bold", fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "14_feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_01_dataset_composition()
    fig_02_age_distribution()
    fig_03_sex_distribution()
    fig_04_band_power_comparison()
    fig_05_theta_alpha_ratio()
    fig_06_pipeline_overview()
    fig_07_model_accuracy()
    fig_08_sensitivity_specificity()
    fig_09_confusion_matrix()
    fig_10_confound_audits()
    fig_11_pca_feature_space()
    copy_sample_eeg_examples()
    fig_14_feature_importance()

    print(f"Done. {len(list(OUT_DIR.glob('*.png')))} figures written to {OUT_DIR}")
