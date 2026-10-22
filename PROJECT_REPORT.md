# EEG-Based Detection of Parkinson's Disease Using Machine Learning
## Full Project Report

**Team:** Chinmay Patil (202411028), Mrunal Gurhale (202411041), Kartik Jadhav (202411045)

---

## Abstract

Parkinson's Disease (PD) has no definitive diagnostic biomarker — diagnosis remains clinical,
achieving only ~80–90% accuracy even among movement-disorder specialists. This project investigates
whether resting-state scalp EEG, a cheap and non-invasive signal, carries enough PD-associated
information to distinguish PD patients from healthy controls (HC) using classical machine learning.
Three public EEG datasets (228 subjects total) were pooled, harmonized across different recording
hardware, cleaned, and reduced to 360 neurophysiologically-motivated features per epoch. Three
classifiers (Logistic Regression, SVM, Random Forest) were trained and evaluated with
subject-level, leakage-free cross-validation and a stricter cross-site (leave-one-dataset-out)
test. The best model reached **69.0% CV / 73.5% LODO balanced accuracy**. Three independent
confound audits — a dataset-origin adversarial check, an age/sex-only baseline, and a
200-permutation label-shuffle test (**p = 0.010**) — confirm this result reflects genuine
EEG signal rather than a leaked confound. The project frames its result honestly, as a candidate
screening signal, not a diagnostic replacement.

---

## 1. Introduction

### 1.1 Motivation

Parkinson's Disease affects an estimated 8.5 million people worldwide and is the fastest-growing
neurological disorder by prevalence. There is no blood test, no imaging study alone, and no genetic
marker that definitively diagnoses PD — clinical diagnosis relies on a neurologist observing motor
symptoms (tremor, bradykinesia, rigidity) against established criteria, and is frequently made only
after substantial dopaminergic neuron loss has already occurred. Earlier, cheaper, non-invasive
screening tools could enable earlier specialist referral and, eventually, earlier treatment.

EEG is an attractive candidate: it is non-invasive, low-cost relative to imaging (MRI/DaTscan), and
an existing body of literature reports systematic differences in PD patients' resting-state brain
rhythms. This project asks a concrete, testable question: **can a classical ML pipeline, built with
disciplined attention to the ways EEG-ML studies typically fail, distinguish PD from HC on
independent, publicly available data — and can that result survive rigorous scrutiny?**

### 1.2 Project Objectives

1. Acquire a sample size large enough to support a defensible ML claim (a well-known weakness of
   prior small-N EEG-PD studies).
2. Build a full, reproducible signal-processing pipeline: acquisition → harmonization →
   preprocessing → feature extraction → modeling → evaluation → confound auditing.
3. Report results using an evaluation protocol designed specifically to prevent the most common
   failure modes of EEG-ML research (data leakage, confound learning, class-imbalance-inflated
   accuracy).
4. Deliver an honest verdict: does the model work, and can we prove *why* we believe the numbers.

### 1.3 Why This Is Harder Than It Looks

A survey of the EEG-PD-classification literature (and the source datasets' own documentation) reveals
a recurring problem: many published results derive from very small cohorts (often under 30 subjects
per group), evaluate with random (not subject-grouped) train/test splits, and never test whether the
model secretly learned something other than the disease (e.g., which lab/hardware recorded the data,
or the age gap between PD and HC groups, both of which are common in PD cohorts). A model can score
90%+ "accuracy" while having learned none of that from real PD pathology. This project's design is
built specifically to avoid each of these failure modes — see Section 5 (Risk Register).

---

## 2. Background

### 2.1 Parkinson's Disease — Clinical and Neurophysiological Basis

PD is caused by progressive death of dopaminergic neurons in the **substantia nigra**, part of the
basal ganglia motor-control circuit. By the time motor symptoms appear, an estimated 60–80% of these
neurons are already lost. The basal ganglia normally regulate a cortico-basal ganglia-thalamocortical
loop that shapes movement planning and execution; dopamine depletion disrupts this loop, producing:

- **Resting tremor** (classically 4–6 Hz, "pill-rolling")
- **Bradykinesia** (slowness of movement — the cardinal diagnostic sign)
- **Rigidity** (increased muscle tone)
- **Postural instability** (later-stage)

Non-motor symptoms often precede motor symptoms by years: anosmia, REM sleep behavior disorder,
depression, and cognitive changes — the latter is mechanistically relevant here, since cognitive and
broader cortical dysfunction is what scalp EEG can actually detect (EEG cannot see the substantia
nigra directly; it is too deep and too small a structure).

### 2.2 Electroencephalography (EEG)

EEG records the summed electrical activity of large, synchronously active populations of cortical
pyramidal neurons, via electrodes on the scalp (standard 10-20 system positions: e.g. Fp1, Fz, Cz,
O1). A single neuron's signal is undetectable at the scalp; what EEG measures is population-level
rhythmic activity, conventionally decomposed into frequency bands:

| Band | Range | Associated with |
|---|---|---|
| Delta | 0.5–4 Hz | Deep sleep; abnormal if prominent while awake |
| Theta | 4–8 Hz | Drowsiness, memory; elevated in PD |
| Alpha | 8–13 Hz | Relaxed wakefulness; reduced/slowed in PD |
| Beta | 13–30 Hz | Motor planning; abnormal synchronization is a PD hallmark |
| Gamma | 30–45 Hz | High-level cognitive binding |

### 2.3 The PD–EEG Link

The connection is indirect but well-documented: dopamine loss disrupts the cortico-basal ganglia
loop, and abnormal oscillatory activity (particularly exaggerated beta-band synchrony, also observed
directly in basal-ganglia deep-brain-stimulation recordings) propagates into cortical activity visible
at the scalp. Broader cortical/cholinergic changes associated with PD additionally produce a
well-replicated **"EEG slowing" pattern** — increased theta and delta, reduced/slowed alpha — reported
consistently across independent PD-EEG studies, including the papers behind this project's own source
datasets. This is a population-level statistical pattern, not a direct readout of dopamine levels.

---

## 3. Data

### 3.1 Datasets

| Dataset | Role | Format | Subjects | Notes |
|---|---|---|---|---|
| `ds002778` | LODO test set | Biosemi BDF, 512 Hz | 31 (16 HC / 15 PD) | PD subjects recorded ON *and* OFF medication (separate sessions) |
| `ds004584` | Training | EEGLAB `.set`, 500 Hz | 149 (49 HC / 100 PD) | Referenced to Pz (Pz not present as a data channel); largest cohort |
| `ds003490` | Training | EEGLAB `.set`, 500 Hz | 50 (25 HC / 25 PD) | Medication state counterbalanced per subject (not by session number); recordings contain both an eyes-closed and eyes-open block |

All three are public, BIDS-formatted resting-state EEG datasets hosted on OpenNeuro. **Pooled total:
~228–230 subjects**, chosen specifically to overcome the small-N weakness common to single-dataset
EEG-PD studies (this was the deciding factor in moving from a single-dataset exploration in Phase 1 to
a three-dataset pooled design).

### 3.2 Data Acquisition

Datasets were downloaded from OpenNeuro's public Amazon S3 bucket. Local download speed made the
multi-gigabyte transfers (~9.4 GB combined) impractical (~6 hours projected), so acquisition and the
subsequent CPU-heavy preprocessing/feature-extraction stages were executed on Google Colab instead,
with the codebase parameterized via a `PD_EEG_DATA_DIR` environment variable so the identical code runs
unmodified locally or in the cloud.

### 3.3 Known Data Hazards (discovered during exploration, handled explicitly)

- **`ds003490` includes a 3-axis hand accelerometer (X/Y/Z channels).** Left in, a model could
  trivially "detect PD" from recorded hand tremor rather than brain activity — these channels are
  explicitly dropped before any processing.
- **`ds004584` is referenced to Pz**, so Pz is absent from its raw channel list; it is reconstructed as
  an all-zero channel before re-referencing, or the shared montage would silently shrink.
- **Medication state**: PD subjects were recorded both ON and OFF dopaminergic medication; EEG differs
  measurably between these states, so only OFF (or medication-naive/HC) epochs are used in the primary
  analysis, filtered out explicitly before any train/test split is constructed.
- **`ds003490` recordings contain both an eyes-closed and an eyes-open block** in a single continuous
  file; only the eyes-open span (identified from `events.tsv`) is comparable to the other two datasets'
  purely eyes-open recordings, and is cropped out before processing.

---

## 4. Methodology

The pipeline is organized into eight sequential phases. Each phase's code lives in `eeg_pipeline/` as
a standalone, importable module, orchestrated by a `run_phaseN.py` script per phase.

### Phase 1 — Exploration & Validation (single dataset)
Loaded, visualized, and sanity-checked `ds002778` alone: raw signal plots, channel montages, PSDs,
subject/duration/channel-count distributions. This established basic data quality and revealed the
central problem the rest of the project addresses: one dataset alone was too small (~30 subjects) to
support a defensible ML claim.

### Phase 2 — Multi-Dataset Acquisition & Harmonization
Pooled the three datasets described in Section 3, then harmonized them onto common ground
(`eeg_pipeline/harmonization.py`), since they were recorded on different hardware with different
channel counts, sampling rates, and reference schemes — differences that would otherwise let a model
learn to recognize *recording site* rather than disease:

1. **Reference reconstruction** — restore any electrode used as a hardware reference (e.g. `ds004584`'s
   Pz) as an explicit channel before re-referencing.
2. **Common average reference** — re-reference every recording to the mean of all its channels,
   removing dependence on which specific electrode each system used as its hardware reference.
3. **Common channel subset** — reduce every recording to the **30 channels present in all three
   datasets** (`Fp1, Fp2, AF3, AF4, F7, F3, Fz, F4, F8, FC5, FC1, FC2, FC6, T7, C3, Cz, C4, T8, CP5,
   CP1, CP2, CP6, P7, P3, Pz, P4, P8, O1, Oz, O2`), in one fixed anatomical order, so feature vectors
   line up position-by-position across datasets. A recording missing a required channel raises an
   error rather than being silently truncated.
4. **Resampling to 250 Hz** — a common sampling rate for consistent spectral resolution (chosen
   because it divides cleanly into both source rates, 500 Hz and 512 Hz, while retaining everything
   below the 45 Hz analysis ceiling).

### Phase 3 — Preprocessing (`eeg_pipeline/preprocessing.py`)
Applied per recording, independently (one recording's failure never aborts the batch):

1. **Band-pass filter, 1–45 Hz** — removes slow drift and high-frequency noise outside the
   analysis range.
2. **Notch filter, 60 Hz** — removes US mains electrical interference (confirmed via the datasets'
   `PowerLineFrequency` metadata).
3. **ICA-based eye-blink removal** — Independent Component Analysis decomposes the signal into 15
   independent sources; components strongly correlated with frontal electrodes (Fp1/Fp2, used as a
   blink-detection proxy since no dataset had a consistent dedicated EOG channel across all three) are
   identified and subtracted.
4. **Fixed-length epoching** — 4-second windows with 2-second (50%) overlap, turning each continuous
   recording into many independent training examples.
5. **Artifact rejection** — epochs with peak-to-peak amplitude exceeding 150 µV are dropped as
   residual artifact.

### Phase 4 — Feature Extraction (`eeg_pipeline/features.py`)
Computed per epoch, per channel, from one Welch power-spectral-density estimate:

- **Relative band power** (delta/theta/alpha/beta/gamma) — each band's power as a fraction of total
  0.5–45 Hz power (relative rather than absolute power specifically to reduce sensitivity to
  per-amplifier gain differences across the three hardware systems).
- **Theta/alpha and theta/beta power ratios** — single-number summaries of the PD-associated
  "cortical slowing" shift described in Section 2.3.
- **Spectral entropy** — Shannon entropy of the normalized power spectrum (signal complexity/regularity).
- **Hjorth parameters** — activity (variance), mobility, and complexity; cheap, widely used
  time-domain descriptors of signal frequency content.
- **Aperiodic (1/f) exponent** — the slope of the power spectrum on a log-log plot, approximating the
  broadband, non-oscillatory background separately from the band-power features above.

**Result:** 360 numeric features (30 channels × 12 feature types) plus 10 metadata columns (subject,
dataset, age, sex, medication, etc.) per epoch, across **15,936 epochs from 228 subjects**, saved as
`results/features.parquet`.

### Phase 5 — Splitting (`eeg_pipeline/splits.py`)
The step that prevents the single most common failure mode in EEG-ML: **subject-level data leakage**.
Each subject contributes many epochs; a naive random epoch-level split lets epochs from the same
subject land in both train and test, letting a model partly memorize individual EEG fingerprints
rather than learn a general PD-vs-HC pattern — producing an inflated, non-generalizing accuracy.

- **Medication filtering**: all ON-medication epochs are dropped before any split is constructed.
- **Subject-grouped 5-fold cross-validation** via `StratifiedGroupKFold`, which guarantees every epoch
  from one subject stays entirely within one fold. Every fold is verified leakage-free with an
  explicit assertion before training proceeds.
- **Leave-One-Dataset-Out (LODO)**: train on 2 of the 3 datasets in full, test on the 3rd, entirely
  unseen dataset — the harder, more realistic generalization test, simulating deployment at a new site
  with different hardware.

### Phase 6 — Modeling (`eeg_pipeline/models.py`)
Three deliberately simple classifiers, each wrapped in an `sklearn.Pipeline` (`StandardScaler` +
classifier) so every transform is fit only on that fold's training data:

| Model | Mechanism | Configuration |
|---|---|---|
| **Logistic Regression** | Linear decision boundary; weighted sum of features through a sigmoid | L2 penalty, C=1.0, class_weight="balanced" |
| **SVM (RBF kernel)** | Maximum-margin boundary, non-linear via a radial-basis-function kernel | C=1.0, class_weight="balanced", max_iter capped at 20,000 |
| **Random Forest** | Ensemble of 300 decision trees, majority/probability vote | max_depth=8, class_weight="balanced" |

Complex models (deep learning) were deliberately excluded: with only ~230 subjects, they are far more
likely to overfit than to add value, and the model's interpretability (especially Logistic Regression's
directly-readable coefficients) matters as much as raw accuracy in this context.

**Evaluation protocol:**
- Predictions are aggregated to the **subject level** (mean predicted probability across that
  subject's epochs, thresholded at 0.5) before any metric is computed — a subject with 200 epochs must
  not outweigh one with 20.
- Metrics reported: balanced accuracy, ROC-AUC, sensitivity (PD recall), specificity (HC recall), F1,
  and the majority-class baseline shown alongside every result — never accuracy alone, since class
  imbalance (`ds004584` is ~67% PD) can make a trivial "always predict PD" classifier look deceptively
  good.

### Phase 7 — Confound Audits (`eeg_pipeline/audits.py`)
A high accuracy number on pooled EEG data is easy to obtain accidentally through a leaked confound.
This phase exists purely to test whether Phase 6's result should be trusted, using the identical
subject-grouped evaluation machinery as the real experiment:

1. **Dataset-origin adversarial check** — train a classifier to predict *which dataset* a recording
   came from, using the same features. High accuracy would mean the "PD-vs-HC" model could really be a
   disguised site-detector (since PD:HC ratios differ by dataset).
2. **Age/sex-only baseline** — train the same kind of model using only age and sex, no EEG at all —
   the floor the real model must clearly exceed to claim it learned something about the brain, not
   demographics.
3. **Permutation test** — shuffle PD/HC labels at the *subject* level (so a subject's epochs stay
   consistently mislabeled together, closing off any subject-fingerprinting shortcut), refit and
   re-evaluate 200 times to build a null distribution, and compute the empirical fraction of shuffles
   that scored as well as the real, correctly-labeled result.

### Phase 8 — Reporting
Consolidating methods, results, and this document itself, plus the project's risk register and
confound-audit evidence into a single, defensible account of what was found and how it was verified.

---

## 5. Risk Register — Problems Anticipated and How They Were Countered

| # | Risk | Counter-measure | Status |
|---|---|---|---|
| 1 | Site/hardware leakage — model learns to distinguish recording sites, not disease | Harmonization (Section 4, Phase 2) + Phase 7 dataset-origin audit | ✅ Audited: 0.508 vs 0.333 chance |
| 2 | Subject-level data leakage inflating accuracy | `StratifiedGroupKFold`, hard leakage assertions on every fold | ✅ Enforced structurally |
| 3 | Age/sex confound (PD prevalence rises with age) | Phase 7 demographic-only baseline | ✅ Audited: 53.8% vs model's 69.0% |
| 4 | Model looks good within-cohort but fails to generalize | LODO experiment (train on 2 datasets, test on the 3rd) | ✅ 73.5% LODO (best model) |
| 5 | Class imbalance inflating raw "accuracy" | Balanced accuracy + full metric suite + majority-baseline reported alongside every result | ✅ Enforced structurally |
| 6 | Medication-state confound (PD ON vs OFF EEG differs) | OFF-medication epochs only, filtered before any split | ✅ Enforced structurally |
| 7 | Preprocessing/scaling leakage (test-set information influencing training) | `StandardScaler` fit inside each fold's `sklearn.Pipeline` only | ✅ Enforced structurally |
| 8 | Small-N overfitting / a fluke result | Simple, regularized models; 200-permutation significance test | ✅ p = 0.010 |
| 9 | Artifacts (blinks, muscle) masquerading as PD signal | Band-pass + notch filtering; ICA blink removal via frontal-channel proxy | ✅ Implemented |

---

## 6. Results

### 6.1 Model Performance

| Model | CV Balanced Acc. | CV ROC-AUC | LODO Balanced Acc. | LODO ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 69.0% ± 6.1% | 0.770 | **73.5%** | 0.771 |
| SVM (RBF) | 64.8% ± 5.2% | 0.757 | 67.9% | 0.725 |
| Random Forest | **72.4% ± 6.8%** | **0.796** | 67.5% | 0.792 |

Majority-class baseline for comparison: ~60.5% (CV) / ~51.6% (LODO) — all three models clear this
baseline by a meaningful margin. Random Forest best fits the pooled cohort (CV); Logistic Regression
generalizes best to a completely unseen recording site (LODO) — the harder, more clinically relevant
test — and was therefore chosen as the model subjected to the confound audits below.

Logistic Regression's LODO fold shows an asymmetry worth noting: **specificity 93.75%** (nearly no
false PD alarms among healthy controls) but **sensitivity only 53.3%** (missed roughly half of the PD
patients) — evidence that the default 0.5 decision threshold is not optimally tuned for this use case
(see Section 8).

### 6.2 Confound Audit Results

| Audit | Result | Verdict |
|---|---|---|
| Dataset-origin check | 0.508 balanced accuracy vs. 0.333 chance (3 classes) | ✅ Acceptable — not a site fingerprint |
| Age/sex-only baseline | 0.538 balanced accuracy | ✅ Real model (0.690) clears this by ~15 points |
| Permutation test (200 shuffles) | Observed 0.690 vs. null 0.494 ± 0.070, **p = 0.010** | ✅ Statistically significant (p < 0.05) |

All three audits pass, supporting the conclusion that the model's accuracy reflects genuine
PD-associated EEG signal rather than a leaked confound, site fingerprint, or chance result.

### 6.3 Expected vs. Achieved (per the project's own success criteria)

| Metric | Planned realistic range | Achieved |
|---|---|---|
| CV balanced accuracy | ~70–85% | 69.0–72.4% (at the low edge) |
| LODO balanced accuracy | ~60–75% | 67.5–73.5% (within range) |
| Dataset-origin check | as close to chance as possible | ✅ passed |
| Permutation p-value | < 0.05 | ✅ 0.010 |

The project's stated philosophy: *"A project reporting 78% with all audits passed is far stronger than
one reporting 97% with none of them."* The results land squarely in the realistic, literature-consistent
range while passing every audit — evidence favoring trustworthiness over an inflated headline number.

---

## 7. Discussion

### 7.1 What the Model Learned

The confound audits indicate the model is not exploiting site fingerprints or demographics. Combined
with the neurophysiological grounding of the features (band power, theta/alpha ratio — both directly
tied to the PD-EEG "cortical slowing" literature described in Section 2.3), the most defensible
interpretation is that the model has learned a real, if modest and noisy, PD-associated EEG signature.

### 7.2 Clinical Context

Even expert clinical diagnosis of PD, evaluated against pathology-confirmed cases, is only
~80–90% accurate; general neurologists average lower (~74–80%). This project's 69–74% balanced
accuracy is well below clinical-diagnostic accuracy and **is not proposed as a replacement for it**.
The realistic framing is a low-cost, non-invasive **screening/triage signal** that could support
earlier referral to a specialist — a fundamentally different (and much lower) bar than diagnosis.

### 7.3 Limitations

- **Sample size** (~228 subjects) is reasonable for EEG-PD research but small by general ML standards,
  constraining model complexity and the granularity of any subgroup analysis.
- **Three already-published, likely pre-curated datasets** rather than newly collected, unselected
  clinical data — the cohorts may not represent the full heterogeneity of real-world PD presentations.
- **EEG reflects PD only indirectly** — it does not measure dopaminergic neuron loss directly, only its
  downstream cortical/network consequences, so the achievable ceiling on accuracy from EEG alone is
  inherently limited relative to a direct biomarker.
- **Threshold and hyperparameters were not tuned** — the default 0.5 decision threshold and default
  regularization strength were used throughout, leaving demonstrable headroom (Section 8).

---

## 8. Future Work / How to Improve

1. **Threshold tuning** — every model's ROC-AUC (0.75–0.80) is meaningfully higher than its balanced
   accuracy at the default 0.5 cutoff (0.65–0.72), indicating the default threshold leaves performance
   on the table; picking a threshold via validation-fold Youden's J or similar could close this gap.
2. **Fix the LODO sensitivity/specificity imbalance** — Logistic Regression's cross-site sensitivity
   (53%) lags its specificity (94%); this is the same fix as #1, applied to the model's weakest point.
3. **Nested-CV hyperparameter tuning** — no systematic search over regularization strength, tree depth,
   or kernel parameters was performed; a leakage-safe nested CV could recover additional performance.
4. **Feature selection / stronger regularization** — 360 features against 228 subjects is a
   high-dimensional, small-N regime; L1 regularization or an importance-based reduction pass could
   both reduce overfitting risk and produce a shorter, more interpretable feature set.
5. **Model ensembling** — Random Forest (best CV) and Logistic Regression (best LODO) show
   complementary strengths, suggesting a soft-voting ensemble is worth testing.
6. **Additional feature families** — waveform-shape features (the original source-paper method for
   `ds002778`), cross-channel connectivity measures (current features are all single-channel), and
   age-residualized features as a further robustness check on the age confound.
7. **Additional datasets** — incorporating further public PD-EEG cohorts (e.g. TDBRAIN) would further
   strengthen the LODO generalization test and increase statistical power.

---

## 9. Conclusion

This project pooled three independent public EEG datasets to reach a defensible ~228-subject cohort,
built a full leakage-resistant machine-learning pipeline grounded in established PD-EEG neurophysiology,
and reached 69.0% (CV) / 73.5% (LODO) balanced accuracy with Logistic Regression as the best
generalizing model. Critically, three independent confound audits — dataset-origin, demographic
baseline, and a 200-permutation significance test (p = 0.010) — all support the conclusion that this
result reflects real PD-associated EEG signal rather than a leaked confound, site fingerprint, or
statistical fluke. The result sits within the range the project itself defined in advance as
"realistic," and is explicitly framed as a candidate low-cost screening signal — not a diagnostic
replacement for clinical evaluation by a neurologist.

---

## References & Data Sources

- ds002778 — UC San Diego Resting State EEG Data (PD OFF/ON medication vs. HC), OpenNeuro.
- ds004584 — OpenNeuro PD vs. Control resting-state EEG dataset.
- ds003490 — OpenNeuro PD vs. Control resting-state EEG dataset, medication counterbalanced.
- Project brief: `docs/project_brief.pdf`.
- Full technical planning document, risk register, and phase-by-phase execution log: `PROJECT_PLAN.md`.
- From-zero explainer and viva Q&A companion: `VIVA_PREP.md`.
- All figures referenced in this report: `visualizations/`.
