# Parkinson's Disease Detection Using EEG — Full Project Plan

**Team:** Chinmay Patil (202411028), Mrunal Gurhale (202411041), Kartik Jadhav (202411045)
**Goal:** Build a defensible machine-learning system that distinguishes Parkinson's Disease (PD)
patients from Healthy Controls (HC) using resting-state EEG.

> **The one-line thesis of this plan:** getting a *high* accuracy number on EEG data is easy and
> almost always wrong. This plan is organized around producing an accuracy number that is
> *believable*, and around being able to prove it is believable.

---

## 1. Where We Are Now

| Phase | Status |
|---|---|
| Phase 1 — Dataset exploration, validation, visualization (ds002778) | ✅ **Complete** |
| Phase 2 — Multi-dataset acquisition & harmonization | ✅ **Complete** |
| Phase 3 — Preprocessing pipeline | ✅ **Complete** (combined with Phase 4) |
| Phase 4 — Feature extraction | ✅ **Complete** |
| Phase 5 — Leakage-safe experiment design | ✅ **Complete** |
| Phase 6 — Model training & evaluation | ✅ **Complete** — 69.0% CV / 73.5% LODO balanced accuracy (logistic regression) |
| Phase 7 — Confound audits & interpretability | ✅ **Complete** — all three audits passed (permutation p = 0.010); grouped permutation importance |
| Phase 8 — Reporting | ✅ **Complete** — final model, prediction CLI, `scripts/run_all.py`, figures, report |

> The rest of this document is kept as the original plan and phase-by-phase log; for the final
> results see [`report/PROJECT_REPORT.md`](report/PROJECT_REPORT.md).

**Phase 1 delivered** (already in this repo):

- `eeg_pipeline/` package — `config`, `io_utils`, `exploration`, `validation`, `visualization`, `quality`
- `scripts/run_phase1.py` — runs Steps 1–3 end to end
- `results/` — `dataset_summary.csv`, `validation_report.csv`, `participant_statistics.csv`,
  `quality_report.txt`, plus raw-EEG / PSD / montage plots and duration & channel distributions

**Verified facts about ds002778** (from an actual full run, not assumptions):

- 31 subjects — 15 PD, 16 HC; 46 recordings total
- PD subjects have **two** sessions (`ses-off`, `ses-on` = off/on dopaminergic medication); HC have one (`ses-hc`)
- 41 channels (32 scalp 10-20 + 8 EXG + 1 `Status` trigger), 512 Hz, Biosemi BDF
- All 46 files load cleanly — 0 missing, 0 corrupted, 0 channels flagged bad
- Durations ~185–215 s, with two outliers at ~289 s and ~292 s (`sub-pd6/ses-on`, `sub-pd14/ses-off`)

**Phase 2 delivered:**

- `eeg_pipeline/datasets.py` — per-dataset adapters (`Ds002778Adapter`, `Ds004584Adapter`,
  `Ds003490Adapter`) behind one uniform `Recording` interface, plus a globally unique `subject_uid`
  that prevents the three datasets' identical `sub-001`-style numbering from colliding in later splits
- `eeg_pipeline/harmonization.py` — reference reconstruction, common average reference, channel
  intersection, resampling to 250 Hz
- `eeg_pipeline/fetch.py` — parallel (16-thread) OpenNeuro S3 downloader; **not in the original plan**,
  added after local download speed (~0.37 MB/s) projected to ~6 hours, versus ~3 minutes for all three
  datasets (9.4 GB) from a cloud notebook. See §12.
- `run_phase2.py` — inventory, per-recording validation, age-balance check, harmonization report
- **Result:** 270 recordings, 230 unique pooled subjects (140 PD / 90 HC), **270/270 readable**, ages
  well matched in every dataset (diffs of −0.2, +0.4, −2.4 years — see §7 update), **30 shared
  channels** including C3/Cz/C4

**Phase 3+4 delivered** (combined into one script — no reason to persist an intermediate epoch cache):

- `eeg_pipeline/preprocessing.py` — filter (1–45 Hz) + notch (60 Hz) + ICA blink removal + fixed-length
  epoching (4 s / 50% overlap) + peak-to-peak epoch rejection
- `eeg_pipeline/features.py` — 12 features × 30 channels = 360 features per epoch (relative band
  power ×5, theta/alpha & theta/beta ratios, spectral entropy, 3 Hjorth parameters, aperiodic exponent)
- `run_phase3_4.py` — runs both across every recording
- **Result:** run on Colab in 26.6 min → **15,936 epochs × 360 features from 228 subjects**
  (`results/features.parquet`, 54 MB). Only 2/270 recordings failed outright (both `ds004584`,
  "all epochs rejected" — noisy recordings, not a pipeline bug), costing 2 subjects. Verified
  byte-for-byte consistent after download: same shape, same subject counts, zero NaN outside the
  expected `medication`/`session`/`sex` metadata columns.

---

## 2. The Central Problem, and Our Answer

**Problem.** ds002778 has only 15 PD subjects. A proper train/test split leaves single-digit
patients in the test set. The dataset's own curators explicitly warn in `ds002778/README` against
using it to train a PD-vs-HC classifier, because results from so few patients would be unreliable
and potentially misleading to patients.

**Answer.** Pool multiple public datasets to reach a defensible sample size, and treat the
resulting multi-site setup as an *opportunity* rather than just a hazard: a model trained on
several sites and tested on a completely unseen site is a **stronger** scientific claim than a
model tested on a random split of one site.

This turns the curators' objection into the project's actual contribution:

> *"We address the small-N limitation of single-site PD EEG datasets by pooling three public
> datasets under a common channel/reference harmonization scheme, and we validate with
> leave-one-dataset-out testing to demonstrate that performance is not an artifact of site
> or hardware."*

---

## 3. Datasets

| Dataset | Subjects | Channels / Rate | Format | Notes |
|---|---|---|---|---|
| **ds004584** "Rest eyes open" | **100 PD / 49 HC** (98 PD usable — 2 failed preprocessing) | 63 ch @ 500 Hz | **EEGLAB (.set/.fdt)** | Primary training data. CC0. ~4.5 min eyes-open rest. Referenced to Pz (reconstructed during harmonization) |
| **ds003490** "3-Stim Oddball + Rest" | 25 PD / 25 HC | 63 ch @ 500 Hz | **EEGLAB (.set/.fdt)** | Has ON/OFF medication sessions (per-subject, read from `participants.tsv`, not assumed from session number). Rest recording contains **both** an eyes-closed and an eyes-open block — only eyes-open is extracted (see below). CC0 |
| **ds002778** (already local) | 15 PD / 16 HC | 41 ch (32 scalp) @ 512 Hz | Biosemi BDF | Held-out external test set — never used in training |
| *TDBRAIN* (not used) | ~25 PD / 25 HC in published PD subsets | 33 ch @ 500 Hz | BDF | Requires an access-request form; skipped — pooled 3-dataset total already exceeds it |

**Pooled scale (acquired):** 140 PD / 90 HC = 230 subjects across three sites.
**Pooled scale (after Phase 3+4 preprocessing):** **138 PD / 90 HC = 228 subjects**, 15,936 epochs,
360 features/epoch. An order of magnitude more PD patients than ds002778 alone.

*Correction from the original plan:* both new datasets turned out to be **EEGLAB**, not BrainVision
as the initial literature search suggested — confirmed directly from each dataset's file tree
(`.set`/`.fdt` pairs) before writing the adapters. `datasets.py` uses `mne.io.read_raw_eeglab`
accordingly.

### Facts verified from the source literature and the data itself

These materially shaped the plan and were confirmed, not assumed:

1. **ds002778 is eyes-open resting state.** The BIDS sidecars do *not* record this, but the source
   paper (Jackson, Cole, Voytek & Swann, *eNeuro* 2019) states participants fixated on a cross for
   a minimum of 3 minutes. This **matches ds004584's eyes-open protocol** — critical, because alpha
   power differs dramatically between eyes-open and eyes-closed, and mixing the two would have been
   a severe hidden confound.
2. **ds003490's Rest recording contains both eyes-closed and eyes-open blocks in one file**, order
   counterbalanced per subject, discovered from its `events.tsv` trial-type labels ("Eyes Closed:
   Every 1000 ms" / "Eyes Open: Every 1000 ms"). `Ds003490Adapter._eyes_open_span()` crops to just
   the eyes-open block (with a 2 s edge pad) before any further processing, so all three pooled
   datasets end up eyes-open-only.
3. **ds003490 has hand-accelerometer channels (X/Y/Z)** taped to the tremor-affected hand — dropped
   as `NON_SCALP` in `datasets.py`. Left in, a model could trivially "detect Parkinson's" from
   accelerometer-recorded tremor rather than from EEG, defeating the entire premise of the project.
4. **The harmonized montage came out to 30 shared channels, not the ~32 estimated by inspecting raw
   channel names.** PO3/PO4 did not survive the true cross-dataset intersection despite appearing in
   all three datasets' channel lists — most likely a subset of ds004584 subjects use an alternate
   posterior montage (its harmonization report shows `I1 I2 Iz`, inion-area electrodes, as dropped
   channels for that dataset, which would only appear if some subjects' actual channel layout differs
   from the modal one). Not investigated further since C3/Cz/C4 — the channels that actually matter —
   were unaffected; `preprocess_recording()` fails that one recording gracefully rather than crashing
   if a subject's real montage is missing a harmonized channel.
5. **The 8 EXG channels in ds002778 are EOG electrodes**, positioned lateral to and below the left
   eye to monitor blinks. In practice, `preprocessing.py` does **not** use them (or ds003490's
   equivalent `VEOG`): all three datasets' EXG/EOG channels are excluded during harmonization anyway
   (they're not part of the shared scalp montage), and ds004584 has no EOG channel of any kind. Using
   real EOG on two datasets and a proxy on the third would itself be a site-inconsistency (Risk 1), so
   ICA blink components are instead identified via correlation with the **frontal channels (Fp1/Fp2)**
   uniformly across all three datasets — a standard, well-established substitute when no dedicated EOG
   channel is available.
6. The original ds002778 paper used an **average reference**, which independently supports the
   average-reference harmonization strategy actually implemented.

---

## 4. Risk Register — Every Problem and Its Counter-Measure

This is the heart of the plan. Each risk gets a concrete, codeable counter-measure and a way to
*verify* the counter-measure actually worked.

### Risk 1 — Site / hardware leakage
**The failure:** the model learns "which amplifier recorded this" instead of "does this person have
PD." Different systems (Biosemi vs BrainVision), channel counts, references, and gain settings all
leave fingerprints. Because our datasets have different PD:HC ratios, learning the *site* partly
solves the *label* — so the model gets rewarded for cheating.

**Counter-measures:**
1. **Common channel subset.** Intersect the channel sets of all datasets and keep only shared
   10-20 electrodes (expected core: `Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2`,
   ~19–32 channels). Discard everything else, however tempting.
2. **Common reference.** Re-reference *every* recording to a **common average reference**. This
   removes the arbitrary hardware reference choice, which otherwise differs per site.
3. **Common sampling rate.** Resample everything to **250 Hz** (a clean divisor-friendly target
   below both 500 and 512 Hz). This also standardizes the frequency resolution of all spectral features.
4. **Per-recording normalization.** Use **relative** band power (each band as a fraction of that
   recording's total power) rather than absolute µV², and z-score features within recording. This
   removes per-amplifier scale differences.

**Verification — the adversarial confound check (non-negotiable):**
Train a classifier to predict **dataset origin** from the *final feature matrix*, using the same
subject-grouped CV. If site is highly predictable (say >80% where chance is ~50%), the features
still carry site fingerprints and the PD/HC result is not trustworthy → return to harmonization.
Report this number in the write-up either way. *This single experiment is what separates a
credible project from a naive one.*

---

### Risk 2 — Subject-level leakage
**The failure:** EEG is epoched into many short windows per subject. With a naive random split,
windows from the same subject land in both train and test. The model recognizes the *individual*
(EEG is nearly as identifying as a fingerprint) rather than the disease. This alone routinely
inflates reported EEG accuracy by 10–20 points, and is the single most common flaw in published
EEG-ML papers.

**Counter-measures:**
1. **Never use plain `KFold` or `train_test_split`.** Use `StratifiedGroupKFold(groups=subject_id)`
   from scikit-learn, so all epochs of a subject stay together in one fold.
2. **Watch the ON/OFF medication trap.** In ds002778 and ds003490, one PD subject contributes *two*
   recordings (on and off meds). These are the same person — they must share a group ID, or the
   same leakage returns through the back door.
3. **Aggregate to subject level for the headline result.** Predict per-epoch, then take a majority
   vote / mean probability per subject and report **subject-level** accuracy. This is the number a
   clinician would care about ("is this patient PD?"), and it is immune to epoch-count imbalance.

**Verification:** assert in code that `set(train_subjects) & set(test_subjects) == empty` on every
fold. Make it a test, not a hope.

---

### Risk 3 — Age confound
**The failure:** PD predominantly affects older adults. If the PD group is older than the HC group,
a model can score well by detecting **age-related EEG slowing** — real neurophysiology, but not PD.
The claim "we detect Parkinson's" would then be false.

**Counter-measures:**
1. **Measure it first.** Report mean ± std age per group per dataset, plus a t-test / Mann-Whitney
   p-value. This becomes a table in the report. **Now measured for all three datasets** (Phase 2,
   `run_phase2.py`'s age-balance check): PD age minus HC age is −0.2y (ds002778), +0.4y (ds003490),
   and −2.4y (ds004584) — all close to zero, and none in the dangerous (PD-older) direction by more
   than half a year. A formal t-test per dataset is still worth adding in Phase 7, but the raw numbers
   are already reassuring.
2. **Age-match where the gap is significant** — subsample or apply sample weights so the two age
   distributions overlap.
3. **Robustness check:** fit `feature ~ age` on the **control group only**, then use the residuals
   as age-corrected features, and confirm accuracy does not collapse. If it does, the model was
   substantially an age detector.
4. **Sanity baseline:** train a classifier on **age and sex alone** (no EEG). Whatever accuracy that
   achieves is the floor your EEG model must clearly beat to have said anything about the brain.

---

### Risk 4 — It works on the training site but nowhere else
**The failure:** high within-pool accuracy that evaporates on a new site — i.e., the model never
learned a generalizable PD signature.

**Counter-measure — report two numbers, always:**

| Experiment | Setup | What it tells you |
|---|---|---|
| **A. Within-pool CV** | Subject-grouped stratified CV over the pooled data | Upper-bound performance under ideal conditions |
| **B. Leave-one-dataset-out (LODO)** | Train on ds004584 + ds003490, test on **ds002778 only** | Does this generalize to unseen hardware, site, and population? |

The **gap between A and B is a finding, not a failure.** Reporting and discussing that gap honestly
is exactly what a good academic project does, and it directly answers the ds002778 curators' concern.

---

### Risk 5 — Class imbalance
**The failure:** ds004584 is 100 PD vs 49 HC (~67% PD). A model that predicts "PD" for everyone
scores 67% accuracy while being clinically useless. Accuracy alone hides this completely.

**Counter-measures:**
1. **Never report accuracy alone.** Report **balanced accuracy, ROC-AUC, sensitivity, specificity,
   F1, and the confusion matrix.**
2. Use `class_weight="balanced"` (or resampling) during training.
3. State the **majority-class baseline** explicitly next to every result.

---

### Risk 6 — Medication state (PD-specific confound)
**The failure:** PD patients ON dopaminergic medication have measurably different EEG from the same
patients OFF medication (that is literally the finding of the ds002778 source paper). Mixing ON and
OFF recordings silently changes what the model is learning.

**Counter-measures:**
1. **Pick one state for the main analysis** — use **OFF-medication** where available, as it reflects
   the untreated disease state and is the more conservative choice.
2. Keep ON-medication recordings for a **secondary experiment** (PD-ON vs PD-OFF vs HC three-class,
   or an ON/OFF within-subject comparison), which is a genuinely interesting extra result.
3. Never let both sessions of one subject enter training as if they were two independent people
   (see Risk 2).

---

### Risk 7 — Preprocessing leakage
**The failure:** fitting anything on the *whole* dataset before splitting — a scaler, ICA, PCA, or
feature-selection step — lets test-set information seep into training.

**Counter-measures:**
1. Wrap all fitted transforms in a scikit-learn `Pipeline` and fit **inside each CV fold only**.
2. Per-recording preprocessing (filtering, re-referencing, artifact removal) is computed from that
   recording alone, so it is leakage-free by construction — keep it that way.
3. If tuning hyperparameters, use **nested CV**; otherwise model selection leaks through the test set.

---

### Risk 8 — Small-N overfitting and "lucky" results
**The failure:** with ~230 subjects and hundreds of features, an impressive score can arise by chance.

**Counter-measures:**
1. **Permutation test:** shuffle the labels 1000× and re-run the full pipeline to build a null
   distribution. Report an empirical p-value. This is the strongest single defense of a small-N result.
2. Report **confidence intervals** across CV folds, not a bare point estimate.
3. **Prefer simple models.** Start with regularized logistic regression. Deep learning on ~230
   subjects is far more likely to overfit than to help — treat it as optional, not the goal.
4. **Keep the feature count sane** relative to subject count; apply regularization deliberately.

---

### Risk 9 — Artifacts masquerading as signal
**The failure:** blinks, jaw tension (EMG), and line noise are strong, and may differ systematically
between groups — PD patients can have more tremor-related muscle artifact, which a model will
happily latch onto.

**Counter-measures:**
1. Band-pass **1–45 Hz** and notch-filter **60 Hz** (both US datasets are 60 Hz mains — confirmed in
   ds002778's `PowerLineFrequency`).
2. **ICA-based blink removal via a frontal-channel proxy (Fp1/Fp2)**, not a dedicated EOG channel —
   implemented this way, not as originally planned, because no single EOG source is consistent across
   all three datasets (see §3, point 5). `find_bads_eog(raw, ch_name="Fp1"/"Fp2")` flags and removes
   the correlated ICA components.
3. Automatic artifact rejection of high-amplitude epochs — implemented as a **150 µV peak-to-peak
   threshold** (`mne.Epochs.drop_bad`), not the `autoreject` package, to avoid an extra dependency for
   a project already this multi-staged.
4. **Cap gamma-band claims.** High-frequency power is heavily EMG-contaminated; do not build the
   headline result on gamma.

---

## 5. Phased Execution Plan

### Phase 2 — Acquisition & Harmonization ✅ Complete
- Downloaded ds004584 and ds003490 (CC0, no request form needed) — via a cloud notebook rather than
  locally; see §12.
- Extended the existing validation pipeline to run over **all three** datasets.
- **`eeg_pipeline/datasets.py`** — one adapter per dataset, exposing a single uniform `Recording`
  interface with a globally unique `subject_uid`.
- **`eeg_pipeline/harmonization.py`** — shared channel intersection (30 channels), resample to
  250 Hz, common average reference (with Pz reconstruction for ds004584).
- **`eeg_pipeline/fetch.py`** *(not in the original plan)* — parallel S3 downloader.
- **Delivered:** `results/multi_dataset_inventory.csv`, `results/multi_dataset_validation.csv`,
  `results/harmonization_report.txt`. 270/270 recordings readable.

### Phase 3+4 — Preprocessing & Feature Extraction ✅ Complete (combined into one script)
Merged into a single `run_phase3_4.py` rather than two separate scripts: there is no reason to
persist an intermediate cleaned-epoch cache to disk when each recording can go straight from raw EEG
to feature rows in one pass, which also keeps cloud-notebook disk usage to "raw EEG in, one small
parquet file out."

- **`eeg_pipeline/preprocessing.py`**: filter (1–45 Hz) → notch (60 Hz) → ICA blink removal (frontal
  Fp1/Fp2 proxy — see Risk 9 update) → fixed-length epoching (4 s, 50% overlap) → 150 µV peak-to-peak
  epoch rejection.
- **`eeg_pipeline/features.py`**: relative band power (delta/theta/alpha/beta/gamma) ×30 channels,
  theta/alpha & theta/beta ratios, spectral entropy, 3 Hjorth parameters, and a lightweight log-log
  aperiodic exponent (a simplified alternative to a full FOOOF/specparam fit, avoiding that optional
  dependency) — **360 features per epoch**.
  - *Not implemented:* waveform-shape features (the ds002778 source paper's own method). Left as a
    possible Phase 7 addition if there's time, not blocking the core pipeline.
- **Delivered:** `results/features.parquet` (15,936 epochs × 360 features, 228 subjects, 54 MB) and
  `results/preprocessing_report.csv` (per-recording QC: epochs kept/dropped, ICA components excluded,
  or the failure reason). Run in 26.6 min on a Colab CPU runtime; 268/270 recordings succeeded.

### Phase 5 — Experiment Design
- **New module `eeg_pipeline/splits.py`**: `StratifiedGroupKFold` wrapper + LODO splitter +
  an assertion utility that fails loudly on any subject overlap.
- **Deliverable:** documented, reproducible split definitions (fixed random seed).

### Phase 6 — Modeling
- **New module `eeg_pipeline/models.py`**: Logistic Regression (baseline, interpretable) → SVM (RBF)
  → Random Forest / Gradient Boosting. Optional stretch goal: a small CNN (EEGNet-style).
- Everything inside `sklearn.Pipeline`; nested CV for any tuning.
- **Deliverable:** `results/model_comparison.csv` with the full metric suite for Experiment A and B.

### Phase 7 — Confound Audits & Interpretability
- Run the **dataset-origin adversarial check** (Risk 1), the **age/sex-only baseline** (Risk 3), and
  the **permutation test** (Risk 8).
- Feature importance / model coefficients → **do the top features match known PD biomarkers**
  (elevated theta, reduced alpha, abnormal beta over sensorimotor channels C3/Cz/C4)? Agreement with
  neurophysiology is strong evidence the model learned something real; disagreement is a red flag
  worth reporting honestly.
- **Deliverable:** `results/confound_report.md` + feature-importance and topographic plots.

### Phase 8 — Reporting
- Final report: methods, the risk register above, results for Experiments A and B, confound audits,
  limitations, and an explicit statement of what the model **cannot** be used for.
- **Deliverable:** report + reproducible `run_all.py`.

---

## 6. Evaluation Protocol (The Non-Negotiables)

Print this list and check it before believing any number:

1. ✅ Subject-grouped splits — no subject in both train and test, ever (ON/OFF sessions included)
2. ✅ Subject-level aggregated metrics as the headline result
3. ✅ Balanced accuracy + AUC + sensitivity + specificity + confusion matrix — never accuracy alone
4. ✅ Majority-class baseline reported alongside every result
5. ✅ Both within-pool CV **and** leave-one-dataset-out numbers reported
6. ✅ Dataset-origin adversarial check reported
7. ✅ Age/sex-only baseline reported
8. ✅ Permutation-test p-value reported
9. ✅ All transforms fitted inside folds only
10. ✅ Fixed random seeds; pinned dependency versions

---

## 7. What Success Actually Looks Like

Honest, literature-informed expectations — **not** promises:

| Metric | Realistic range | Comment |
|---|---|---|
| Within-pool subject-level balanced accuracy | ~70–85% | Consistent with published resting-EEG PD studies |
| Leave-one-dataset-out balanced accuracy | ~60–75% | Expected to be **lower** — that drop is a finding |
| Dataset-origin adversarial check | as close to chance as possible | High values invalidate the main result |
| Permutation-test p-value | < 0.05 | Confirms the result is not chance |

**A project reporting 78% with all nine audits passed is far stronger than one reporting 97% with
none of them.** If you see 95%+, assume leakage and go hunting for it — that is almost always what
it means on data of this size.

---

## 8. Open Questions — All Resolved in Phase 2/3/4

- [x] **ds004584 label column** — `GROUP` column, values `"PD"` / `"Control"`. Also carries `MOCA` and
      `UPDRS` clinical scores (captured in `Recording.extra`, unused so far — potential Phase 7 addition
      for a severity-correlation analysis).
- [x] **ds003490 task selection** — task label is `Rest` (both sessions); the oddball task is a
      separate, unused task label in the same dataset.
- [x] **ds003490 eyes-open/closed protocol** — resolved as "both, in one file": see §3 point 2. Handled
      by cropping to the eyes-open block via `events.tsv` trial-type labels.
- [x] **Final shared channel set** — 30 channels (not the ~32 estimated pre-download): see §3 point 4.
- [x] **Disk budget** — actual sizes: ds002778 547 MB, ds004584 2.9 GB, ds003490 5.9 GB (bigger than
      the ~2.8 GB estimate — its files include the full session, not just rest, so most of those bytes
      are discarded at crop time). ~9.4 GB total; a non-issue given the pivot to cloud-notebook
      processing (§12).

---

## 9. Ethics & Citation

- **ds002778's README asks that you email the curator (arockhil@uoregon.edu) before submitting any
  manuscript using the data**, and specifically flags PD-vs-HC machine-learning classification as an
  analysis they would want to review. For a course project this is unlikely to apply, but if any of
  this is submitted for publication, that email is required by the data-sharing terms.
- Cite the source papers for every dataset used (listed in each dataset's README).
- State clearly in the report that this is **a research exercise, not a diagnostic tool**, and must
  not be used for clinical decisions.

---

## 10. Repository Structure (Current)

```
parkinsons disease/
├── eeg_pipeline/                  # the pipeline package (all phases)
│   ├── config.py, io_utils.py     # paths, constants, BIDS discovery
│   ├── exploration.py, validation.py, visualization.py, quality.py   # Phase 1
│   ├── datasets.py, harmonization.py, fetch.py                       # Phase 2
│   ├── preprocessing.py, features.py                                 # Phase 3+4
│   ├── splits.py                  # Phase 5 — grouped CV + LODO
│   ├── models.py                  # Phase 6 — classifiers + evaluation
│   └── audits.py                  # Phase 7 — confound checks + feature importance
├── scripts/                       # one entry point per phase, run from the repo root
│   ├── run_all.py                 # every stage in order, one command
│   ├── run_phase1.py … run_phase7.py
│   ├── run_interpretability.py    # Phase 7 — grouped permutation importance
│   ├── train_final_model.py       # fit + save results/final_model.joblib
│   ├── predict_patient.py         # score a single new recording
│   └── make_visualizations.py     # regenerate figures/ from results/
├── colab/                         # notebook + code bundle for the heavy stages on Colab
├── docs/
│   ├── project_brief.pdf          # the team's original project brief
│   ├── PROJECT_PLAN.md            # ← this file
│   └── report/                    # final report (Markdown + LaTeX)
├── figures/                       # report figures (generated, committed)
├── data/                          # gitignored — downloaded datasets
├── ds002778/                      # gitignored — held-out external test set (local, 547 MB)
├── results/                       # gitignored — CSVs, features.parquet, final model
├── requirements.txt
└── README.md                      # quick-start / repo map
```

---

## 11. Immediate Next Step

*All phases are complete; this section is kept as written at the end of Phase 4.*

**Phase 5, first task:** build `eeg_pipeline/splits.py` — a `StratifiedGroupKFold(groups=subject_uid)`
wrapper plus a leave-one-dataset-out splitter (train on ds004584 + ds003490, test on ds002778), with a
loud assertion that fails any fold where a `subject_uid` appears on both sides. `features.parquet`
already carries `subject_uid`, `dataset`, and `group` for exactly this purpose. Phase 6 (model
training) follows immediately after and is expected to take seconds to minutes, not hours — the slow
part of this project was always the data pipeline, not the model fit.

---

## 12. Deviation From Plan: Cloud Notebook for Phases 2-4

The original plan assumed local download and processing throughout. In practice:

- A local download of ds004584 + ds003490 (~8.6 GB) measured at ~0.37 MB/s, projecting to **~6 hours**.
- The same transfer from OpenNeuro's public S3 bucket, run inside a Google Colab session, completed
  in **under 3 minutes** (verified: 9.4 GB across all three datasets, zero failed files) — because the
  data travels S3-to-cloud-datacenter rather than S3-to-home-connection.
- Preprocessing + feature extraction across 270 recordings (ICA fitting is the slow step) took
  26.6 minutes on a free Colab CPU runtime — plausible but slower on a typical home CPU.

**Resulting workflow, and the reasoning behind it:**

```
~9 GB raw EEG  →  Phases 2-4 on Colab (network + CPU heavy, run once)  →  features.parquet (54 MB)
                                                                              ↓
                                              Phases 5-8 on a laptop (fast, no internet needed)
```

Colab's storage is wiped between sessions, which is a non-issue: the raw EEG is disposable and
re-downloadable in minutes via `eeg_pipeline/fetch.py`, whereas `features.parquet` — the only artifact
worth preserving — is small enough for Google Drive, a git repo, or email. `config.py`'s
`PD_EEG_DATA_DIR` environment variable is what makes the identical code run unmodified in both
environments, so this was a change in *where* Phases 2-4 run, not a fork in the codebase.
