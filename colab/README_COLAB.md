# Running this project on Google Colab

The heavy stages (downloading ~9 GB of EEG, preprocessing, feature extraction)
run far faster in a cloud notebook than on a home connection, because OpenNeuro
serves the data from a public S3 bucket that Colab can pull at 50–200 MB/s.

**Nothing is uploaded.** The datasets are already on the web; Colab downloads
them directly. Uploading a local copy would be the slowest possible route.

---

## What to do

### 1. Open the notebook in Colab

Go to <https://colab.research.google.com> → **Upload** → choose
`colab/PD_EEG_Pipeline_Colab.ipynb`.

Then set **Runtime → Change runtime type → CPU**. A GPU is not needed: the
planned models (logistic regression, SVM, random forest) are CPU-bound and take
seconds on a dataset this size.

### 2. Get the code into the session — pick one

**Option A — GitHub (recommended for a 3-person team).**
Push this project to a repo once, then in the notebook uncomment:

```python
!git clone https://github.com/chinmay1248/Parkinson-s-Disease.git project
%cd project
```

Every teammate and every fresh session then starts from identical code, and
changes are shared normally. This is worth the ten minutes of setup.

**Option B — upload the zip.**
Upload `colab/eeg_pipeline.zip` (29 KB) when the notebook's upload cell prompts
you. Simple, but must be redone every session.

### 3. Run the cells top to bottom

The notebook will:

1. install MNE
2. set `PD_EEG_DATA_DIR=/content/data`
3. download all three datasets from S3 in parallel (minutes, not hours)
4. run Phase 2 — inventory, validation, age balance, channel harmonization
5. (later) run Phases 3–4 and write `results/features.parquet`
6. save that features file to Google Drive

---

## The important idea: shrink before you move

```
~9 GB raw EEG  →  Phase 3 + 4 (run once)  →  ~20 MB features.parquet  →  all ML work
```

Colab storage is wiped when a session ends, and that is fine: the raw EEG is
disposable because it can be re-downloaded in minutes. The **features table is
the only artifact worth preserving**, and at a few tens of megabytes it fits in
Drive, in email, or in a git repo.

Once `features.parquet` exists, Phases 5–7 (splits, model training, confound
audits) run in seconds on any laptop — no internet and no cloud required.

---

## Division of labour

| Stage | Where | Why |
|---|---|---|
| Download, preprocess, feature extraction (Phases 2–4) | **Colab** | Network- and CPU-heavy; run once |
| Splits, models, confound audits (Phases 5–7) | **Laptop** | Seconds on a small table; easier to iterate and debug |
| Report (Phase 8) | Laptop | — |

---

## Notes and gotchas

- **Sessions expire** after ~12 hours (and sooner if idle). Save
  `features.parquet` to Drive *before* you stop working.
- **Free-tier RAM is ~12 GB.** The pipeline processes one recording at a time,
  so this is not a constraint — but do not try to load every recording at once.
- **Re-running the download cell is safe.** Existing files are skipped, so an
  interrupted download resumes rather than restarting.
- **Google Drive free tier is 15 GB.** Do not sync the raw EEG there; only the
  features and the small CSV reports.
- **Colab may occasionally fail to reach S3** on a flaky worker. Re-run the cell;
  the downloader retries three times per file and reports anything that failed.

---

## Local fallback

The same code runs locally with no changes:

```bash
python -m eeg_pipeline.fetch ds004584 ds003490 --dest data
python scripts/run_phase2.py
```

A partial local copy of both datasets is already in `data/` (~700 MB). It is
resumable, so those files will be skipped if you ever finish the download here.
Deleting `data/ds003490` and `data/ds004584` is safe once you have committed to
the Colab route.
