# EEG Few-Shot Benchmark (`universal-brain` vs Classical Spectral Baseline)

Modular, leakage-free benchmark comparing frozen foundation-model representations
(`facebookresearch/universal-brain`, Meta FAIR) against a classical clinical EEG spectral
baseline (Welch log-relative bandpower) under low-sample regimes
($N = 15, 30, 50, 80$ training subjects).

Designed as a **dataset-agnostic clinical scaffold**: swapping only the `DatasetAdapter`
subclass in [src/eeg_bench/data.py](src/eeg_bench/data.py) lets the identical preprocessing,
feature extraction, and subject-wise evaluation pipeline run on private clinical HD-EEG cohorts.

---

## Experimental Design

- **Public Benchmark Cohort:** OpenNeuro `ds003478` (*EEG: Depression Rest*, Cavanagh et al.,
  64-ch Neuroscan, 500 Hz, 60 Hz mains).
  - **Valid Cohort:** `N = 121` subjects (`sub-038` excluded: explicitly labeled `INVALID PARTICIPANT`
    with `BDI = NaN`). Clean bimodal target split: **46 `BDI >= 13`** (38.0%) vs **75 `BDI <= 7`**
    (62.0%), with `0` subjects in `(7, 13)`.
  - **Run Aggregation:** All available resting-state runs per subject (`run_selection: "all"` —
    120 subjects with `run-01` + `run-02`, 1 subject with `run-01` only). Retaining all 121 valid
    subjects avoids complete-case selection bias while maximizing per-subject EEG duration (~14.5 min
    for 2 runs, balanced 50/50 Eyes Open / Eyes Closed). Epochs from all runs of a subject are
    aggregated at the subject level strictly inside each subject-wise split.
- **Shared Channel Hygiene & Window Alignment ([src/eeg_bench/preprocessing.py](src/eeg_bench/preprocessing.py)):**
  - Drops `HEOG`, `VEOG`, and `EKG` (present in 71/121 subjects, all stored with type `eeg` in the
    raw `.set` files, which would otherwise contaminate scalp channels through Common Average
    Reference) and `CB1`/`CB2` (missing `n/a` coordinates in `*_electrodes.tsv`), leaving **62 clean
    EEG channels** identically across all 121 subjects.
  - Normalizes uppercase 10-05 channel names (`FP1 -> Fp1`, etc.), enforces a deterministic sorted
    channel order across subjects, and replaces the dataset's buggy ARS `coordsystem.json` with
    the canonical MNE `colin27_1005` montage.
  - Both branches evaluate the **exact same non-overlapping 8.0 s windows** (`starts = [0, 8, 16, ...]`).
- **Branch A — Foundation Model Linear Probing ([src/eeg_bench/features_ub.py](src/eeg_bench/features_ub.py)):**
  - Frozen `facebookresearch/universal-brain` (`base`, 85M params, `device="eeg"`).
  - Uses the official `Processor` (0.1–75 Hz bandpass, 50/60 Hz harmonic notch, 200 Hz resample,
    per-channel robust scaling clipped at ±20, MNI electrode coordinates) instantiated fresh per
    subject to prevent `neuralset`'s `keep_in_ram=True` memory accumulation across 121 subjects.
  - Tokens `(B, 62 * 16 = 992, 768)` are mean-pooled per window and aggregated across windows
    (mean; median saved for sensitivity analysis).
- **Branch B — Classical Spectral Baseline ([src/eeg_bench/features_classic.py](src/eeg_bench/features_classic.py)):**
  - Standard clinical preprocessing on a copy of the cleaned raw: 60 Hz harmonic notch →
    0.5–45 Hz zero-phase bandpass → resample 200 Hz → Common Average Reference.
  - Welch PSD (`nperseg = 400`, 0.5 Hz resolution, Hann window, 50% overlap) → relative power in
    `delta (1–4 Hz)`, `theta (4–8 Hz)`, `alpha (8–13 Hz)`, `beta (13–30 Hz)`, `gamma (30–45 Hz)` →
    `log10` transform → `62 × 5 = 310` features per epoch, aggregated per subject.
- **Anti-Leakage Few-Shot Validation ([src/eeg_bench/eval_fewshot.py](src/eeg_bench/eval_fewshot.py)):**
  - Outer splits are strictly **subject-wise** (`RepeatedStratifiedKFold`, 5 folds × 10 repeats = 50 splits).
  - Few-shot subsampling ($N \in \{15, 30, 50, 80\}$) occurs **only inside the training fold** while
    holding the test fold fixed across all $N$ and both branches (paired design).
  - Hyperparameter `C` (or `alpha = 1/C`) for L2 Logistic Regression is tuned via nested inner CV
    (`GridSearchCV(Pipeline([StandardScaler, LogisticRegression]))`) so `StandardScaler` is refit
    inside every inner fold.
  - Paired significance uses the **Nadeau & Bengio (2003)** corrected resampled paired t-test.

### Methodological Caveats
1. **Pretraining Exposure:** `universal-brain` was pretrained self-supervised on 526 public studies
   including OpenNeuro recordings. While no BDI labels were ever seen during pretraining (zero
   supervised label leakage), potential unsupervised domain exposure on `ds003478` must be kept in
   mind when extrapolating to fully unseen private clinical cohorts.
2. **Cohort Demographics:** `ds003478` consists primarily of young adults (ages 18–24).

---

## Repository Structure

```text
eeg-fewshot-bench/
├── configs/ds003478.yaml          # Experiment parameters (bands, channels, few-shot grid)
├── src/eeg_bench/
│   ├── data.py                    # Abstract DatasetAdapter + streaming S3 OpenNeuro loader
│   ├── preprocessing.py           # Channel hygiene, canonical montage, shared 8s windows
│   ├── features_classic.py        # Branch B: Welch log-relative bandpower (310 dims)
│   ├── features_ub.py             # Branch A: Frozen Universal Brain extractor (768 dims)
│   ├── pipeline.py                # Resume-safe subject-by-subject streaming orchestrator
│   └── eval_fewshot.py            # Subject-wise few-shot CV, Nadeau-Bengio test, plotting
├── scripts/
│   ├── 01_inspect_ds003478.py     # Metadata inspection & 0-MB S3 run audit (--audit-runs)
│   ├── 02_test_universal_brain.py # Universal Brain API & VRAM smoke test
│   └── 03_run_benchmark.py        # Full streaming extraction + evaluation CLI
├── notebooks/
│   └── kaggle_runner.ipynb        # Autonomous Kaggle T4 notebook (auto Python 3.12 via uv)
└── tests/
    └── test_leakage.py            # Anti-leakage (null noise p=768>>N) & preprocessing tests
```

---

## Running on Kaggle (Recommended for Full 121-Subject Run)

1. Push this repository to GitHub.
2. Upload [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb) to Kaggle.
3. Enable **Accelerator: GPU T4 x2** (or T4) and **Internet: On**.
4. Set `REPO_URL` in Cell 1 and **Run All**.
   - Cell 2 automatically verifies Python ≥ 3.12 (bootstrapping a Python 3.12 venv via `uv` if the
     Kaggle kernel is 3.10/3.11).
   - Extraction streams 1 subject at a time via `/kaggle/tmp` (~68 MB peak disk) and checkpoints
     every subject to `/kaggle/working/outputs/ds003478/per_subject/` so interrupted sessions
     resume cleanly.

## Local Development & Tests

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
uv pip install git+https://github.com/facebookresearch/universal-brain

# Run anti-leakage and preprocessing contract tests
pytest -v

# Offline 1-subject smoke test (after scripts/01_inspect_ds003478.py)
python scripts/03_run_benchmark.py \
  --local-dir data/inspect/ds003478 \
  --out-dir outputs/smoke_sub001 \
  --ub-size xtiny --max-subjects 1 --skip-eval
```
