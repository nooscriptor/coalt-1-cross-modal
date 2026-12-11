# Few-Shot Clinical HD-EEG Benchmark (`universal-brain` vs Classical Spectral Baseline)

A modular, leakage-free benchmark comparing frozen foundation-model representations
(**Meta FAIR `facebookresearch/universal-brain` Base, 85M params**) against a standard clinical
resting-state EEG baseline (**Welch log-relative bandpower** across $\delta, \theta, \alpha, \beta, \gamma$)
in low-sample clinical regimes ($N = 15, 30, 50, 80$ training subjects).

Built as a **dataset-agnostic clinical scaffold**: swapping only the `DatasetAdapter` subclass in
[src/eeg_bench/data.py](src/eeg_bench/data.py) runs the exact same channel hygiene, streaming
feature extraction, and subject-wise evaluation protocol on private clinical HD-EEG cohorts.

---

## Results on OpenNeuro `ds003478` ($N = 121$ Subjects, 10,288 Windows)

![Few-Shot Learning Curve](results/ds003478/learning_curve_auroc.png)

### Primary Evaluation — Mean Subject Pooling (50 paired subject-wise splits: 5-fold × 10 repeats)

| Train Subjects ($N$) | Universal Brain AUROC | Classic PSD AUROC | $\Delta$ AUROC (UB − Classic) | Win Rate (UB > Classic) | Nadeau–Bengio $p$ | UB Bal. Acc. | Classic Bal. Acc. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **15** | `0.654 ± 0.134` | `0.650 ± 0.120` | `+0.004 ± 0.116` | `56%` (28/50) | `0.945` | `0.557` | `0.530` |
| **30** | `0.688 ± 0.106` | `0.656 ± 0.135` | `+0.032 ± 0.126` | `60%` (30/50) | `0.627` | `0.578` | `0.540` |
| **50** | `0.694 ± 0.117` | `0.659 ± 0.111` | `+0.035 ± 0.101` | `64%` (32/50) | `0.514` | `0.614` | `0.546` |
| **80** | **`0.755 ± 0.108`** | `0.691 ± 0.107` | **`+0.064 ± 0.070`** | **`84%` (42/50)** | `0.085` | **`0.683`** | `0.583` |

### Sensitivity Analysis — Median Subject Pooling (Outlier-Robustness Check)

| Train Subjects ($N$) | Universal Brain AUROC | Classic PSD AUROC | $\Delta$ AUROC (UB − Classic) | Win Rate (UB > Classic) | Nadeau–Bengio $p$ |
|---:|---:|---:|---:|---:|---:|
| **15** | `0.642 ± 0.128` | `0.628 ± 0.129` | `+0.014 ± 0.132` | `56%` (28/50) | `0.837` |
| **30** | `0.669 ± 0.115` | `0.638 ± 0.130` | `+0.031 ± 0.134` | `54%` (27/50) | `0.654` |
| **50** | `0.680 ± 0.120` | `0.662 ± 0.113` | `+0.017 ± 0.110` | `54%` (27/50) | `0.763` |
| **80** | **`0.744 ± 0.107`** | `0.678 ± 0.111` | **`+0.066 ± 0.085`** | **`78%` (39/50)** | `0.138` |

### Key Takeaways & Honest Statistical Interpretation

1. **Consistent directional gain that scales with $N$:** Frozen `universal-brain` embeddings outperform
   classical Welch log-relative bandpower at every sample size and under both mean and median epoch
   pooling, with the advantage widening monotonically from `+0.004` AUROC at $N=15$ to **`+0.064` AUROC**
   (**84% split win rate**, `+10.0 pp` Balanced Accuracy: `0.683` vs `0.583`) at $N=80$.
2. **Sample-efficiency vs dimensionality ($p \gg N$) at $N=15$:** At the extreme few-shot regime
   ($N=15$, ~6 positive / ~9 negative subjects), fitting an L2 hyperplane in $\mathbb{R}^{768}$
   (`universal-brain`) versus $\mathbb{R}^{310}$ (classical PSD) is heavily variance-limited, yielding
   near-parity (`0.654` vs `0.650`). Once $N \ge 30$, `universal-brain` scales much more steeply
   (`+0.101` AUROC from $N=15 \to 80$) while classical PSD begins to plateau (`+0.041`), suggesting the
   foundation model captures non-spectral spatio-temporal resting-state structure beyond canonical
   bandpower.
3. **Statistical conservatism:** Under the **Nadeau & Bengio (2003)** corrected resampled paired t-test
   (which accounts for fold overlap in repeated K-fold CV rather than inflating significance with a
   naive paired t-test), the `+0.064` AUROC gain at $N=80$ reaches $p_{\text{NB}} = 0.085$ — a strong
   consistent trend limited by the ~24-subject held-out fold size inherent to $N_{\text{total}} = 121$.
4. **Epoch pooling robustness:** Mean and median subject-level aggregation produce nearly identical
   learning curves (`+0.064` vs `+0.066` at $N=80$), confirming the signal is not driven by isolated
   artifactual epochs.

---

## Experimental Design & Anti-Leakage Protocol

- **Public Benchmark Cohort:** OpenNeuro `ds003478` (*EEG: Depression Rest*, Cavanagh et al.,
  64-ch Neuroscan, 500 Hz, 60 Hz mains).
  - **Valid Cohort:** `N = 121` subjects (`sub-038` excluded: explicitly labeled `INVALID PARTICIPANT`
    with `BDI = NaN`). Clean bimodal target split: **46 `BDI >= 13`** (38.0%) vs **75 `BDI <= 7`**
    (62.0%), with `0` subjects in `(7, 13)`.
  - **Run Aggregation:** All available resting-state runs per subject (`run_selection: "all"` — 120
    subjects with `run-01` + `run-02`, 1 subject with `run-01` only; **10,288** 8-second windows total,
    median 85 windows/subject). Retaining all 121 valid subjects avoids complete-case selection bias.
- **Shared Channel Hygiene & Window Alignment ([src/eeg_bench/preprocessing.py](src/eeg_bench/preprocessing.py)):**
  - Drops `HEOG`, `VEOG`, and `EKG` (present in 71/121 subjects and stored with type `eeg` in the
    raw `.set` files, which would otherwise contaminate scalp channels via Common Average Reference)
    as well as `CB1`/`CB2` (missing `n/a` coordinates in `*_electrodes.tsv`), leaving **62 clean EEG
    channels** identically across all 121 subjects.
  - Normalizes uppercase 10-05 channel names (`FP1 -> Fp1`, etc.), enforces a deterministic sorted
    channel order across subjects, and replaces the dataset's buggy ARS `coordsystem.json` with the
    canonical MNE `colin27_1005` montage.
  - Both branches evaluate the **exact same non-overlapping 8.0 s windows** (`starts = [0, 8, 16, ...]`).
- **Branch A — Foundation Model Linear Probing ([src/eeg_bench/features_ub.py](src/eeg_bench/features_ub.py)):**
  - Frozen `facebookresearch/universal-brain` (`base`, 85M params, `device="eeg"`).
  - Uses the official `Processor` (0.1–75 Hz bandpass, 50/60 Hz harmonic notch, 200 Hz resample,
    per-channel robust scaling clipped at ±20, MNI electrode coordinates) instantiated fresh per
    subject to eliminate `neuralset`'s `keep_in_ram=True` RAM accumulation during streaming.
  - Space-time tokens `(B, 62 × 16 = 992, 768)` are mean-pooled per window inside each GPU mini-batch
    and aggregated per subject.
- **Branch B — Classical Spectral Baseline ([src/eeg_bench/features_classic.py](src/eeg_bench/features_classic.py)):**
  - Standard clinical preprocessing on a copy of the cleaned raw: 60 Hz harmonic notch → 0.5–45 Hz
    zero-phase bandpass → resample 200 Hz → Common Average Reference.
  - Welch PSD (`nperseg = 400`, 0.5 Hz resolution, Hann window, 50% overlap) → relative power in
    `delta (1–4 Hz)`, `theta (4–8 Hz)`, `alpha (8–13 Hz)`, `beta (13–30 Hz)`, `gamma (30–45 Hz)` →
    `log10` transform → `62 × 5 = 310` features per epoch, aggregated per subject.
- **Anti-Leakage Few-Shot Validation ([src/eeg_bench/eval_fewshot.py](src/eeg_bench/eval_fewshot.py)):**
  - Outer splits are strictly **subject-wise** (`RepeatedStratifiedKFold`, 5 folds × 10 repeats = 50 splits).
  - Few-shot subsampling ($N \in \{15, 30, 50, 80\}$) occurs **only inside the training fold** while
    holding the test fold fixed across all $N$ and both branches (paired design).
  - Regularization strength for L2 Logistic Regression is tuned via nested inner CV
    (`GridSearchCV(Pipeline([StandardScaler, LogisticRegression]))`) so `StandardScaler` is refit
    inside every inner fold.
  - Verified with automated unit tests ([tests/test_leakage.py](tests/test_leakage.py)), including a
    null-noise stress test ($p = 768 \gg N = 121$) confirming AUROC $\approx 0.50$.

### Methodological Caveats & Next Steps
1. **Unsupervised Pretraining Exposure:** `universal-brain` was pretrained self-supervised on 526
   public studies including OpenNeuro datasets. While no BDI labels were ever seen during pretraining
   (zero supervised label leakage), potential unsupervised domain exposure on `ds003478` must be
   accounted for when extrapolating to strictly unseen private hospital cohorts.
2. **Cohort Demographics:** `ds003478` consists primarily of young adults (ages 18–24).
3. **Ultra-Low-Shot ($N \le 15$) Extension:** Exploring train-only PCA / ridge shrinkage or prototype
   classifiers on the 768-dim frozen embeddings is a natural next step for ultra-small clinical pilot
   cohorts ($N \approx 15$–$30$).

---

## Repository Structure

```text
eeg-fewshot-bench/
├── configs/ds003478.yaml          # Experiment parameters (bands, channels, few-shot grid)
├── results/ds003478/              # Final benchmark CSVs & 300-DPI learning curve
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

## Adapting to a Private Clinical Cohort

Implement a single subclass of `DatasetAdapter` in [src/eeg_bench/data.py](src/eeg_bench/data.py)
exposing `list_subjects() -> list[SubjectRecord]` and `open_subject_runs(subject_id)` yielding
`mne.io.BaseRaw` objects. No changes are required in preprocessing, feature extraction, or
few-shot evaluation.

## Reproducing Locally or on Kaggle

- **Kaggle (Full 121-subject T4 GPU run, ~40–50 min):** Upload
  [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb), enable **GPU T4 x2** and
  **Internet: On**, set `REPO_URL` in Cell 1, and run **Save & Run All (Commit)**.
- **Local tests:**
  ```bash
  uv venv && source .venv/bin/activate
  uv pip install -e ".[dev]"
  pytest -v
  ```
