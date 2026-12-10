"""Automated anti-leakage and EEG preprocessing contract tests."""

from __future__ import annotations

import mne
import numpy as np

from eeg_bench.eval_fewshot import compute_paired_comparison, evaluate_fewshot_benchmark
from eeg_bench.features_classic import extract_classic_features
from eeg_bench.preprocessing import (
    clean_raw_channels,
    compute_window_starts,
    preprocess_for_classic,
)


def _make_dummy_cfg() -> dict:
    return {
        "preprocessing": {
            "native_sfreq": 500.0,
            "target_sfreq": 200.0,
            "l_freq": 0.5,
            "h_freq": 45.0,
            "notch_freq": 60.0,
            "reference": "average",
            "drop_channels": ["HEOG", "VEOG", "CB1", "CB2"],
            "channel_rename": {"FP1": "Fp1", "CZ": "Cz", "OZ": "Oz"},
            "montage": "standard_1005",
            "epoch_duration_s": 8.0,
            "epoch_overlap_s": 0.0,
        },
        "features_classic": {
            "bands": {
                "delta": [1.0, 4.0],
                "theta": [4.0, 8.0],
                "alpha": [8.0, 13.0],
                "beta": [13.0, 30.0],
                "gamma": [30.0, 45.0],
            },
            "welch_n_fft": 400,
        },
        "evaluation": {
            "n_shots": [15, 30, 50, 80],
            "n_splits": 5,
            "n_repeats": 4,
            "inner_cv_splits": 3,
            "random_seed": 42,
            "logreg_c_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
        },
    }


def _make_synthetic_raw(ch_names: list[str], duration_s: float = 30.0, sfreq: float = 500.0):
    rng = np.random.default_rng(0)
    n_times = int(duration_s * sfreq)
    data = rng.normal(0.0, 1e-5, size=(len(ch_names), n_times))
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_null_noise_yields_chance_auroc_no_leakage():
    """On pure high-dimensional Gaussian noise (p=768 >> N=121), AUROC must hover near 0.50.

    Any scaler, feature-selection, or inner-CV leakage inflates AUROC well above 0.50 here.
    """
    rng = np.random.default_rng(123)
    n_subjects = 121
    y = np.array([1] * 46 + [0] * 75, dtype=np.int64)
    rng.shuffle(y)
    sids = np.array([f"sub-{i:03d}" for i in range(1, n_subjects + 1)])

    X_ub_noise = rng.normal(size=(n_subjects, 768)).astype(np.float32)
    X_cl_noise = rng.normal(size=(n_subjects, 310)).astype(np.float32)

    cfg = _make_dummy_cfg()
    raw_df, summary_df = evaluate_fewshot_benchmark(
        {"universal_brain": X_ub_noise, "classic_psd": X_cl_noise},
        labels=y,
        subject_ids=sids,
        cfg=cfg,
    )

    assert len(raw_df) == 2 * len(cfg["evaluation"]["n_shots"]) * 5 * 4
    for _, row in summary_df.iterrows():
        assert 0.40 <= row["auroc_mean"] <= 0.60, (
            f"Suspicious AUROC on pure noise ({row['branch']}, N={row['n_shot']}): "
            f"{row['auroc_mean']:.3f}"
        )

    paired = compute_paired_comparison(raw_df, "universal_brain", "classic_psd", n_splits=5)
    assert len(paired) == len(cfg["evaluation"]["n_shots"])
    assert np.all(np.isfinite(paired["nb_p_value"]))


def test_channel_hygiene_and_deterministic_ordering():
    """Verify EOG/CB channels are dropped, casing normalized, and channel order is invariant."""
    cfg = _make_dummy_cfg()
    raw_a = _make_synthetic_raw(["OZ", "HEOG", "FP1", "CB1", "CZ", "F3", "VEOG", "CB2"])
    raw_b = _make_synthetic_raw(["F3", "CZ", "VEOG", "CB2", "OZ", "FP1", "HEOG", "CB1"])

    clean_a = clean_raw_channels(raw_a, cfg)
    clean_b = clean_raw_channels(raw_b, cfg)

    expected = ["Cz", "F3", "Fp1", "Oz"]
    assert clean_a.ch_names == expected
    assert clean_b.ch_names == expected
    assert clean_a.info.get("dig") is not None


def test_classic_pipeline_does_not_mutate_clean_raw_and_matches_windows():
    """Verify preprocess_for_classic leaves raw_clean untouched and produces finite features."""
    cfg = _make_dummy_cfg()
    raw = _make_synthetic_raw(
        ["FP1", "CZ", "OZ", "F3", "HEOG", "VEOG", "CB1", "CB2"], duration_s=30.0
    )
    clean = clean_raw_channels(raw, cfg)
    orig_data = clean.get_data().copy()

    starts = compute_window_starts(clean, duration_s=8.0, overlap_s=0.0)
    assert starts == [0.0, 8.0, 16.0]  # 30 - 0.25 = 29.75 -> 3 full 8s windows

    classic_raw = preprocess_for_classic(clean, cfg)
    assert classic_raw.info["sfreq"] == 200.0
    assert clean.info["sfreq"] == 500.0
    np.testing.assert_array_equal(clean.get_data(), orig_data)

    res = extract_classic_features(clean, starts, cfg)
    assert res["epoch_features"].shape == (3, 4 * 5)
    assert res["subject_mean"].shape == (20,)
    assert np.all(np.isfinite(res["epoch_features"]))
    assert len(res["feature_names"]) == 20
