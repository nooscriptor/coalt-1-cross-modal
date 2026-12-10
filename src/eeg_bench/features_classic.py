"""Branch B: Classical clinical EEG spectral baseline (Welch log-relative bandpower).

Extracts relative power in the 5 canonical clinical bands (delta, theta, alpha, beta, gamma)
per electrode using Welch's method on the exact same 8-second windows seen by Branch A:
  - Relative power normalizes out inter-subject scalp impedance / global amplitude offsets.
  - Log10 transformation makes right-skewed power ratios approximately Gaussian, which
    improves linear separability for L2 Logistic Regression.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
from scipy.signal import welch

from .preprocessing import preprocess_for_classic, slice_epochs_from_starts

EPS = 1e-12


def _trapz(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)


def extract_classic_features(
    raw_clean: mne.io.BaseRaw,
    starts: Sequence[float],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute epoch-level and subject-level log-relative Welch bandpower features.

    Returns a dictionary containing:
      - ``epoch_features``: float32 array of shape ``(n_windows, n_channels * n_bands)``
      - ``subject_mean``: float32 array of shape ``(n_channels * n_bands,)``
      - ``subject_median``: float32 array of shape ``(n_channels * n_bands,)``
      - ``feature_names``: list[str] of length ``n_channels * n_bands``
      - ``ch_names``: list[str] in canonical order
    """
    prep_cfg = cfg["preprocessing"]
    feat_cfg = cfg["features_classic"]

    duration_s = float(prep_cfg["epoch_duration_s"])
    sfreq = float(prep_cfg["target_sfreq"])
    bands: dict[str, list[float]] = feat_cfg["bands"]
    n_fft = int(feat_cfg["welch_n_fft"])

    raw_classic = preprocess_for_classic(raw_clean, cfg)
    ch_names = list(raw_classic.ch_names)
    epochs = slice_epochs_from_starts(raw_classic, starts, duration_s=duration_s)
    del raw_classic
    gc.collect()

    # Vectorized Welch PSD: (W, C, T) -> (W, C, n_freqs)
    freqs, psd = welch(
        epochs,
        fs=sfreq,
        window="hann",
        nperseg=min(n_fft, epochs.shape[-1]),
        noverlap=min(n_fft, epochs.shape[-1]) // 2,
        axis=-1,
    )
    del epochs

    band_names = list(bands.keys())
    low_total = min(float(bounds[0]) for bounds in bands.values())
    high_total = max(float(bounds[1]) for bounds in bands.values())
    total_mask = (freqs >= low_total) & (freqs <= high_total)
    total_power = _trapz(psd[..., total_mask], freqs[total_mask], axis=-1)  # (W, C)

    n_windows, n_channels = total_power.shape
    rel_log_bands = np.empty((n_windows, n_channels, len(band_names)), dtype=np.float32)

    for b_idx, b_name in enumerate(band_names):
        f_lo, f_hi = float(bands[b_name][0]), float(bands[b_name][1])
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            raise ValueError(
                f"No Welch frequency bins found in band '{b_name}' [{f_lo}, {f_hi}] Hz"
            )
        bp = _trapz(psd[..., mask], freqs[mask], axis=-1)
        rel_power = bp / (total_power + EPS)
        rel_log_bands[:, :, b_idx] = np.log10(rel_power + EPS).astype(np.float32)

    epoch_features = rel_log_bands.reshape(n_windows, n_channels * len(band_names))
    feature_names = [f"{ch}_{b}" for ch in ch_names for b in band_names]

    return {
        "epoch_features": epoch_features,
        "subject_mean": epoch_features.mean(axis=0).astype(np.float32),
        "subject_median": np.median(epoch_features, axis=0).astype(np.float32),
        "feature_names": feature_names,
        "ch_names": ch_names,
    }
