"""Shared EEG channel hygiene, window alignment, and classical spectral preprocessing.

Key methodological guarantees:
1. Channel cleaning runs BEFORE any referencing or feature extraction:
   - Removes non-EEG channels mislabeled as 'eeg' (HEOG/VEOG) so eye blinks do NOT leak
     into every scalp electrode through Common Average Reference (CAR).
   - Removes channels with missing 3D coordinates (CB1/CB2) and replaces the buggy ARS
     coordsystem with a canonical MNE 10-05 montage.
   - Enforces a deterministic sorted channel order so classical feature columns match
     identically across all subjects.
2. Shared window start times (8.0 s non-overlapping) ensure Branch A (Universal Brain)
   and Branch B (Classical Welch PSD) evaluate the exact same temporal segments.
3. Branch A receives the channel-cleaned raw WITHOUT extra bandpass/resampling because
   Universal Brain's official processor applies its own pretraining pipeline (0.1-75 Hz,
   notch 50/60 Hz + harmonics, 200 Hz, robust scaling +-20). Branch B runs standard
   clinical preprocessing on a copy (notch -> bandpass -> resample -> CAR).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mne
import numpy as np


def _load_standard_montage(name: str) -> mne.channels.DigMontage:
    """Load canonical 10-05 montage across MNE versions (colin27_1005 on MNE >= 1.12)."""
    if name == "standard_1005":
        try:
            return mne.channels.make_standard_montage("colin27_1005")
        except ValueError:
            return mne.channels.make_standard_montage("standard_1005")
    return mne.channels.make_standard_montage(name)


def clean_raw_channels(raw: mne.io.BaseRaw, cfg: dict[str, Any]) -> mne.io.BaseRaw:
    """Clean channel set, canonicalize names/order, and attach standard 3D montage."""
    prep = cfg["preprocessing"]
    cleaned = raw.copy()

    drop_list = [ch for ch in prep.get("drop_channels", []) if ch in cleaned.ch_names]
    if drop_list:
        cleaned.drop_channels(drop_list)

    rename_cfg: dict[str, str] = prep.get("channel_rename", {})
    rename_map = {k: v for k, v in rename_cfg.items() if k in cleaned.ch_names}
    if rename_map:
        cleaned.rename_channels(rename_map)

    # Keep only EEG channels and enforce deterministic alphabetical channel order
    cleaned.pick("eeg")
    canonical_order = sorted(cleaned.ch_names)
    cleaned.reorder_channels(canonical_order)

    montage_name = prep.get("montage")
    if montage_name:
        montage = _load_standard_montage(montage_name)
        cleaned.set_montage(montage, on_missing="raise")

    return cleaned


def compute_window_starts(
    raw: mne.io.BaseRaw,
    duration_s: float = 8.0,
    overlap_s: float = 0.0,
    tail_margin_s: float = 0.25,
) -> list[float]:
    """Compute deterministic window start times (in seconds) within recording bounds.

    A small ``tail_margin_s`` avoids off-by-one sample edge errors when resampling
    500 Hz -> 200 Hz inside neuralset/MNE at the exact end of a recording.
    """
    step = duration_s - overlap_s
    if step <= 0:
        raise ValueError(
            f"Window step must be > 0 (got duration={duration_s}, overlap={overlap_s})"
        )

    max_time = float(raw.times[-1]) - tail_margin_s
    starts: list[float] = []
    t = 0.0
    while t + duration_s <= max_time:
        starts.append(round(t, 6))
        t += step
    return starts


def preprocess_for_classic(raw_clean: mne.io.BaseRaw, cfg: dict[str, Any]) -> mne.io.BaseRaw:
    """Apply standard clinical resting-state preprocessing for classical PSD baseline.

    Order matters:
      1. Notch filter (powerline + harmonics) while still at native sfreq (500 Hz).
      2. Zero-phase bandpass (0.5-45 Hz) BEFORE resampling to act as anti-aliasing filter.
      3. Resample to target_sfreq (200 Hz) to match Branch A temporal resolution.
      4. Common Average Reference (CAR) on clean scalp EEG channels only.
    """
    prep = cfg["preprocessing"]
    raw = raw_clean.copy()

    sfreq_native = float(raw.info["sfreq"])
    notch_freq = prep.get("notch_freq")
    if notch_freq is not None:
        nyquist = sfreq_native / 2.0
        harmonics = [
            float(notch_freq * k)
            for k in range(1, int(nyquist // float(notch_freq)) + 1)
            if notch_freq * k < nyquist - 1.0
        ]
        if harmonics:
            raw.notch_filter(freqs=harmonics, verbose="ERROR")

    l_freq = prep.get("l_freq")
    h_freq = prep.get("h_freq")
    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq=l_freq, h_freq=h_freq, verbose="ERROR")

    target_sfreq = float(prep["target_sfreq"])
    if abs(float(raw.info["sfreq"]) - target_sfreq) > 1e-3:
        raw.resample(target_sfreq, verbose="ERROR")

    ref = prep.get("reference")
    if ref == "average":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    return raw


def slice_epochs_from_starts(
    raw: mne.io.BaseRaw,
    starts: Sequence[float],
    duration_s: float,
) -> np.ndarray:
    """Slice exact (n_windows, n_channels, n_samples) float32 array from shared start times."""
    sfreq = float(raw.info["sfreq"])
    n_samples = int(round(duration_s * sfreq))
    data = raw.get_data()  # (n_channels, n_times)

    epochs = np.empty((len(starts), data.shape[0], n_samples), dtype=np.float32)
    for i, start_s in enumerate(starts):
        s0 = int(round(start_s * sfreq))
        s1 = s0 + n_samples
        if s1 > data.shape[1]:
            raise ValueError(
                f"Window [{start_s:.2f}s, {start_s + duration_s:.2f}s] exceeds signal length "
                f"({data.shape[1] / sfreq:.2f}s)"
            )
        epochs[i] = data[:, s0:s1].astype(np.float32, copy=False)

    return epochs
