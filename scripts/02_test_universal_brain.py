#!/usr/bin/env python3
"""Step 3: Smoke test for facebookresearch/universal-brain on real ds003478 sub-001 data.

Verifies before building the full pipeline:
  1. Python >= 3.12, PyTorch device (CUDA / MPS / CPU), and universal_brain install.
  2. Exact signatures of load_processor / load_encoder and their __call__/forward methods.
  3. Channel cleaning (drop HEOG/VEOG/CB1/CB2, fix 10-05 casing, apply clean montage)
     and whether processor() accepts an in-memory MNE Raw or requires a file path.
  4. Exact input dict keys, shapes, dtypes, and NaN/Inf sanity (incl. MNI coordinates).
  5. Forward pass output shape, embedding pooling shape, latency, and peak VRAM (on CUDA).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import sys
import tempfile
import time
from pathlib import Path

import mne
import torch

DEFAULT_SET_PATH = Path("data/inspect/ds003478/sub-001/eeg/sub-001_task-Rest_run-01_eeg.set")

DROP_CHANNELS = ["HEOG", "VEOG", "CB1", "CB2"]
CHANNEL_RENAME = {
    "FP1": "Fp1",
    "FPZ": "Fpz",
    "FP2": "Fp2",
    "FZ": "Fz",
    "FCZ": "FCz",
    "CZ": "Cz",
    "CPZ": "CPz",
    "PZ": "Pz",
    "POZ": "POz",
    "OZ": "Oz",
}


def pick_torch_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_and_clean_raw(set_path: Path) -> mne.io.BaseRaw:
    """Load EEGLAB .set, strip non-EEG/NaN-coord channels, canonicalize 10-05 montage."""
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose="ERROR")
    to_drop = [ch for ch in DROP_CHANNELS if ch in raw.ch_names]
    if to_drop:
        raw.drop_channels(to_drop)
    rename_map = {k: v for k, v in CHANNEL_RENAME.items() if k in raw.ch_names}
    if rename_map:
        raw.rename_channels(rename_map)

    # Use colin27_1005 on MNE >= 1.12, fallback to standard_1005 on older MNE
    try:
        montage = mne.channels.make_standard_montage("colin27_1005")
    except ValueError:
        montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="raise")
    return raw


def summarize_nested(obj, prefix: str = "  ") -> None:
    """Recursively print shapes, dtypes, min/max, and NaN counts for tensors/dicts."""
    if isinstance(obj, torch.Tensor):
        nan_ct = int(torch.isnan(obj).sum().item()) if obj.is_floating_point() else 0
        inf_ct = int(torch.isinf(obj).sum().item()) if obj.is_floating_point() else 0
        stats = ""
        if obj.numel() > 0 and (obj.is_floating_point() or obj.dtype in (torch.int32, torch.int64)):
            f = obj.float()
            stats = f" min={f.min().item():.4g} max={f.max().item():.4g}"
        print(
            f"{prefix}Tensor shape={tuple(obj.shape)} dtype={obj.dtype} "
            f"device={obj.device}{stats} nan={nan_ct} inf={inf_ct}"
        )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            print(f"{prefix}[{k}]:")
            summarize_nested(v, prefix + "  ")
    elif isinstance(obj, (list, tuple)):
        print(f"{prefix}{type(obj).__name__}(len={len(obj)}):")
        for idx, item in enumerate(obj[:4]):
            print(f"{prefix}  [{idx}]:")
            summarize_nested(item, prefix + "    ")
    else:
        print(f"{prefix}{type(obj).__name__}: {repr(obj)[:120]}")


def move_to_device(obj, device: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def call_processor(processor, raw: mne.io.BaseRaw, starts: list[float], duration: float):
    """Try passing MNE Raw directly; fallback to temporary .fif if processor requires a Path."""
    # Try in-memory Raw first
    try:
        out = processor(raw, starts=starts, duration=duration)
        print("  -> processor accepted in-memory MNE Raw directly.")
        return out
    except Exception as exc_raw:
        print(f"  -> processor(raw, ...) failed ({type(exc_raw).__name__}: {exc_raw})")
        print("  -> Retrying via temporary .fif file...")

    with tempfile.TemporaryDirectory() as tmpdir:
        fif_path = Path(tmpdir) / "cleaned_raw.fif"
        raw.save(str(fif_path), overwrite=True, verbose="ERROR")
        try:
            out = processor(fif_path, starts=starts, duration=duration)
            print("  -> processor accepted Path to temporary .fif (with duration arg).")
            return out
        except TypeError:
            out = processor(fif_path, starts=starts)
            print("  -> processor accepted Path to temporary .fif (without duration arg).")
            return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test for facebookresearch/universal-brain.")
    parser.add_argument(
        "--size",
        default="xtiny",
        choices=["xtiny", "tiny", "small", "base"],
        help="Model size to test (default: xtiny for fast local test; use base on Kaggle T4).",
    )
    parser.add_argument(
        "--set-path",
        type=Path,
        default=DEFAULT_SET_PATH,
        help="Path to sub-001 .set file downloaded in Step 2.",
    )
    parser.add_argument(
        "--n-windows",
        type=int,
        default=4,
        help="Number of 8-second windows to run in a single batch (default: 4).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device: auto, cpu, mps, cuda (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 72)
    print("UNIVERSAL-BRAIN SMOKE TEST")
    print("=" * 72)
    print(f"Python  : {sys.version.split()[0]}")
    print(f"PyTorch : {torch.__version__}")
    print(f"MNE     : {mne.__version__}")

    device = pick_torch_device(args.device)
    print(f"Device  : {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU     : {props.name} ({props.total_memory / 1e9:.2f} GB VRAM)")

    try:
        from universal_brain import load_encoder, load_processor
    except ImportError as exc:
        print("\nERROR: universal_brain is not installed in this environment.")
        print("Install with:")
        print("  uv pip install git+https://github.com/facebookresearch/universal-brain")
        raise SystemExit(1) from exc

    print("\nSignatures:")
    print(f"  load_processor : {inspect.signature(load_processor)}")
    print(f"  load_encoder   : {inspect.signature(load_encoder)}")

    print(f"\nLoading processor & encoder (size='{args.size}', device='eeg')...")
    t0 = time.perf_counter()
    processor = load_processor(args.size, device="eeg")
    encoder = load_encoder(args.size, device="eeg")
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"Loaded in {time.perf_counter() - t0:.2f} s | Parameters: {n_params / 1e6:.2f} M")
    print(f"  processor.__call__ : {inspect.signature(processor.__call__)}")
    print(f"  encoder.forward    : {inspect.signature(encoder.forward)}")

    if not args.set_path.exists():
        print(f"\nERROR: {args.set_path} not found. Run scripts/01_inspect_ds003478.py first.")
        raise SystemExit(1)

    print(f"\nLoading & cleaning {args.set_path}...")
    raw = load_and_clean_raw(args.set_path)
    print(f"Cleaned Raw: {len(raw.ch_names)} ch @ {raw.info['sfreq']} Hz, {raw.times[-1]:.1f} s")

    starts = [float(i * 8) for i in range(args.n_windows)]
    print(f"\nRunning processor on {len(starts)} windows (starts={starts}, duration=8.0)...")
    t1 = time.perf_counter()
    inputs = call_processor(processor, raw, starts=starts, duration=8.0)
    print(f"Processor finished in {time.perf_counter() - t1:.2f} s")
    print("Processor output structure:")
    summarize_nested(inputs)

    del raw
    gc.collect()

    print(f"\nRunning frozen encoder forward pass on {device}...")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    inputs_dev = move_to_device(inputs, device)
    t2 = time.perf_counter()
    with torch.inference_mode():
        if isinstance(inputs_dev, dict):
            outputs = encoder(**inputs_dev)
        else:
            outputs = encoder(inputs_dev)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t2

    print(f"Forward pass finished in {elapsed:.2f} s ({elapsed / args.n_windows:.3f} s/window)")
    print("Encoder output structure:")
    summarize_nested(outputs)

    if isinstance(outputs, torch.Tensor) and outputs.ndim == 3:
        pooled = outputs.mean(dim=1)
        print(f"\nMean-pooled window embedding shape: {tuple(pooled.shape)}")
        subj_vec = pooled.mean(dim=0)
        print(f"Mean-pooled subject embedding shape: {tuple(subj_vec.shape)}")

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"Peak CUDA VRAM allocated: {peak_gb:.3f} GB")

    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()
