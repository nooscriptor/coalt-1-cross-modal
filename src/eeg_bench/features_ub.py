"""Branch A: Frozen Meta Universal Brain foundation-model feature extractor.

Engineering choices for Kaggle (15 GB RAM, T4 16 GB VRAM):
1. Frozen backbone (``eval()`` + ``requires_grad_(False)`` + ``torch.inference_mode()``):
   linear probing only, zero fine-tuning.
2. Per-subject fresh ``Processor`` from the cached tokenizer config:
   ``universal_brain.processor.Processor`` sets ``keep_in_ram=True`` on its internal
   NeuralSet extractors; reusing one Processor across 121 subjects with random temp
   paths would silently leak ~6-7 GB of RAM. Instantiating a lightweight Processor per
   subject from the already-loaded tokenizer dict costs <1 ms (zero network calls) and
   guarantees flat RAM across the full cohort.
3. In-batch token mean-pooling:
   For 62 channels x 16 patches = 992 tokens x 768 dims, keeping unpooled tokens for 60
   windows wastes ~180 MB per subject. Pooling ``(B, N_tokens, D) -> (B, D)`` inside each
   mini-batch keeps VRAM and RAM tiny.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
import torch


def resolve_torch_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class UniversalBrainExtractor:
    """Frozen Universal Brain encoder wrapper for streaming subject-by-subject extraction."""

    def __init__(
        self,
        model_size: str = "base",
        device_modality: str = "eeg",
        batch_size: int = 8,
        torch_device: str = "auto",
        use_fp16_on_cuda: bool = True,
    ) -> None:
        from neuraltrain.pretrain import encoder as ub_encoder
        from universal_brain import load_encoder
        from universal_brain.checkpoints import resolve
        from universal_brain.processor import Processor

        self.model_size = model_size
        self.device_modality = device_modality
        self.batch_size = int(batch_size)
        self.device = resolve_torch_device(torch_device)
        self.use_fp16 = bool(use_fp16_on_cuda and self.device.type == "cuda")
        self._Processor = Processor

        # Cache tokenizer config once (avoids repeated HF Hub metadata checks)
        checkpoint, config_path = resolve(model_size)
        if config_path is None:
            experiment = ub_encoder.read_release_config(checkpoint)
        else:
            experiment = ub_encoder.upgrade_config(ub_encoder.read_config(config_path))
        tokenizers = experiment["brain_model_config"]["tokenizers"]
        self._tokenizer_cfg = tokenizers[ub_encoder.neuro_modality(tokenizers, device_modality)]

        # Load frozen encoder once on target compute device
        self.encoder = load_encoder(model_size, device=device_modality, progress=False)
        self.encoder = self.encoder.to(self.device).eval()
        for param in self.encoder.parameters():
            param.requires_grad_(False)

    def _make_fresh_processor(self):
        """Create a fresh Processor so NeuralSet's keep_in_ram cache never accumulates."""
        return self._Processor.from_tokenizer(self._tokenizer_cfg)

    def extract_subject(
        self,
        raw_clean: mne.io.BaseRaw,
        starts: Sequence[float],
        duration_s: float = 8.0,
    ) -> dict[str, Any]:
        """Extract epoch-level and subject-level frozen embeddings for one cleaned Raw."""
        if len(starts) == 0:
            raise ValueError("starts must contain at least one window.")

        processor = self._make_fresh_processor()
        try:
            inputs = processor(raw_clean, starts=list(starts), duration=duration_s)
        finally:
            del processor
            gc.collect()

        x_all: torch.Tensor = inputs["x"]  # (W, C, T) on CPU
        pos_all: torch.Tensor | None = inputs.get("channel_positions")  # (W, C, 3) on CPU
        n_windows = int(x_all.shape[0])

        pooled_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for i0 in range(0, n_windows, self.batch_size):
                i1 = min(i0 + self.batch_size, n_windows)
                batch: dict[str, torch.Tensor] = {
                    "x": x_all[i0:i1].to(self.device, non_blocking=True)
                }
                if pos_all is not None:
                    batch["channel_positions"] = pos_all[i0:i1].to(self.device, non_blocking=True)

                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        tokens = self.encoder(**batch)
                else:
                    tokens = self.encoder(**batch)

                # Mean-pool over all space-time tokens -> (B, D) in float32
                pooled = tokens.float().mean(dim=1).cpu().numpy()
                pooled_chunks.append(pooled)
                del batch, tokens

        del inputs, x_all, pos_all
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        epoch_embeddings = np.concatenate(pooled_chunks, axis=0).astype(np.float32)
        return {
            "epoch_embeddings": epoch_embeddings,
            "subject_mean": epoch_embeddings.mean(axis=0).astype(np.float32),
            "subject_median": np.median(epoch_embeddings, axis=0).astype(np.float32),
            "n_windows": n_windows,
            "embed_dim": int(epoch_embeddings.shape[1]),
        }
