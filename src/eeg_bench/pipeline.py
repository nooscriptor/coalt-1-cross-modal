"""Resume-safe streaming feature extraction pipeline for Branch A (UB) and Branch B (Classic).

Processes one subject at a time, writes compact per-subject ``.npz`` checkpoints to disk,
and releases all MNE Raw objects and GPU tensors before advancing to the next subject.
If a long Kaggle session is interrupted, re-running skips already-extracted subjects.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data import DatasetAdapter, SubjectRecord
from .features_classic import extract_classic_features
from .features_ub import UniversalBrainExtractor
from .preprocessing import clean_raw_channels, compute_window_starts


def extract_dataset_streaming(
    adapter: DatasetAdapter,
    cfg: dict[str, Any],
    out_dir: Path | str,
    run_classic: bool = True,
    run_ub: bool = True,
    ub_model_size: str | None = None,
    ub_batch_size: int | None = None,
    torch_device: str = "auto",
    max_subjects: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Stream subjects through Branch A and Branch B, saving resumable per-subject .npz files.

    Returns the path to the consolidated ``feature_bank.npz`` once all subjects finish.
    """
    out_path = Path(out_dir)
    subj_dir = out_path / "per_subject"
    subj_dir.mkdir(parents=True, exist_ok=True)

    subjects = adapter.list_subjects()
    if max_subjects is not None:
        subjects = subjects[:max_subjects]

    prep_cfg = cfg["preprocessing"]
    duration_s = float(prep_cfg["epoch_duration_s"])
    overlap_s = float(prep_cfg.get("epoch_overlap_s", 0.0))

    ub_extractor: UniversalBrainExtractor | None = None
    if run_ub:
        ub_cfg = cfg["features_ub"]
        ub_extractor = UniversalBrainExtractor(
            model_size=ub_model_size or ub_cfg["model_size"],
            device_modality=ub_cfg.get("device_modality", "eeg"),
            batch_size=ub_batch_size or int(ub_cfg.get("batch_size", 8)),
            torch_device=torch_device,
        )

    classic_feature_names: list[str] | None = None
    t_global = time.perf_counter()
    processed_count = 0
    skipped_count = 0
    failed: list[dict[str, str]] = []

    for idx, rec in enumerate(subjects, start=1):
        ckpt = subj_dir / f"{rec.subject_id}.npz"
        if ckpt.exists() and not overwrite:
            skipped_count += 1
            if classic_feature_names is None:
                with np.load(ckpt, allow_pickle=False) as d:
                    if "classic_feature_names" in d:
                        classic_feature_names = d["classic_feature_names"].tolist()
            continue

        t0 = time.perf_counter()
        try:
            with adapter.open_subject_runs(rec.subject_id) as raws:
                classic_epochs_list: list[np.ndarray] = []
                ub_epochs_list: list[np.ndarray] = []

                for raw in raws:
                    raw_clean = clean_raw_channels(raw, cfg)
                    starts = compute_window_starts(
                        raw_clean, duration_s=duration_s, overlap_s=overlap_s
                    )
                    if not starts:
                        raise ValueError(
                            f"{rec.subject_id}: recording too short for {duration_s}s windows"
                        )

                    if run_classic:
                        res_c = extract_classic_features(raw_clean, starts, cfg)
                        classic_epochs_list.append(res_c["epoch_features"])
                        if classic_feature_names is None:
                            classic_feature_names = res_c["feature_names"]

                    if run_ub and ub_extractor is not None:
                        res_u = ub_extractor.extract_subject(
                            raw_clean, starts, duration_s=duration_s
                        )
                        ub_epochs_list.append(res_u["epoch_embeddings"])

                    del raw_clean
                    gc.collect()

            payload: dict[str, Any] = {
                "subject_id": np.array(rec.subject_id),
                "label": np.int64(rec.label),
                "score": np.float32(np.nan if rec.score is None else rec.score),
            }

            if run_classic and classic_epochs_list:
                ep_c = np.concatenate(classic_epochs_list, axis=0).astype(np.float32)
                payload["classic_epochs"] = ep_c
                payload["classic_mean"] = ep_c.mean(axis=0).astype(np.float32)
                payload["classic_median"] = np.median(ep_c, axis=0).astype(np.float32)
                if classic_feature_names is not None:
                    payload["classic_feature_names"] = np.array(classic_feature_names)

            if run_ub and ub_epochs_list:
                ep_u = np.concatenate(ub_epochs_list, axis=0).astype(np.float32)
                payload["ub_epochs"] = ep_u
                payload["ub_mean"] = ep_u.mean(axis=0).astype(np.float32)
                payload["ub_median"] = np.median(ep_u, axis=0).astype(np.float32)

            # Atomic write via temporary file so interrupted writes never corrupt checkpoints
            tmp_ckpt = subj_dir / f".{rec.subject_id}.tmp.npz"
            np.savez_compressed(tmp_ckpt, **payload)
            tmp_ckpt.replace(ckpt)

            processed_count += 1
            dt = time.perf_counter() - t0
            n_win = (
                int(payload["ub_epochs"].shape[0])
                if "ub_epochs" in payload
                else int(payload["classic_epochs"].shape[0])
            )
            print(
                f"[{idx:3d}/{len(subjects)}] {rec.subject_id} (y={rec.label}, BDI={rec.score}) "
                f"-> {n_win} windows in {dt:.1f}s"
            )
        except Exception as exc:
            failed.append({"subject_id": rec.subject_id, "error": f"{type(exc).__name__}: {exc}"})
            print(
                f"[{idx:3d}/{len(subjects)}] FAILED {rec.subject_id}: {type(exc).__name__}: {exc}"
            )
        finally:
            gc.collect()

    elapsed_total = time.perf_counter() - t_global
    print(
        f"\nExtraction finished in {elapsed_total / 60:.2f} min | "
        f"processed={processed_count}, cached={skipped_count}, failed={len(failed)}"
    )
    failed_path = out_path / "failed_subjects.json"
    if failed:
        failed_path.write_text(json.dumps(failed, indent=2), encoding="utf-8")
    elif failed_path.exists():
        failed_path.unlink()

    return consolidate_feature_bank(subjects, subj_dir, out_path / "feature_bank.npz")


def consolidate_feature_bank(
    subjects: list[SubjectRecord],
    subj_dir: Path,
    bank_path: Path,
) -> Path:
    """Stack all per-subject subject-level feature vectors into one compact feature_bank.npz."""
    sub_ids: list[str] = []
    labels: list[int] = []
    scores: list[float] = []
    classic_means: list[np.ndarray] = []
    classic_medians: list[np.ndarray] = []
    ub_means: list[np.ndarray] = []
    ub_medians: list[np.ndarray] = []
    n_windows: list[int] = []
    feature_names: list[str] | None = None

    for rec in subjects:
        ckpt = subj_dir / f"{rec.subject_id}.npz"
        if not ckpt.exists():
            continue
        with np.load(ckpt, allow_pickle=False) as d:
            sub_ids.append(rec.subject_id)
            labels.append(int(d["label"]))
            scores.append(float(d["score"]))
            if "classic_mean" in d:
                classic_means.append(d["classic_mean"])
                classic_medians.append(d["classic_median"])
                if feature_names is None and "classic_feature_names" in d:
                    feature_names = d["classic_feature_names"].tolist()
            if "ub_mean" in d:
                ub_means.append(d["ub_mean"])
                ub_medians.append(d["ub_median"])
            if "ub_epochs" in d:
                n_windows.append(int(d["ub_epochs"].shape[0]))
            elif "classic_epochs" in d:
                n_windows.append(int(d["classic_epochs"].shape[0]))

    bank: dict[str, Any] = {
        "subject_ids": np.array(sub_ids),
        "labels": np.array(labels, dtype=np.int64),
        "scores": np.array(scores, dtype=np.float32),
        "n_windows": np.array(n_windows, dtype=np.int64),
    }
    if classic_means:
        bank["X_classic_mean"] = np.stack(classic_means, axis=0).astype(np.float32)
        bank["X_classic_median"] = np.stack(classic_medians, axis=0).astype(np.float32)
    if ub_means:
        bank["X_ub_mean"] = np.stack(ub_means, axis=0).astype(np.float32)
        bank["X_ub_median"] = np.stack(ub_medians, axis=0).astype(np.float32)
    if feature_names is not None:
        bank["classic_feature_names"] = np.array(feature_names)

    np.savez_compressed(bank_path, **bank)
    print(f"Saved consolidated feature bank ({len(sub_ids)} subjects) -> {bank_path}")
    return bank_path
