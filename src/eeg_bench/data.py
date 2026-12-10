"""Dataset adapter interface and streaming OpenNeuro ds003478 loader.

Architectural design:
- Everything downstream (preprocessing, feature extraction, evaluation) consumes only
  ``SubjectRecord`` and ``mne.io.BaseRaw`` via ``DatasetAdapter``.
- To run the exact same benchmark on a private clinical cohort (e.g. Mondino HD-EEG
  Atogepant study), implement a new ``DatasetAdapter`` subclass without touching any
  other module.
- Streaming guarantee: ``OpenNeuroDS003478Adapter`` downloads one subject's ``.set``/``.fdt``
  into a temporary directory, loads it into RAM, and immediately deletes the temporary files
  on context exit so disk usage stays bounded (<200 MB) and RAM never accumulates.
"""

from __future__ import annotations

import gc
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import boto3
import mne
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config


@dataclass(frozen=True)
class SubjectRecord:
    """Dataset-agnostic clinical subject metadata for binary classification."""

    subject_id: str
    label: int  # 0 = negative / control, 1 = positive / target clinical class
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Abstract interface for streaming subject-level EEG recordings."""

    @abstractmethod
    def list_subjects(self) -> list[SubjectRecord]:
        """Return all valid labeled subjects in deterministic sorted order."""

    @abstractmethod
    @contextmanager
    def open_subject_runs(self, subject_id: str) -> Iterator[list[mne.io.BaseRaw]]:
        """Yield loaded MNE Raw run(s) for one subject and release disk/RAM on exit."""


class OpenNeuroDS003478Adapter(DatasetAdapter):
    """Streaming BIDS adapter for OpenNeuro ds003478 (Cavanagh Depression Rest HD-EEG)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        cache_dir: Path | str = "data/cache/ds003478",
        tmp_root: Path | str | None = None,
        local_dir: Path | str | None = None,
    ) -> None:
        ds_cfg = cfg["dataset"]
        self.bucket: str = ds_cfg["s3_bucket"]
        self.prefix: str = ds_cfg["s3_prefix"]
        self.target_col: str = ds_cfg["target_column"]
        self.pos_thresh: float = float(ds_cfg["positive_threshold"])
        neg_max = ds_cfg.get("negative_max_threshold")
        self.neg_max_thresh: float | None = float(neg_max) if neg_max is not None else None
        self.exclude_subjects: set[str] = set(ds_cfg.get("exclude_subjects", []))
        self.run_selection: str = ds_cfg.get("run_selection", "run-01")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_root = Path(tmp_root) if tmp_root is not None else None
        if self.tmp_root is not None:
            self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self._s3_client = None

    @property
    def s3(self):
        if self._s3_client is None:
            self._s3_client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        return self._s3_client

    def _ensure_participants_tsv(self) -> Path:
        if self.local_dir is not None:
            local_tsv = self.local_dir / "participants.tsv"
            if local_tsv.exists():
                return local_tsv

        cached_tsv = self.cache_dir / "participants.tsv"
        if not cached_tsv.exists():
            key = f"{self.prefix}/participants.tsv"
            self.s3.download_file(self.bucket, key, str(cached_tsv))
        return cached_tsv

    def list_subjects(self) -> list[SubjectRecord]:
        tsv_path = self._ensure_participants_tsv()
        df = pd.read_csv(tsv_path, sep="\t", na_values=["n/a", "N/A", "NA", ""])

        records: list[SubjectRecord] = []
        for _, row in df.iterrows():
            sub_id = str(row["participant_id"]).strip()
            if sub_id in self.exclude_subjects:
                continue
            val = row[self.target_col]
            if pd.isna(val):
                continue
            score = float(val)
            if score >= self.pos_thresh:
                label = 1
            elif self.neg_max_thresh is None or score <= self.neg_max_thresh:
                label = 0
            else:
                # Exclude ambiguous borderline subjects if negative_max_threshold is set
                continue

            meta = {
                "sex": None if pd.isna(row.get("sex")) else float(row["sex"]),
                "age": None if pd.isna(row.get("age")) else float(row["age"]),
            }
            records.append(
                SubjectRecord(subject_id=sub_id, label=label, score=score, metadata=meta)
            )

        return sorted(records, key=lambda r: r.subject_id)

    def _matches_run_selection(self, rel_path: str) -> bool:
        if self.run_selection == "all":
            return True
        return self.run_selection in rel_path

    def _download_subject_files(self, subject_id: str, dest_dir: Path) -> list[Path]:
        """Download only selected .set/.fdt files for one subject into dest_dir."""
        prefix = f"{self.prefix}/{subject_id}/eeg/"
        paginator = self.s3.get_paginator("list_objects_v2")
        set_paths: list[Path] = []

        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith((".set", ".fdt")):
                    continue
                if not self._matches_run_selection(key):
                    continue
                fname = Path(key).name
                local_file = dest_dir / fname
                self.s3.download_file(self.bucket, key, str(local_file))
                if local_file.suffix == ".set":
                    set_paths.append(local_file)

        return sorted(set_paths)

    @contextmanager
    def open_subject_runs(self, subject_id: str) -> Iterator[list[mne.io.BaseRaw]]:
        raws: list[mne.io.BaseRaw] = []
        if self.local_dir is not None and (self.local_dir / subject_id / "eeg").exists():
            eeg_dir = self.local_dir / subject_id / "eeg"
            set_paths = sorted(
                p for p in eeg_dir.glob("*.set") if self._matches_run_selection(p.name)
            )
            try:
                for sp in set_paths:
                    raws.append(mne.io.read_raw_eeglab(str(sp), preload=True, verbose="ERROR"))
                yield raws
            finally:
                raws.clear()
                gc.collect()
            return

        tmp_parent = str(self.tmp_root) if self.tmp_root is not None else None
        with tempfile.TemporaryDirectory(prefix=f"{subject_id}_", dir=tmp_parent) as tmpdir:
            set_paths = self._download_subject_files(subject_id, Path(tmpdir))
            if not set_paths:
                raise FileNotFoundError(
                    f"No .set files matching '{self.run_selection}' found on S3 for {subject_id}"
                )
            try:
                for sp in set_paths:
                    raws.append(mne.io.read_raw_eeglab(str(sp), preload=True, verbose="ERROR"))
                yield raws
            finally:
                raws.clear()
                gc.collect()
