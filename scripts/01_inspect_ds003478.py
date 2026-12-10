#!/usr/bin/env python3
"""Step 1 & 2: Download minimal metadata + sub-001 from OpenNeuro ds003478 and inspect.

Downloads ONLY:
  - dataset_description.json
  - participants.tsv (+ participants.json if present)
  - all files under sub-001/ (.set, .fdt, *_eeg.json, *_channels.tsv, *_events.tsv)

Uses boto3 with UNSIGNED S3 access (no AWS account or awscli binary required),
so it runs identically on macOS and Kaggle.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import boto3
import mne
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

BUCKET = "openneuro.org"
DATASET_PREFIX = "ds003478"
DEFAULT_OUT_DIR = Path("data/inspect/ds003478")


def get_s3_client():
    """Return an anonymous (unsigned) S3 client for public OpenNeuro buckets."""
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def list_s3_subject_ids(s3_client) -> list[str]:
    """List top-level sub-* directories on S3 without downloading any data."""
    paginator = s3_client.get_paginator("list_objects_v2")
    subjects: list[str] = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{DATASET_PREFIX}/", Delimiter="/"):
        for cp in page.get("CommonPrefixes", []):
            name = cp["Prefix"].rstrip("/").split("/")[-1]
            if name.startswith("sub-"):
                subjects.append(name)
    return sorted(subjects)


def download_s3_key(s3_client, key: str, local_path: Path) -> bool:
    """Download a single S3 object unless it already exists locally with the exact size."""
    try:
        head = s3_client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in {"404", "NoSuchKey"}:
            return False
        raise

    expected_size = int(head["ContentLength"])
    local_path.parent.mkdir(parents=True, exist_ok=True)

    if local_path.exists() and local_path.stat().st_size == expected_size:
        print(f"  [cached]   {key} ({expected_size / 1e6:.2f} MB)")
        return True

    print(f"  [download] {key} ({expected_size / 1e6:.2f} MB) -> {local_path}")
    s3_client.download_file(BUCKET, key, str(local_path))
    return True


def download_s3_prefix(s3_client, sub_prefix: str, out_dir: Path) -> list[Path]:
    """Download every object under a given dataset sub-prefix (e.g. 'sub-001/')."""
    full_prefix = f"{DATASET_PREFIX}/{sub_prefix}"
    paginator = s3_client.get_paginator("list_objects_v2")
    downloaded: list[Path] = []

    for page in paginator.paginate(Bucket=BUCKET, Prefix=full_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(f"{DATASET_PREFIX}/") :]
            if not rel or rel.endswith("/"):
                continue
            local_path = out_dir / rel
            if download_s3_key(s3_client, key, local_path):
                downloaded.append(local_path)

    return sorted(downloaded)


def inspect_participants(out_dir: Path, s3_subjects: list[str]) -> None:
    """Inspect participants.tsv, participants.json, BDI distribution, and S3 alignment."""
    print("\n" + "=" * 72)
    print("1. PARTICIPANTS & TARGET INSPECTION")
    print("=" * 72)

    tsv_path = out_dir / "participants.tsv"
    json_path = out_dir / "participants.json"

    if not tsv_path.exists():
        print("ERROR: participants.tsv not found.")
        return

    df = pd.read_csv(tsv_path, sep="\t", na_values=["n/a", "N/A", "NA", ""])
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values & dtypes:")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "missing": df.isna().sum(),
            "n_unique": df.nunique(dropna=True),
        }
    )
    print(summary.to_string())

    if json_path.exists():
        print("\nparticipants.json metadata:")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        for col, info in meta.items():
            desc = info.get("Description", info) if isinstance(info, dict) else info
            print(f"  - {col}: {desc}")

    # Check alignment between participants.tsv and S3 sub-* folders
    if "participant_id" in df.columns:
        tsv_ids = set(df["participant_id"].dropna().astype(str))
        s3_ids = set(s3_subjects)
        print(f"\nS3 sub-* folders: {len(s3_ids)} | participants.tsv IDs: {len(tsv_ids)}")
        only_tsv = sorted(tsv_ids - s3_ids)
        only_s3 = sorted(s3_ids - tsv_ids)
        if only_tsv:
            print(
                f"  WARNING: in participants.tsv but NOT on S3 ({len(only_tsv)}): {only_tsv[:10]}"
            )
        if only_s3:
            print(f"  WARNING: on S3 but NOT in participants.tsv ({len(only_s3)}): {only_s3[:10]}")

    # Inspect BDI / clinical / demographic candidate columns
    candidates = [
        c
        for c in df.columns
        if any(tok in c.lower() for tok in ("bdi", "dep", "group", "diag", "ctl", "sex", "age"))
    ]
    print(f"\nCandidate clinical/demographic columns: {candidates}")
    for col in candidates:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            valid = s.dropna()
            print(f"\n[{col}] numeric (valid={len(valid)}, missing={s.isna().sum()}):")
            print(
                f"  min={valid.min():.2f}, q25={valid.quantile(0.25):.2f}, "
                f"median={valid.median():.2f}, q75={valid.quantile(0.75):.2f}, "
                f"max={valid.max():.2f}"
            )
            if "bdi" in col.lower():
                n_ge_13 = int((valid >= 13).sum())
                n_lt_13 = int((valid < 13).sum())
                n_le_7 = int((valid <= 7).sum())
                n_mid = int(((valid > 7) & (valid < 13)).sum())
                print(
                    f"  Threshold check -> BDI >= 13: {n_ge_13} | BDI < 13: {n_lt_13} "
                    f"(of which BDI <= 7: {n_le_7}, 7 < BDI < 13: {n_mid})"
                )
        else:
            print(f"\n[{col}] categorical:")
            print(s.value_counts(dropna=False).to_string())

    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))


def inspect_subject(out_dir: Path, subject_id: str) -> None:
    """Inspect all BIDS sidecars and EEG .set recordings for a single subject."""
    print("\n" + "=" * 72)
    print(f"2. SUBJECT INSPECTION ({subject_id})")
    print("=" * 72)

    sub_dir = out_dir / subject_id
    if not sub_dir.exists():
        print(f"ERROR: {sub_dir} not found.")
        return

    all_files = sorted(p for p in sub_dir.rglob("*") if p.is_file())
    print(f"Files under {subject_id}/ ({len(all_files)} total):")
    for p in all_files:
        print(f"  - {p.relative_to(out_dir)} ({p.stat().st_size / 1e6:.2f} MB)")

    # Sidecar *_eeg.json
    for jf in sorted(sub_dir.rglob("*_eeg.json")):
        print(f"\nSidecar JSON: {jf.relative_to(out_dir)}")
        data = json.loads(jf.read_text(encoding="utf-8"))
        for k in (
            "TaskName",
            "SamplingFrequency",
            "PowerLineFrequency",
            "EEGReference",
            "RecordingDuration",
            "EEGChannelCount",
            "EOGChannelCount",
            "ECGChannelCount",
            "MiscChannelCount",
            "SoftwareFilters",
            "HardwareFilters",
        ):
            if k in data:
                print(f"  {k}: {data[k]}")

    # Sidecar *_channels.tsv
    for cf in sorted(sub_dir.rglob("*_channels.tsv")):
        print(f"\nChannels TSV: {cf.relative_to(out_dir)}")
        cdf = pd.read_csv(cf, sep="\t")
        print(f"  Rows: {len(cdf)}, Columns: {list(cdf.columns)}")
        if "type" in cdf.columns:
            print(f"  Types: {cdf['type'].value_counts(dropna=False).to_dict()}")
        if "status" in cdf.columns:
            print(f"  Status: {cdf['status'].value_counts(dropna=False).to_dict()}")

    # Sidecar *_events.tsv
    for ef in sorted(sub_dir.rglob("*_events.tsv")):
        print(f"\nEvents TSV: {ef.relative_to(out_dir)}")
        edf = pd.read_csv(ef, sep="\t")
        print(f"  Rows: {len(edf)}, Columns: {list(edf.columns)}")
        for col in ("trial_type", "value", "event_type"):
            if col in edf.columns:
                print(f"  {col} counts: {edf[col].value_counts(dropna=False).head(15).to_dict()}")

    # EEGLAB .set files via MNE
    set_files = sorted(sub_dir.rglob("*.set"))
    if not set_files:
        print("\nWARNING: No .set files found!")
        return

    montage_1005 = set(mne.channels.make_standard_montage("standard_1005").ch_names)
    montage_1005_lower = {ch.lower() for ch in montage_1005}

    for sf in set_files:
        print(f"\nMNE Raw Inspection: {sf.relative_to(out_dir)}")
        # preload=False reads header/metadata without loading the entire matrix into RAM
        raw = mne.io.read_raw_eeglab(str(sf), preload=False, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        n_times = int(raw.n_times)
        duration_s = n_times / sfreq
        ch_names = list(raw.ch_names)
        ch_types = Counter(raw.get_channel_types())

        est_mb_f64 = (len(ch_names) * n_times * 8) / 1e6
        est_mb_f32 = (len(ch_names) * n_times * 4) / 1e6

        print(f"  Sampling frequency : {sfreq} Hz")
        print(
            f"  Duration           : {duration_s:.1f} s ({duration_s / 60:.2f} min), "
            f"{n_times} samples"
        )
        print(f"  Channels ({len(ch_names)})      : types={dict(ch_types)}")
        print(
            f"  Estimated RAM      : {est_mb_f64:.1f} MB (float64) / {est_mb_f32:.1f} MB (float32)"
        )
        print(f"  Annotations        : {len(raw.annotations)} total")
        if len(raw.annotations) > 0:
            ann_counts = Counter(raw.annotations.description)
            print(f"    Top descriptions : {ann_counts.most_common(12)}")

        # Check montage matching (exact and case-insensitive)
        exact_match = [ch for ch in ch_names if ch in montage_1005]
        ci_only = [
            ch for ch in ch_names if ch not in montage_1005 and ch.lower() in montage_1005_lower
        ]
        unmatched = [ch for ch in ch_names if ch.lower() not in montage_1005_lower]

        print(f"  Channel names      : {ch_names}")
        print(
            f"  standard_1005 match: {len(exact_match)} exact, "
            f"{len(ci_only)} case-mismatch ({ci_only}), "
            f"{len(unmatched)} unmatched ({unmatched})"
        )

        # Check whether channel 3D coordinates are already embedded in .set
        has_dig = raw.info.get("dig") is not None and len(raw.info["dig"]) > 0
        print(f"  Embedded montage/dig points: {has_dig}")

        del raw
        gc.collect()


def audit_all_runs(s3_client, participants_tsv: Path | None = None) -> None:
    """List all .set/.fdt keys across ds003478 on S3 (0 MB downloaded) and report run coverage."""
    print("\n" + "=" * 72)
    print("S3 RUN AUDIT (0 MB DOWNLOADED)")
    print("=" * 72)

    paginator = s3_client.get_paginator("list_objects_v2")
    per_sub_sets: dict[str, list[str]] = {}
    run1_bytes = 0
    total_bytes = 0

    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{DATASET_PREFIX}/sub-"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            size = int(obj["Size"])
            rel = key[len(f"{DATASET_PREFIX}/") :]
            parts = rel.split("/")
            sub_id = parts[0]
            if not sub_id.startswith("sub-"):
                continue
            total_bytes += size
            if "run-01" in rel or ("run-" not in rel and rel.endswith((".set", ".fdt"))):
                run1_bytes += size
            if rel.endswith(".set"):
                per_sub_sets.setdefault(sub_id, []).append(rel)

    run_counts = Counter(len(v) for v in per_sub_sets.values())
    run_labels = Counter()
    for paths in per_sub_sets.values():
        for p in paths:
            fname = Path(p).name
            # Extract task/run pattern after subject prefix
            suffix = fname.split("_", 1)[1] if "_" in fname else fname
            run_labels[suffix] += 1

    print(f"Subjects with >=1 .set file : {len(per_sub_sets)}")
    print(f"Distribution of .set/subject: {dict(sorted(run_counts.items()))}")
    print(f"Recording filename patterns : {dict(run_labels.most_common())}")
    print(f"Total dataset size (all)    : {total_bytes / 1e9:.2f} GB")
    print(f"Estimated run-01 size       : {run1_bytes / 1e9:.2f} GB")

    missing_run1 = sorted(
        s for s, paths in per_sub_sets.items() if not any("run-01" in p for p in paths)
    )
    if missing_run1:
        print(f"Subjects WITHOUT run-01 ({len(missing_run1)}): {missing_run1[:15]}")

    if participants_tsv and participants_tsv.exists():
        df = pd.read_csv(participants_tsv, sep="\t", na_values=["n/a", "N/A", "NA", ""])
        valid = df.dropna(subset=["BDI"])
        valid_ids = set(valid["participant_id"].astype(str))
        valid_with_run1 = sum(
            1 for s in valid_ids if any("run-01" in p for p in per_sub_sets.get(s, []))
        )
        valid_with_run2 = sum(
            1 for s in valid_ids if any("run-02" in p for p in per_sub_sets.get(s, []))
        )
        valid_no_set = sorted(s for s in valid_ids if s not in per_sub_sets)
        print(
            f"\nValid BDI subjects ({len(valid_ids)}): "
            f"with run-01 = {valid_with_run1}, with run-02 = {valid_with_run2}, "
            f"with NO .set = {len(valid_no_set)} {valid_no_set}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download & inspect participants.tsv and one subject from OpenNeuro ds003478."
    )
    parser.add_argument(
        "--subject",
        default="sub-001",
        help="Subject ID to download and inspect (default: sub-001).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Local cache directory for inspection files (default: data/inspect/ds003478).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Inspect already-downloaded files in --out-dir without touching S3.",
    )
    parser.add_argument(
        "--audit-runs",
        action="store_true",
        help="Only list all S3 .set keys across all subjects (0 MB downloaded) and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_runs:
        s3 = get_s3_client()
        audit_all_runs(s3, participants_tsv=out_dir / "participants.tsv")
        return

    s3_subjects: list[str] = []
    if not args.skip_download:
        print(f"Connecting to s3://{BUCKET}/{DATASET_PREFIX} (unsigned)...")
        s3 = get_s3_client()
        s3_subjects = list_s3_subject_ids(s3)
        print(f"Found {len(s3_subjects)} sub-* folders on S3.")

        print("\nDownloading BIDS root metadata...")
        for fname in ("dataset_description.json", "participants.tsv", "participants.json"):
            download_s3_key(s3, f"{DATASET_PREFIX}/{fname}", out_dir / fname)

        print(f"\nDownloading {args.subject}/...")
        download_s3_prefix(s3, f"{args.subject}/", out_dir)
    else:
        print(f"Skipping S3 download; inspecting local cache at {out_dir}")

    inspect_participants(out_dir, s3_subjects)
    inspect_subject(out_dir, args.subject)


if __name__ == "__main__":
    main()
