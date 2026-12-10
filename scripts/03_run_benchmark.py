#!/usr/bin/env python3
"""End-to-end CLI runner for streaming feature extraction + subject-wise few-shot benchmark.

Works identically on macOS (local smoke tests) and Kaggle (full 121-subject T4 GPU run).
Supports automatic per-subject checkpointing/resume in ``<out-dir>/per_subject/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from eeg_bench.data import OpenNeuroDS003478Adapter
from eeg_bench.eval_fewshot import (
    compute_paired_comparison,
    evaluate_fewshot_benchmark,
    plot_learning_curve,
)
from eeg_bench.pipeline import extract_dataset_streaming


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run streaming EEG feature extraction and few-shot benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ds003478.yaml"),
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/ds003478"),
        help="Output directory for checkpoints, feature_bank.npz, CSVs, and plots.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/ds003478"),
        help="Cache directory for lightweight BIDS metadata (participants.tsv).",
    )
    parser.add_argument(
        "--tmp-root",
        type=Path,
        default=None,
        help="Temporary directory for streaming one subject at a time (e.g. /kaggle/tmp).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional local BIDS folder (e.g. data/inspect/ds003478) for offline smoke tests.",
    )
    parser.add_argument(
        "--ub-size",
        default=None,
        choices=["xtiny", "tiny", "small", "base"],
        help="Override Universal Brain model size from config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override Universal Brain inference batch size (windows per GPU batch).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch compute device: auto, cuda, mps, cpu.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional cap on number of subjects (for quick smoke tests).",
    )
    parser.add_argument(
        "--agg",
        default="mean",
        choices=["mean", "median"],
        help="Subject-level epoch aggregation rule for evaluation (default: mean).",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip extraction and run evaluation directly on existing feature_bank.npz.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Run extraction only (useful for 1-subject smoke tests).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract subjects even if per-subject .npz checkpoint already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bank_path = args.out_dir / "feature_bank.npz"
    if not args.skip_extraction:
        adapter = OpenNeuroDS003478Adapter(
            cfg=cfg,
            cache_dir=args.cache_dir,
            tmp_root=args.tmp_root,
            local_dir=args.local_dir,
        )
        bank_path = extract_dataset_streaming(
            adapter=adapter,
            cfg=cfg,
            out_dir=args.out_dir,
            run_classic=True,
            run_ub=True,
            ub_model_size=args.ub_size,
            ub_batch_size=args.batch_size,
            torch_device=args.device,
            max_subjects=args.max_subjects,
            overwrite=args.overwrite,
        )

    if args.skip_eval:
        print("Skipping few-shot evaluation (--skip-eval).")
        return

    if not bank_path.exists():
        raise FileNotFoundError(f"Feature bank not found at {bank_path}")

    print("\n" + "=" * 72)
    print(f"SUBJECT-WISE FEW-SHOT EVALUATION (aggregation={args.agg})")
    print("=" * 72)

    with np.load(bank_path, allow_pickle=False) as bank:
        subject_ids = bank["subject_ids"]
        labels = bank["labels"]
        X_ub = bank[f"X_ub_{args.agg}"]
        X_classic = bank[f"X_classic_{args.agg}"]

    print(
        f"Loaded {len(subject_ids)} subjects "
        f"(pos={int((labels == 1).sum())}, neg={int((labels == 0).sum())}) | "
        f"UB shape={X_ub.shape}, Classic shape={X_classic.shape}"
    )

    raw_df, summary_df = evaluate_fewshot_benchmark(
        feature_matrices={"universal_brain": X_ub, "classic_psd": X_classic},
        labels=labels,
        subject_ids=subject_ids,
        cfg=cfg,
    )

    n_splits = int(cfg["evaluation"]["n_splits"])
    paired_df = compute_paired_comparison(
        raw_df, branch_a="universal_brain", branch_b="classic_psd", n_splits=n_splits
    )

    raw_df.to_csv(args.out_dir / "fewshot_splits.csv", index=False)
    summary_df.to_csv(args.out_dir / "fewshot_summary.csv", index=False)
    paired_df.to_csv(args.out_dir / "fewshot_paired_comparison.csv", index=False)

    print("\nSummary (AUROC / PR-AUC / Balanced Accuracy):")
    print(summary_df.to_string(index=False))

    print("\nPaired Comparison (Universal Brain minus Classical PSD, Nadeau-Bengio t-test):")
    print(paired_df.to_string(index=False))

    fig_path = plot_learning_curve(summary_df, args.out_dir / "learning_curve_auroc.png")
    print(f"\nSaved learning curve -> {fig_path}")


if __name__ == "__main__":
    main()
