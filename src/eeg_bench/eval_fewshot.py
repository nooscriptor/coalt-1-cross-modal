"""Subject-wise few-shot evaluation protocol and learning-curve visualization.

Statistical & anti-leakage guarantees:
1. Outer validation splits SUBJECTS (never epochs) using RepeatedStratifiedKFold.
2. Few-shot subsampling (N = 15, 30, 50, 80) happens STRICTLY inside the training fold;
   the held-out test fold stays identical across every N and across both branches
   (paired design -> directly comparable AUROC variance and paired Nadeau-Bengio test).
3. Nested inner CV via ``GridSearchCV(Pipeline([StandardScaler, LogisticRegression]))``
   refits ``StandardScaler`` inside every inner fold, preventing both test leakage AND
   inner hyperparameter-selection leakage in the high-dimensional p >> N regime.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _stratified_subsample(
    train_idx: np.ndarray,
    y_train: np.ndarray,
    n_shot: int,
    seed: int,
) -> np.ndarray:
    """Draw a stratified few-shot subset of size ``n_shot`` strictly from ``train_idx``."""
    if n_shot >= len(train_idx):
        return train_idx.copy()

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_shot, random_state=seed)
    sub_pos, _ = next(splitter.split(np.zeros((len(train_idx), 1)), y_train))
    return train_idx[sub_pos]


def _fit_and_score_branch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    c_grid: list[float],
    inner_cv_splits: int,
    seed: int,
) -> dict[str, float]:
    """Fit nested-CV L2 linear probe strictly on training subjects and score test subjects."""
    class_counts = np.bincount(y_train)
    min_class = int(class_counts[class_counts > 0].min())
    n_inner = max(2, min(inner_cv_splits, min_class))

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(solver="lbfgs", max_iter=2000, random_state=seed)),
        ]
    )
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    # sklearn >= 1.10 deprecates C in favor of alpha = 1 / C
    uses_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    if uses_alpha:
        param_grid = {"clf__alpha": [1.0 / c for c in c_grid]}
    else:
        param_grid = {"clf__C": c_grid}

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="roc_auc",
        refit=True,
        n_jobs=1,
    )
    search.fit(X_train, y_train)

    y_prob = search.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    best_c = (
        1.0 / float(search.best_params_["clf__alpha"])
        if uses_alpha
        else float(search.best_params_["clf__C"])
    )

    return {
        "auroc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "bal_acc": float(balanced_accuracy_score(y_test, y_pred)),
        "best_c": best_c,
    }


def nadeau_bengio_paired_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    test_fraction: float,
) -> tuple[float, float]:
    """Corrected resampled paired t-test (Nadeau & Bengio, 2003) for repeated K-fold CV.

    Standard paired t-tests overestimate significance across overlapping CV folds;
    scaling the variance by ``(1/k + n_test/n_train)`` corrects for fold correlation.
    """
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    k = len(diff)
    if k < 2:
        return np.nan, np.nan
    mean_d = float(np.mean(diff))
    var_d = float(np.var(diff, ddof=1))
    if var_d <= 0.0:
        return 0.0, 1.0
    corr_var = (1.0 / k + test_fraction / (1.0 - test_fraction)) * var_d
    t_stat = mean_d / np.sqrt(corr_var)
    p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df=k - 1))
    return float(t_stat), p_val


def evaluate_fewshot_benchmark(
    feature_matrices: dict[str, np.ndarray],
    labels: np.ndarray,
    subject_ids: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired subject-wise few-shot benchmark across all provided feature branches.

    Args:
        feature_matrices: Mapping ``branch_name -> X`` of shape ``(n_subjects, n_features)``.
        labels: Binary target array of shape ``(n_subjects,)``.
        subject_ids: Unique subject IDs of shape ``(n_subjects,)``.
        cfg: Loaded experiment config dict (uses ``cfg["evaluation"]``).

    Returns:
        ``(raw_results_df, summary_df)``
    """
    eval_cfg = cfg["evaluation"]
    n_shots: list[int] = [int(n) for n in eval_cfg["n_shots"]]
    n_splits = int(eval_cfg["n_splits"])
    n_repeats = int(eval_cfg["n_repeats"])
    inner_cv_splits = int(eval_cfg.get("inner_cv_splits", 3))
    base_seed = int(eval_cfg["random_seed"])
    c_grid = [float(c) for c in eval_cfg["logreg_c_grid"]]

    y = np.asarray(labels, dtype=np.int64)
    sids = np.asarray(subject_ids)
    n_subjects = len(y)
    if len(set(sids.tolist())) != n_subjects:
        raise ValueError("subject_ids must contain one unique entry per subject.")

    for name, X in feature_matrices.items():
        if X.shape[0] != n_subjects:
            raise ValueError(f"Branch '{name}' has {X.shape[0]} rows, expected {n_subjects}.")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"Branch '{name}' contains NaN or Inf values.")

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=base_seed)

    records: list[dict[str, Any]] = []
    for split_id, (train_idx, test_idx) in enumerate(rskf.split(np.zeros((n_subjects, 1)), y)):
        repeat_idx = split_id // n_splits
        fold_idx = split_id % n_splits

        # Hard runtime anti-leakage assertion
        train_sids = set(sids[train_idx].tolist())
        test_sids = set(sids[test_idx].tolist())
        assert train_sids.isdisjoint(test_sids), "Subject leakage detected between train and test!"

        y_train_full = y[train_idx]
        y_test = y[test_idx]

        for n_shot in n_shots:
            if n_shot > len(train_idx):
                continue
            sub_seed = base_seed + split_id * 1009 + n_shot
            sub_train_idx = _stratified_subsample(train_idx, y_train_full, n_shot, seed=sub_seed)

            # Secondary assertion on few-shot subsample
            assert set(sids[sub_train_idx].tolist()).isdisjoint(test_sids)
            y_sub_train = y[sub_train_idx]

            for branch_name, X in feature_matrices.items():
                metrics = _fit_and_score_branch(
                    X_train=X[sub_train_idx],
                    y_train=y_sub_train,
                    X_test=X[test_idx],
                    y_test=y_test,
                    c_grid=c_grid,
                    inner_cv_splits=inner_cv_splits,
                    seed=sub_seed,
                )
                records.append(
                    {
                        "branch": branch_name,
                        "n_shot": n_shot,
                        "split_id": split_id,
                        "repeat": repeat_idx,
                        "fold": fold_idx,
                        "n_train": int(len(sub_train_idx)),
                        "n_test": int(len(test_idx)),
                        **metrics,
                    }
                )

    raw_df = pd.DataFrame(records)
    summary_df = (
        raw_df.groupby(["branch", "n_shot"], as_index=False)
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            bal_acc_mean=("bal_acc", "mean"),
            bal_acc_std=("bal_acc", "std"),
            n_evals=("auroc", "count"),
        )
        .sort_values(["n_shot", "branch"])
        .reset_index(drop=True)
    )
    return raw_df, summary_df


def compute_paired_comparison(
    raw_df: pd.DataFrame,
    branch_a: str,
    branch_b: str,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Compute paired delta AUROC (branch_a - branch_b), win rate, and Nadeau-Bengio p-value."""
    rows: list[dict[str, Any]] = []
    test_fraction = 1.0 / float(n_splits)

    for n_shot, grp in raw_df.groupby("n_shot"):
        piv = grp.pivot(index="split_id", columns="branch", values="auroc")
        if branch_a not in piv.columns or branch_b not in piv.columns:
            continue
        a = piv[branch_a].to_numpy()
        b = piv[branch_b].to_numpy()
        diff = a - b
        t_stat, p_val = nadeau_bengio_paired_ttest(a, b, test_fraction=test_fraction)
        rows.append(
            {
                "n_shot": int(n_shot),
                f"{branch_a}_auroc": float(np.mean(a)),
                f"{branch_b}_auroc": float(np.mean(b)),
                "delta_mean": float(np.mean(diff)),
                "delta_std": float(np.std(diff, ddof=1)),
                "win_rate_a": float(np.mean(diff > 0)),
                "nb_t_stat": t_stat,
                "nb_p_value": p_val,
            }
        )
    return pd.DataFrame(rows).sort_values("n_shot").reset_index(drop=True)


def plot_learning_curve(
    summary_df: pd.DataFrame,
    out_path: Path | str,
    title: str = "Few-Shot Clinical HD-EEG Benchmark (OpenNeuro ds003478, N=121)",
) -> Path:
    """Plot publication-ready AUROC vs N subjects learning curve (mean +- 1 SD)."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=200)
    palette = {
        "universal_brain": ("#1f5aa6", "o", "Universal Brain Base (Frozen Linear Probe)", (0, 10)),
        "classic_psd": ("#c94c24", "s", "Classical Welch Log-Relative PSD (5 bands)", (0, -16)),
    }

    for branch, grp in summary_df.groupby("branch"):
        grp = grp.sort_values("n_shot")
        color, marker, label, offset = palette.get(
            str(branch), ("#333333", "^", str(branch), (0, 8))
        )
        x = grp["n_shot"].to_numpy()
        y_mean = grp["auroc_mean"].to_numpy()
        y_std = grp["auroc_std"].to_numpy()

        ax.plot(x, y_mean, marker=marker, linewidth=2.3, markersize=7.5, color=color, label=label)
        ax.fill_between(x, y_mean - y_std, y_mean + y_std, color=color, alpha=0.15)

        for xi, yi in zip(x, y_mean, strict=True):
            ax.annotate(
                f"{yi:.3f}",
                (xi, yi),
                textcoords="offset points",
                xytext=offset,
                ha="center",
                fontsize=9.0,
                color=color,
                fontweight="bold",
            )

    ax.axhline(0.50, color="#777777", linestyle="--", linewidth=1.1, label="Chance (AUROC = 0.50)")
    ax.set_xlabel("Training Subjects (N, stratified few-shot subset)", fontsize=11)
    ax.set_ylabel("Held-Out Subject AUROC (mean ± 1 SD)", fontsize=11)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xticks(sorted(summary_df["n_shot"].unique().tolist()))
    ax.set_ylim(0.40, 0.95)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="lower right", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_file
