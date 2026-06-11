# -*- coding: utf-8 -*-
"""AUC and uncertainty estimation (numpy only; no sklearn/scipy dependency)."""
from typing import Optional, Sequence, Tuple

import numpy as np


def auc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """ROC AUC via the Mann-Whitney U statistic (tie-aware)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    rank = 1
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (rank + rank + (j - i)) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        rank += j - i + 1
        i = j + 1
    rank_sum_pos = ranks[labels == 1].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def cluster_bootstrap_auc_ci(
    scores: Sequence[float],
    labels: Sequence[int],
    clusters: Sequence[str],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[Optional[float], Optional[float]]:
    """95% CI for AUC via trajectory-level (cluster) bootstrap.

    Turn samples within a trajectory are dependent, so resampling is done
    over unique cluster ids (run_uid), not over turns.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    clusters = np.asarray(clusters)
    unique_clusters = np.unique(clusters)
    if len(unique_clusters) < 2:
        return None, None

    cluster_indices = {c: np.where(clusters == c)[0] for c in unique_clusters}
    rng = np.random.RandomState(seed)
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        idx = np.concatenate([cluster_indices[c] for c in sampled])
        value = auc(scores[idx], labels[idx])
        if value is not None:
            stats.append(value)
    if len(stats) < max(10, n_boot // 10):
        return None, None
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation (numpy only)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return None
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def sign_test_p(n_positive: int, n_total: int) -> Optional[float]:
    """One-sided sign test P(X >= n_positive | p=0.5) (exact binomial)."""
    import math

    if n_total == 0:
        return None
    p = sum(math.comb(n_total, k) for k in range(n_positive, n_total + 1))
    return float(p * (0.5**n_total))
