# -*- coding: utf-8 -*-
"""Onset detection and lead-time computation for Exp2 (pure numpy).

Question: does the occupancy-drift score rise several turns BEFORE the
per-turn KL blows up within a trajectory?
"""
from typing import List, Optional, Sequence

import numpy as np

from trinity.diagnostics.metrics import spearman


def onset(series: Sequence[float], threshold: float, persist: int = 2) -> Optional[int]:
    """First index where the series exceeds threshold for `persist` consecutive steps.

    NaN values never count as exceedances. Returns None if no onset.
    """
    values = np.asarray(series, dtype=np.float64)
    above = np.isfinite(values) & (values > threshold)
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run >= persist:
            return i - persist + 1
    return None


def lead_time(
    drift_series: Sequence[float],
    kl_series: Sequence[float],
    drift_threshold: float,
    kl_threshold: float,
    persist: int = 2,
) -> Optional[int]:
    """lead = onset(kl) - onset(drift); positive means drift rises first.

    Returns None unless BOTH series have an onset.
    """
    d_on = onset(drift_series, drift_threshold, persist)
    k_on = onset(kl_series, kl_threshold, persist)
    if d_on is None or k_on is None:
        return None
    return k_on - d_on


def lagged_spearman(
    drift_series: Sequence[float],
    kl_series: Sequence[float],
    max_lag: int = 5,
) -> List[Optional[float]]:
    """Spearman corr of (drift_t, kl_{t+lag}) for lag in [-max_lag, max_lag].

    Positive correlation at positive lags = drift leads KL.
    """
    d = np.asarray(drift_series, dtype=np.float64)
    k = np.asarray(kl_series, dtype=np.float64)
    out: List[Optional[float]] = []
    n = min(len(d), len(k))
    for lag in range(-max_lag, max_lag + 1):
        if abs(lag) >= n:
            out.append(None)
            continue
        if lag >= 0:
            x, y = d[: n - lag], k[lag:n]
        else:
            x, y = d[-lag:n], k[: n + lag]
        out.append(spearman(x, y) if len(x) >= 3 else None)
    return out
