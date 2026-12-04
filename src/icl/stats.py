"""Small statistics helpers shared by the analysis scripts."""

from __future__ import annotations

import numpy as np

# 97.5% quantiles of Student's t (two-sided 95% intervals), df 1..30.
T975 = dict(
    enumerate(
        [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042],
        start=1,
    )
)  # fmt: skip


def t975(df: int) -> float:
    if df < 1:
        raise ValueError("need at least 2 values for a t-interval")
    return T975.get(df, 1.96)


def mean_ci(values) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval (0 for a single value)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(t975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
