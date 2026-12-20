"""Statistical assumption tests for normality and homogeneity of variance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class NormalityResult:
    """Result of automated normality diagnostics."""

    test_name: str
    statistic: float | None
    p_value: float | None
    is_normal: bool
    n: int
    note: str = ""


@dataclass(frozen=True)
class VarianceHomogeneityResult:
    """Result of variance homogeneity diagnostics."""

    test_name: str
    statistic: float
    p_value: float
    equal_variance: bool


def check_normality(
    values: np.ndarray,
    alpha: float = 0.05,
    small_n_threshold: int = 8,
    large_n_threshold: int = 500,
) -> NormalityResult:
    """Select and run Shapiro-Wilk (8 <= n < 500) or D'Agostino-Pearson (n >= 500)."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)

    if n < 2:
        raise ValueError(f"At least 2 observations required for normality check; got {n}.")

    if n < small_n_threshold:
        return NormalityResult(
            test_name="insufficient_n",
            statistic=None,
            p_value=None,
            is_normal=False,
            n=n,
            note=f"Sample size n={n} < {small_n_threshold}; defaulting to non-parametric.",
        )

    if np.ptp(clean) == 0.0:
        return NormalityResult(
            test_name="constant_series",
            statistic=None,
            p_value=0.0,
            is_normal=False,
            n=n,
            note="Zero variance series is treated as non-normal.",
        )

    if n < large_n_threshold:
        stat, p_val = stats.shapiro(clean)
        return NormalityResult(
            test_name="shapiro_wilk",
            statistic=float(stat),
            p_value=float(p_val),
            is_normal=bool(p_val >= alpha),
            n=n,
        )

    stat, p_val = stats.normaltest(clean)
    return NormalityResult(
        test_name="dagostino_pearson",
        statistic=float(stat),
        p_value=float(p_val),
        is_normal=bool(p_val >= alpha),
        n=n,
    )


def check_variance_homogeneity(
    *groups: np.ndarray,
    alpha: float = 0.05,
    assume_normal: bool = False,
) -> VarianceHomogeneityResult:
    """Run Bartlett's test if strictly normal, otherwise Levene's test."""
    cleaned = [np.asarray(g, dtype=float)[np.isfinite(g)] for g in groups]
    if len(cleaned) < 2:
        raise ValueError("At least 2 groups are required for variance homogeneity testing.")

    if assume_normal:
        stat, p_val = stats.bartlett(*cleaned)
        test_name = "bartlett"
    else:
        stat, p_val = stats.levene(*cleaned)
        test_name = "levene"

    return VarianceHomogeneityResult(
        test_name=test_name,
        statistic=float(stat),
        p_value=float(p_val),
        equal_variance=bool(p_val >= alpha),
    )
