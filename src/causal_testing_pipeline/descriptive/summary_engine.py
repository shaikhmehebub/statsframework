"""Descriptive profiling engine for central tendency, dispersion, and shape."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class DescriptiveProfile:
    """Comprehensive descriptive profile for a numeric series."""

    n: int
    missing_count: int
    mean: float
    median: float
    trimmed_mean: float
    variance: float
    std: float
    iqr: float
    mad_normalized: float
    skewness: float
    excess_kurtosis: float
    is_heavy_tailed: bool
    iqr_outlier_count: int


def profile_series(
    values: pd.Series | np.ndarray,
    trimmed_proportion: float = 0.1,
) -> DescriptiveProfile:
    """Compute central tendency, dispersion, and shape metrics on clean finite values."""
    arr = np.asarray(values, dtype=float)
    missing_count = int(np.isnan(arr).sum())
    clean = arr[np.isfinite(arr)]
    n = int(clean.size)
    if n == 0:
        raise ValueError("Cannot profile an empty or all-NaN series.")

    mean = float(np.mean(clean))
    median = float(np.median(clean))
    trimmed_mean = float(stats.trim_mean(clean, proportiontocut=trimmed_proportion))
    variance = float(np.var(clean, ddof=1)) if n > 1 else 0.0
    std = float(np.sqrt(variance))

    q1, q3 = np.percentile(clean, [25.0, 75.0])
    iqr = float(q3 - q1)
    mad_raw = float(np.median(np.abs(clean - median)))
    mad_normalized = float(1.4826 * mad_raw)

    skewness = float(stats.skew(clean, bias=False)) if n > 2 and std > 0 else 0.0
    excess_kurtosis = float(stats.kurtosis(clean, fisher=True, bias=False)) if n > 3 and std > 0 else 0.0

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    iqr_outlier_count = int(np.sum((clean < lower_fence) | (clean > upper_fence)))

    return DescriptiveProfile(
        n=n,
        missing_count=missing_count,
        mean=mean,
        median=median,
        trimmed_mean=trimmed_mean,
        variance=variance,
        std=std,
        iqr=iqr,
        mad_normalized=mad_normalized,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        is_heavy_tailed=excess_kurtosis > 3.0,
        iqr_outlier_count=iqr_outlier_count,
    )
