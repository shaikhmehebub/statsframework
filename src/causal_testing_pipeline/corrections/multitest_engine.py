"""FDR and FWER multiple testing correction utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from statsmodels.stats.multitest import multipletests


@dataclass(frozen=True)
class MultitestResult:
    """Adjusted p-values and rejection decisions across multiple hypotheses."""

    method: str
    alpha: float
    raw_p_values: list[float]
    adjusted_p_values: list[float]
    rejected: list[bool]


def adjust_p_values(
    p_values: list[float] | np.ndarray,
    alpha: float = 0.05,
    method: str = "fdr_bh",
) -> MultitestResult:
    """Apply multiple-testing p-value adjustment (default: Benjamini-Hochberg)."""
    arr = np.asarray(p_values, dtype=float)
    if arr.size == 0:
        return MultitestResult(
            method=method,
            alpha=alpha,
            raw_p_values=[],
            adjusted_p_values=[],
            rejected=[],
        )

    if np.any((arr < 0.0) | (arr > 1.0) | ~np.isfinite(arr)):
        raise ValueError("All p-values must be finite floats in [0, 1].")

    rejected, p_adj, _, _ = multipletests(arr, alpha=alpha, method=method)
    return MultitestResult(
        method=method,
        alpha=alpha,
        raw_p_values=[float(p) for p in arr],
        adjusted_p_values=[float(p) for p in p_adj],
        rejected=[bool(r) for r in rejected],
    )
