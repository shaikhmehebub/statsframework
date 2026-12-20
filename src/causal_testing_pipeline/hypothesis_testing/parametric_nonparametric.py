"""Low-level parametric and non-parametric statistical test implementations."""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.weightstats import ztest


def one_sample_t_test(values: np.ndarray, popmean: float) -> tuple[float, float]:
    stat, p_val = stats.ttest_1samp(values, popmean=popmean, nan_policy="omit")
    return float(stat), float(p_val)


def one_sample_z_test(values: np.ndarray, popmean: float) -> tuple[float, float]:
    stat, p_val = ztest(values, value=popmean)
    return float(stat), float(p_val)


def two_proportion_z_test(
    count_a: int, nobs_a: int, count_b: int, nobs_b: int
) -> tuple[float, float]:
    stat, p_val = proportions_ztest(
        count=np.array([count_a, count_b]),
        nobs=np.array([nobs_a, nobs_b]),
    )
    return float(stat), float(p_val)


def students_t_test(group_a: np.ndarray, group_b: np.ndarray) -> tuple[float, float]:
    stat, p_val = stats.ttest_ind(group_a, group_b, equal_var=True, nan_policy="omit")
    return float(stat), float(p_val)


def welchs_t_test(group_a: np.ndarray, group_b: np.ndarray) -> tuple[float, float]:
    stat, p_val = stats.ttest_ind(group_a, group_b, equal_var=False, nan_policy="omit")
    return float(stat), float(p_val)


def mann_whitney_u_test(group_a: np.ndarray, group_b: np.ndarray) -> tuple[float, float]:
    stat, p_val = stats.mannwhitneyu(group_a, group_b, alternative="two-sided")
    return float(stat), float(p_val)


def one_way_anova(*groups: np.ndarray) -> tuple[float, float]:
    stat, p_val = stats.f_oneway(*groups)
    return float(stat), float(p_val)


def kruskal_wallis_test(*groups: np.ndarray) -> tuple[float, float]:
    stat, p_val = stats.kruskal(*groups)
    return float(stat), float(p_val)


def chi_square_or_fisher(contingency_table: np.ndarray) -> tuple[str, float, float]:
    """Run Pearson's Chi-Square, falling back to Fisher's Exact on sparse 2x2 tables."""
    table = np.asarray(contingency_table, dtype=int)
    chi2, p_val, _, expected = stats.chi2_contingency(table)
    if table.shape == (2, 2) and np.any(expected < 5):
        odds_ratio, fisher_p = stats.fisher_exact(table)
        return "fishers_exact", float(odds_ratio), float(fisher_p)
    return "chi_square", float(chi2), float(p_val)
