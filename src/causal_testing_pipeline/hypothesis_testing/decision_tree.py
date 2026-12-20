"""Dynamic statistical test decision tree router."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from causal_testing_pipeline.hypothesis_testing.assumption_tests import (
    NormalityResult,
    VarianceHomogeneityResult,
    check_normality,
    check_variance_homogeneity,
)
from causal_testing_pipeline.hypothesis_testing.parametric_nonparametric import (
    chi_square_or_fisher,
    kruskal_wallis_test,
    mann_whitney_u_test,
    one_sample_t_test,
    one_sample_z_test,
    one_way_anova,
    students_t_test,
    two_proportion_z_test,
    welchs_t_test,
)


@dataclass(frozen=True)
class HypothesisTestResult:
    """Structured output of an automated statistical test."""

    test_name: str
    is_parametric: bool
    statistic: float
    p_value: float
    is_significant: bool
    group_sizes: list[int]
    normality_checks: list[NormalityResult] = field(default_factory=list)
    variance_check: VarianceHomogeneityResult | None = None
    note: str = ""


def _clean_group(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def run_one_sample_test(
    values: np.ndarray,
    popmean: float,
    alpha: float = 0.05,
    z_test_threshold: int = 30,
) -> HypothesisTestResult:
    """Route a 1-sample continuous comparison to Z-test (n >= 30) or t-test."""
    clean = _clean_group(values)
    if clean.size < 2:
        raise ValueError("One-sample test requires at least 2 observations.")

    norm = check_normality(clean, alpha=alpha)
    if clean.size >= z_test_threshold:
        stat, p_val = one_sample_z_test(clean, popmean)
        name = "one_sample_z_test"
    else:
        stat, p_val = one_sample_t_test(clean, popmean)
        name = "one_sample_t_test"

    return HypothesisTestResult(
        test_name=name,
        is_parametric=True,
        statistic=stat,
        p_value=p_val,
        is_significant=bool(p_val < alpha),
        group_sizes=[int(clean.size)],
        normality_checks=[norm],
    )


def run_proportion_test(
    count_a: int,
    nobs_a: int,
    count_b: int,
    nobs_b: int,
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """Run a two-sample proportions Z-test for binary rate metrics."""
    if nobs_a <= 0 or nobs_b <= 0:
        raise ValueError("Both groups must have positive observation counts.")
    stat, p_val = two_proportion_z_test(count_a, nobs_a, count_b, nobs_b)
    return HypothesisTestResult(
        test_name="two_proportion_z_test",
        is_parametric=True,
        statistic=stat,
        p_value=p_val,
        is_significant=bool(p_val < alpha),
        group_sizes=[nobs_a, nobs_b],
    )


def run_group_comparison(
    *groups: np.ndarray,
    alpha: float = 0.05,
    small_n_threshold: int = 8,
    large_n_threshold: int = 500,
) -> HypothesisTestResult:
    """Automatically route 2+ independent continuous groups to the right test."""
    cleaned = [_clean_group(g) for g in groups]
    if len(cleaned) < 2:
        raise ValueError("At least 2 groups are required for group comparison.")
    for idx, grp in enumerate(cleaned):
        if grp.size < 2:
            raise ValueError(f"Group {idx} has fewer than 2 finite observations.")

    norm_results = [
        check_normality(
            grp,
            alpha=alpha,
            small_n_threshold=small_n_threshold,
            large_n_threshold=large_n_threshold,
        )
        for grp in cleaned
    ]
    all_normal = all(nr.is_normal for nr in norm_results)
    sizes = [int(g.size) for g in cleaned]

    if len(cleaned) == 2:
        if all_normal:
            var_res = check_variance_homogeneity(
                cleaned[0], cleaned[1], alpha=alpha, assume_normal=True
            )
            if var_res.equal_variance:
                stat, p_val = students_t_test(cleaned[0], cleaned[1])
                test_name = "students_t_test"
            else:
                stat, p_val = welchs_t_test(cleaned[0], cleaned[1])
                test_name = "welchs_t_test"
            return HypothesisTestResult(
                test_name=test_name,
                is_parametric=True,
                statistic=stat,
                p_value=p_val,
                is_significant=bool(p_val < alpha),
                group_sizes=sizes,
                normality_checks=norm_results,
                variance_check=var_res,
            )

        stat, p_val = mann_whitney_u_test(cleaned[0], cleaned[1])
        return HypothesisTestResult(
            test_name="mann_whitney_u",
            is_parametric=False,
            statistic=stat,
            p_value=p_val,
            is_significant=bool(p_val < alpha),
            group_sizes=sizes,
            normality_checks=norm_results,
        )

    # 3+ independent groups
    if all_normal:
        var_res = check_variance_homogeneity(*cleaned, alpha=alpha, assume_normal=True)
        if var_res.equal_variance:
            stat, p_val = one_way_anova(*cleaned)
            return HypothesisTestResult(
                test_name="one_way_anova",
                is_parametric=True,
                statistic=stat,
                p_value=p_val,
                is_significant=bool(p_val < alpha),
                group_sizes=sizes,
                normality_checks=norm_results,
                variance_check=var_res,
            )
        stat, p_val = kruskal_wallis_test(*cleaned)
        return HypothesisTestResult(
            test_name="kruskal_wallis",
            is_parametric=False,
            statistic=stat,
            p_value=p_val,
            is_significant=bool(p_val < alpha),
            group_sizes=sizes,
            normality_checks=norm_results,
            variance_check=var_res,
            note="Heteroscedastic variances; routed to Kruskal-Wallis.",
        )

    stat, p_val = kruskal_wallis_test(*cleaned)
    return HypothesisTestResult(
        test_name="kruskal_wallis",
        is_parametric=False,
        statistic=stat,
        p_value=p_val,
        is_significant=bool(p_val < alpha),
        group_sizes=sizes,
        normality_checks=norm_results,
    )


def run_categorical_test(
    contingency_table: np.ndarray, alpha: float = 0.05
) -> HypothesisTestResult:
    """Route categorical contingency tables to Chi-Square or Fisher's Exact."""
    table = np.asarray(contingency_table, dtype=int)
    test_name, stat, p_val = chi_square_or_fisher(table)
    return HypothesisTestResult(
        test_name=test_name,
        is_parametric=False,
        statistic=stat,
        p_value=p_val,
        is_significant=bool(p_val < alpha),
        group_sizes=[int(table.sum())],
    )
