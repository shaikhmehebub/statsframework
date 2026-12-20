"""Automated hypothesis testing and assumption verification."""

from causal_testing_pipeline.hypothesis_testing.assumption_tests import (
    NormalityResult,
    VarianceHomogeneityResult,
    check_normality,
    check_variance_homogeneity,
)
from causal_testing_pipeline.hypothesis_testing.decision_tree import (
    HypothesisTestResult,
    run_categorical_test,
    run_group_comparison,
    run_one_sample_test,
    run_proportion_test,
)

__all__ = [
    "NormalityResult",
    "VarianceHomogeneityResult",
    "HypothesisTestResult",
    "check_normality",
    "check_variance_homogeneity",
    "run_group_comparison",
    "run_categorical_test",
    "run_one_sample_test",
    "run_proportion_test",
]
