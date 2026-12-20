"""Multiple hypothesis testing correction engine."""

from causal_testing_pipeline.corrections.multitest_engine import (
    MultitestResult,
    adjust_p_values,
)

__all__ = ["MultitestResult", "adjust_p_values"]
