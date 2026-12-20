"""Causal effect estimation via DoWhy or Statsmodels OLS back-door adjustment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from causal_testing_pipeline.causal.identification import IdentifiedEstimandResult


@dataclass
class CausalEstimateResult:
    """Estimated Average Treatment Effect (ATE) and model diagnostics."""

    ate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    adjustment_set: list[str]
    backend: str
    dowhy_estimate: object | None = None


def _build_design_matrix(
    df: pd.DataFrame, treatment: str, confounders: list[str]
) -> pd.DataFrame:
    cols = [treatment] + [c for c in confounders if c in df.columns]
    sub = df[cols].copy()
    encoded = pd.get_dummies(sub, drop_first=True, dtype=float)
    return sm.add_constant(encoded, has_constant="add")


def estimate_causal_effect(
    df: pd.DataFrame,
    identified: IdentifiedEstimandResult,
    alpha: float = 0.05,
) -> CausalEstimateResult:
    """Estimate the Average Treatment Effect (ATE) adjusting for back-door confounders."""
    if identified.backend == "dowhy" and identified.dowhy_model is not None:
        estimate = identified.dowhy_model.estimate_effect(
            identified.dowhy_estimand,
            method_name="backdoor.linear_regression",
        )
        ate = float(estimate.value)
        ci = estimate.get_confidence_intervals()
        if ci is None:
            ci_lower = ci_upper = ate
        else:
            ci_values = np.asarray(ci, dtype=float).reshape(-1)
            if ci_values.size != 2:
                raise ValueError(
                    "Expected two confidence interval bounds from DoWhy, "
                    f"received shape {np.asarray(ci).shape}."
                )
            ci_lower = float(ci_values[0])
            ci_upper = float(ci_values[1])
        return CausalEstimateResult(
            ate=ate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            p_value=0.0,
            adjustment_set=identified.backdoor_variables,
            backend="dowhy",
            dowhy_estimate=estimate,
        )

    # Statsmodels OLS back-door adjustment
    y = pd.to_numeric(df[identified.outcome], errors="raise").astype(float)
    x = _build_design_matrix(df, identified.treatment, identified.backdoor_variables)
    model = sm.OLS(y, x).fit()
    ate = float(model.params[identified.treatment])
    p_value = float(model.pvalues[identified.treatment])
    conf_int = model.conf_int(alpha=alpha).loc[identified.treatment]
    return CausalEstimateResult(
        ate=ate,
        ci_lower=float(conf_int.iloc[0]),
        ci_upper=float(conf_int.iloc[1]),
        p_value=p_value,
        adjustment_set=identified.backdoor_variables,
        backend="statsmodels_ols_backdoor",
    )
