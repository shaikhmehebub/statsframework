"""Automated causal refutation & falsification gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causal_testing_pipeline.causal.estimation import (
    CausalEstimateResult,
    estimate_causal_effect,
)
from causal_testing_pipeline.causal.identification import IdentifiedEstimandResult


@dataclass(frozen=True)
class RefutationReport:
    """Results of automated falsification checks on a causal estimate."""

    original_ate: float
    placebo_ate: float
    placebo_passed: bool
    random_common_cause_ate: float
    random_common_cause_passed: bool
    bootstrap_mean_ate: float
    bootstrap_std_ate: float
    all_passed: bool


def refute_causal_estimate(
    df: pd.DataFrame,
    identified: IdentifiedEstimandResult,
    estimate: CausalEstimateResult,
    bootstrap_samples: int = 50,
    random_seed: int = 42,
) -> RefutationReport:
    """Run placebo treatment, random common cause, and bootstrap refutations."""
    rng = np.random.default_rng(random_seed)

    if (
        estimate.backend == "dowhy"
        and identified.dowhy_model is not None
        and estimate.dowhy_estimate is not None
    ):
        placebo_res = identified.dowhy_model.refute_estimate(
            identified.dowhy_estimand,
            estimate.dowhy_estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute",
        )
        rcc_res = identified.dowhy_model.refute_estimate(
            identified.dowhy_estimand,
            estimate.dowhy_estimate,
            method_name="random_common_cause",
        )
        placebo_ate = float(placebo_res.new_effect)
        rcc_ate = float(rcc_res.new_effect)
        placebo_passed = abs(placebo_ate) < max(0.25 * abs(estimate.ate), 0.5)
        rcc_passed = abs(rcc_ate - estimate.ate) <= max(0.15 * abs(estimate.ate), 0.25)
        return RefutationReport(
            original_ate=estimate.ate,
            placebo_ate=placebo_ate,
            placebo_passed=placebo_passed,
            random_common_cause_ate=rcc_ate,
            random_common_cause_passed=rcc_passed,
            bootstrap_mean_ate=estimate.ate,
            bootstrap_std_ate=0.0,
            all_passed=placebo_passed and rcc_passed,
        )

    # 1. Placebo treatment refutation (permute treatment)
    placebo_df = df.copy()
    placebo_df[identified.treatment] = rng.permutation(placebo_df[identified.treatment].to_numpy())
    placebo_est = estimate_causal_effect(placebo_df, identified)
    placebo_passed = abs(placebo_est.ate) < max(0.25 * abs(estimate.ate), 0.5)

    # 2. Random common cause refutation
    rcc_df = df.copy()
    rcc_col = "_random_common_cause"
    rcc_df[rcc_col] = rng.normal(0.0, 1.0, size=len(rcc_df))
    rcc_identified = IdentifiedEstimandResult(
        treatment=identified.treatment,
        outcome=identified.outcome,
        backdoor_variables=identified.backdoor_variables + [rcc_col],
        backend=identified.backend,
    )
    rcc_est = estimate_causal_effect(rcc_df, rcc_identified)
    rcc_passed = abs(rcc_est.ate - estimate.ate) <= max(0.15 * abs(estimate.ate), 0.25)

    # 3. Bootstrap stability check
    boot_ates: list[float] = []
    n = len(df)
    for _ in range(bootstrap_samples):
        idx = rng.integers(0, n, size=n)
        boot_df = df.iloc[idx].reset_index(drop=True)
        boot_est = estimate_causal_effect(boot_df, identified)
        boot_ates.append(boot_est.ate)

    return RefutationReport(
        original_ate=estimate.ate,
        placebo_ate=placebo_est.ate,
        placebo_passed=placebo_passed,
        random_common_cause_ate=rcc_est.ate,
        random_common_cause_passed=rcc_passed,
        bootstrap_mean_ate=float(np.mean(boot_ates)),
        bootstrap_std_ate=float(np.std(boot_ates, ddof=1)),
        all_passed=placebo_passed and rcc_passed,
    )
