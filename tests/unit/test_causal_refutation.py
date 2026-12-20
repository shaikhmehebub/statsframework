import unittest

import numpy as np
import pandas as pd

from causal_testing_pipeline.causal.estimation import estimate_causal_effect
from causal_testing_pipeline.causal.graph_builder import build_causal_graph
from causal_testing_pipeline.causal.identification import identify_backdoor_estimand
from causal_testing_pipeline.causal.refutation import refute_causal_estimate


class TestCausalRefutation(unittest.TestCase):
    def test_backdoor_estimation_and_refutation(self) -> None:
        rng = np.random.default_rng(42)
        n = 600
        confounder = rng.normal(0.0, 1.0, size=n)
        prob_treat = 1.0 / (1.0 + np.exp(-0.8 * confounder))
        treatment = rng.binomial(1, prob_treat)
        true_ate = 5.0
        outcome = 20.0 + true_ate * treatment + 3.0 * confounder + rng.normal(0.0, 1.0, size=n)

        df = pd.DataFrame(
            {
                "confounder": confounder,
                "treatment": treatment,
                "outcome": outcome,
            }
        )
        graph = build_causal_graph(
            [
                ("confounder", "treatment"),
                ("confounder", "outcome"),
                ("treatment", "outcome"),
            ]
        )

        identified = identify_backdoor_estimand(df, graph, "treatment", "outcome")
        self.assertIn("confounder", identified.backdoor_variables)

        est = estimate_causal_effect(df, identified, alpha=0.05)
        self.assertAlmostEqual(est.ate, true_ate, delta=0.5)

        ref = refute_causal_estimate(df, identified, est, bootstrap_samples=25, random_seed=42)
        self.assertTrue(ref.placebo_passed)
        self.assertTrue(ref.random_common_cause_passed)
        self.assertTrue(ref.all_passed)


if __name__ == "__main__":
    unittest.main()
