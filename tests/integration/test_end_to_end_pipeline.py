import unittest

import numpy as np
import pandas as pd

from causal_testing_pipeline.contracts.config_schema import PipelineConfig
from causal_testing_pipeline.orchestrator import CausalRCAPipeline


class TestEndToEndPipeline(unittest.TestCase):
    def _make_synthetic_support_cases(self) -> pd.DataFrame:
        rng = np.random.default_rng(2026)
        n_jan = 300
        n_sep = 450  # Intentionally unequal period sizes

        def build_period(n: int, month: str, ec2_shift: float) -> pd.DataFrame:
            tiers = rng.choice(["Basic", "Developer", "Business", "Enterprise"], size=n)
            services = rng.choice(["EC2", "S3", "IAM"], size=n, p=[0.4, 0.3, 0.3])
            regions = rng.choice(["us-east-1", "us-west-2", "eu-west-1"], size=n)
            severities = rng.choice(["low", "normal", "high", "urgent"], size=n)
            categories = rng.choice(["Networking", "Permissions", "Storage"], size=n)

            base_ht = rng.normal(35.0, 6.0, size=n)
            tier_eff = np.where(tiers == "Enterprise", 10.0, 0.0)
            svc_eff = np.where(services == "EC2", ec2_shift, 0.0)
            handle_time = np.clip(base_ht + tier_eff + svc_eff, 5.0, None)
            sla_breached = (handle_time > 45.0).astype(int)

            created = pd.date_range(f"2026-{month}-01", periods=n, freq="30min")
            resolved = created + pd.to_timedelta(handle_time, unit="m")
            return pd.DataFrame(
                {
                    "case_id": [f"{month}-{i}" for i in range(n)],
                    "created_at": created,
                    "resolved_at": resolved,
                    "support_tier": tiers,
                    "service": services,
                    "region": regions,
                    "severity": severities,
                    "root_cause_category": categories,
                    "handle_time_minutes": handle_time,
                    "sla_breached": sla_breached,
                }
            )

        jan_df = build_period(n_jan, "01", ec2_shift=0.0)
        sep_df = build_period(n_sep, "09", ec2_shift=18.0)
        return pd.concat([jan_df, sep_df], ignore_index=True)

    def test_january_vs_september_rca(self) -> None:
        df = self._make_synthetic_support_cases()
        cfg = PipelineConfig(min_sample_size=30, bootstrap_samples=20, random_seed=42)
        pipeline = CausalRCAPipeline(config=cfg)

        report = pipeline.run(
            df,
            baseline_start="2026-01-01",
            baseline_end="2026-02-01",
            target_start="2026-09-01",
            target_end="2026-10-01",
        )

        self.assertEqual(report.baseline_n, 300)
        self.assertEqual(report.target_n, 450)
        self.assertTrue(report.noise_gate_passed)
        self.assertTrue(report.global_duration_test.is_significant)
        self.assertTrue(report.global_rate_test.is_significant)

        ec2_findings = [
            f
            for f in report.segment_findings
            if f.dimension == "service" and f.segment_value == "EC2"
        ]
        self.assertEqual(len(ec2_findings), 1)
        self.assertTrue(ec2_findings[0].is_significant_after_fdr)
        self.assertGreater(ec2_findings[0].delta, 10.0)

        self.assertIsNotNone(report.causal_estimate)
        self.assertGreater(report.causal_estimate.ate, 4.0)
        self.assertIsNotNone(report.refutation_report)
        self.assertTrue(report.refutation_report.all_passed)


if __name__ == "__main__":
    unittest.main()
