"""Unit tests for automatic preprocessing and Weekly/Monthly/Yearly period extraction."""

import unittest

import pandas as pd

from causal_testing_pipeline.orchestrator import CausalRCAPipeline
from causal_testing_pipeline.preprocessing.cleaner import (
    get_available_periods,
    preprocess_support_cases,
)


class TestPreprocessingAndDynamicMetrics(unittest.TestCase):
    def _make_raw_df(self) -> pd.DataFrame:
        rows = []
        for idx in range(120):
            month = 1 if idx < 50 else 9
            rows.append(
                {
                    "case_id": f"CASE-{idx:04d}",
                    "creation_time": f"2026-{month:02d}-{(idx % 25) + 1:02d} 09:00:00",
                    "resolution_time": f"2026-{month:02d}-{(idx % 25) + 1:02d} 12:00:00",
                    "first_agent_login": f"agent_{idx % 5}",
                    "last_agent_login": f"agent_{(idx + 1) % 5}",
                    "support_tier": "Enterprise" if idx % 2 == 0 else "Business",
                    "service": "EC2" if month == 9 else "S3",
                    "region": "us-east-1",
                    "severity": "high",
                    "root_cause_category": "Networking",
                    "case_domain": "Compute",
                    "amazon_internal_case": "No",
                    "agent_category": "Cat-001",
                    "current_status": "Resolved",
                    "case_state_path": "Open -> Queue -> Route -> WIP -> Resolved",
                    "state_transition_count": 5,
                    "pma_to_wip_loops": 0,
                    "queue_wait_minutes": 10.0,
                    "wip_minutes": 40.0,
                    "paa_minutes": 0.0,
                    "pma_minutes": 0.0,
                    "handle_time_minutes": 100.0 + (idx % 10) + (40.0 if month == 9 else 0.0),
                    "sla_target_minutes": 240.0,
                    "first_response_minutes": 15.0,
                    "sla_breached": 1 if (month == 9 and idx % 3 == 0) else 0,
                    "sla_compliance_pct": 85.0 if month == 9 else 95.0,
                    "csat_score": 3 if month == 9 else 5,
                    "engineer_efficiency_score": 78.0 if month == 9 else 90.0,
                    "engineer_hygiene_score": 88.0,
                    "engineer_productivity_score": 82.0,
                }
            )
        return pd.DataFrame(rows)

    def test_auto_preprocess_drops_logins_and_renames_timestamps(self) -> None:
        raw = self._make_raw_df()
        cleaned = preprocess_support_cases(raw)
        self.assertNotIn("first_agent_login", cleaned.columns)
        self.assertNotIn("last_agent_login", cleaned.columns)
        self.assertIn("created_at", cleaned.columns)
        self.assertIn("resolved_at", cleaned.columns)
        self.assertEqual(set(cleaned["amazon_internal_case"].unique()), {"no"})

    def test_get_available_periods_granularities(self) -> None:
        cleaned = preprocess_support_cases(self._make_raw_df())
        monthly = get_available_periods(cleaned, granularity="monthly", timestamp_col="resolved_at")
        weekly = get_available_periods(cleaned, granularity="weekly", timestamp_col="resolved_at")
        yearly = get_available_periods(cleaned, granularity="yearly", timestamp_col="resolved_at")
        self.assertEqual([p.label for p in monthly], ["2026-01", "2026-09"])
        self.assertGreaterEqual(len(weekly), 2)
        self.assertEqual([p.label for p in yearly], ["2026"])

    def test_pipeline_runs_on_raw_df_with_csat_target(self) -> None:
        raw = self._make_raw_df()
        pipeline = CausalRCAPipeline()
        report = pipeline.run(
            raw,
            baseline_start="2026-01-01",
            baseline_end="2026-02-01",
            target_start="2026-09-01",
            target_end="2026-10-01",
            target_metric="csat_score",
            granularity="monthly",
            run_causal=True,
        )
        self.assertEqual(report.target_metric, "csat_score")
        self.assertEqual(set(report.dropped_columns), {"first_agent_login", "last_agent_login"})
        self.assertTrue(report.noise_gate_passed)
        self.assertLess(report.target_profile.mean, report.baseline_profile.mean)


if __name__ == "__main__":
    unittest.main()
