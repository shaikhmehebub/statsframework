"""End-to-end orchestrator for period-over-period statistical & causal RCA."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from causal_testing_pipeline.causal.estimation import CausalEstimateResult, estimate_causal_effect
from causal_testing_pipeline.causal.graph_builder import build_causal_graph, load_causal_graph
from causal_testing_pipeline.causal.identification import identify_backdoor_estimand
from causal_testing_pipeline.causal.refutation import RefutationReport, refute_causal_estimate
from causal_testing_pipeline.contracts.config_schema import PipelineConfig
from causal_testing_pipeline.contracts.data_schema import validate_support_cases
from causal_testing_pipeline.corrections.multitest_engine import adjust_p_values
from causal_testing_pipeline.descriptive.summary_engine import DescriptiveProfile, profile_series
from causal_testing_pipeline.hypothesis_testing.decision_tree import (
    HypothesisTestResult,
    run_group_comparison,
    run_proportion_test,
)
from causal_testing_pipeline.preprocessing.cleaner import preprocess_support_cases


@dataclass(frozen=True)
class SegmentFinding:
    """Hypothesis test finding for a specific dimension value."""

    dimension: str
    segment_value: str
    baseline_n: int
    target_n: int
    baseline_mean: float
    target_mean: float
    delta: float
    test_name: str
    raw_p_value: float
    adjusted_p_value: float | None = None
    is_significant_after_fdr: bool = False


@dataclass(frozen=True)
class RCAReport:
    """Complete period-over-period statistical and causal diagnostic report."""

    target_metric: str
    granularity: str
    baseline_n: int
    target_n: int
    ks_statistic: float
    ks_p_value: float
    noise_gate_passed: bool
    baseline_profile: DescriptiveProfile
    target_profile: DescriptiveProfile
    global_duration_test: HypothesisTestResult
    global_rate_test: HypothesisTestResult
    segment_findings: list[SegmentFinding] = field(default_factory=list)
    held_out_segments: list[str] = field(default_factory=list)
    causal_estimate: CausalEstimateResult | None = None
    refutation_report: RefutationReport | None = None
    dropped_columns: list[str] = field(default_factory=list)


DEFAULT_EDGES: list[tuple[str, str]] = [
    ("support_tier", "is_target_period"),
    ("support_tier", "handle_time_minutes"),
    ("support_tier", "sla_breached"),
    ("support_tier", "csat_score"),
    ("service", "is_target_period"),
    ("service", "handle_time_minutes"),
    ("service", "sla_breached"),
    ("service", "csat_score"),
    ("region", "is_target_period"),
    ("region", "handle_time_minutes"),
    ("severity", "is_target_period"),
    ("severity", "handle_time_minutes"),
    ("severity", "sla_breached"),
    ("severity", "csat_score"),
    ("case_domain", "is_target_period"),
    ("case_domain", "handle_time_minutes"),
    ("case_domain", "sla_breached"),
    ("case_domain", "csat_score"),
    ("amazon_internal_case", "is_target_period"),
    ("amazon_internal_case", "handle_time_minutes"),
    ("is_target_period", "handle_time_minutes"),
    ("is_target_period", "sla_breached"),
    ("is_target_period", "sla_compliance_pct"),
    ("is_target_period", "first_response_minutes"),
    ("is_target_period", "csat_score"),
    ("is_target_period", "engineer_efficiency_score"),
    ("is_target_period", "engineer_hygiene_score"),
    ("is_target_period", "engineer_productivity_score"),
    ("is_target_period", "queue_wait_minutes"),
    ("is_target_period", "wip_minutes"),
    ("is_target_period", "paa_minutes"),
    ("is_target_period", "pma_minutes"),
    ("is_target_period", "state_transition_count"),
    ("is_target_period", "pma_to_wip_loops"),
    ("handle_time_minutes", "sla_breached"),
    ("handle_time_minutes", "sla_compliance_pct"),
    ("handle_time_minutes", "csat_score"),
]


class CausalRCAPipeline:
    """Production pipeline for arbitrary period-over-period KPI root cause analysis."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        causal_graph: nx.DiGraph | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.causal_graph = causal_graph or build_causal_graph(DEFAULT_EDGES)

    @classmethod
    def from_yaml(
        cls, config_path: str | Path, graph_path: str | Path | None = None
    ) -> "CausalRCAPipeline":
        cfg = PipelineConfig.from_yaml(config_path)
        graph = load_causal_graph(graph_path) if graph_path else None
        return cls(config=cfg, causal_graph=graph)

    def _bucket_period(
        self,
        df: pd.DataFrame,
        start: pd.Timestamp,
        end: pd.Timestamp,
        use_completion_ts: bool = True,
    ) -> pd.DataFrame:
        ts_col = (
            self.config.completion_timestamp_column
            if use_completion_ts
            else self.config.timestamp_column
        )
        if ts_col not in df.columns or df[ts_col].isna().all():
            ts_col = self.config.timestamp_column
        mask = (df[ts_col] >= start) & (df[ts_col] < end)
        return df.loc[mask].copy()

    @staticmethod
    def _is_binary_metric(series: pd.Series) -> bool:
        unique_vals = set(series.dropna().unique())
        return unique_vals.issubset({0, 1, 0.0, 1.0}) and len(unique_vals) <= 2

    def run(
        self,
        df: pd.DataFrame,
        baseline_start: str | pd.Timestamp,
        baseline_end: str | pd.Timestamp,
        target_start: str | pd.Timestamp,
        target_end: str | pd.Timestamp,
        target_metric: str | None = None,
        granularity: Literal["weekly", "monthly", "yearly"] = "monthly",
        run_causal: bool = True,
    ) -> RCAReport:
        """Execute the 5-stage statistical & causal RCA pipeline on two arbitrary periods."""
        # Stage 1a: Automatic preprocessing (drop login columns, normalize timestamps)
        dropped_cols = [c for c in self.config.drop_columns if c in df.columns]
        preprocessed = preprocess_support_cases(df, drop_columns=self.config.drop_columns)

        # Stage 1b: Boundary validation
        validated = validate_support_cases(preprocessed)

        metric = target_metric or self.config.duration_metric
        if metric not in validated.columns:
            raise ValueError(f"Target metric '{metric}' not found in dataset columns.")

        # Use arrival timestamp if analyzing queue/open volume or if resolved_at is missing
        use_completion_ts = metric != "queue_wait_minutes"
        b_df = self._bucket_period(
            validated,
            pd.Timestamp(baseline_start),
            pd.Timestamp(baseline_end),
            use_completion_ts=use_completion_ts,
        )
        t_df = self._bucket_period(
            validated,
            pd.Timestamp(target_start),
            pd.Timestamp(target_end),
            use_completion_ts=use_completion_ts,
        )

        # Drop rows where the selected target metric itself is NaN
        b_df = b_df.dropna(subset=[metric]).copy()
        t_df = t_df.dropna(subset=[metric]).copy()

        if len(b_df) < self.config.min_sample_size or len(t_df) < self.config.min_sample_size:
            raise ValueError(
                f"Both periods require at least {self.config.min_sample_size} valid cases "
                f"for '{metric}' (got baseline={len(b_df)}, target={len(t_df)})."
            )

        rate_col = self.config.rate_metric
        b_vals = b_df[metric].to_numpy(dtype=float)
        t_vals = t_df[metric].to_numpy(dtype=float)
        is_binary = self._is_binary_metric(pd.concat([b_df[metric], t_df[metric]]))

        # Stage 2: Descriptive profiling & K-S two-sample noise gate
        ks_stat, ks_p = stats.ks_2samp(b_vals, t_vals)
        noise_gate_passed = bool(ks_p < self.config.alpha)

        b_profile = profile_series(b_vals, trimmed_proportion=self.config.trimmed_mean_proportion)
        t_profile = profile_series(t_vals, trimmed_proportion=self.config.trimmed_mean_proportion)

        # Stage 3: Global parametric / non-parametric tests
        if is_binary:
            global_duration_test = run_proportion_test(
                count_a=int(b_df[metric].sum()),
                nobs_a=len(b_df),
                count_b=int(t_df[metric].sum()),
                nobs_b=len(t_df),
                alpha=self.config.alpha,
            )
        else:
            global_duration_test = run_group_comparison(
                b_vals,
                t_vals,
                alpha=self.config.alpha,
                small_n_threshold=self.config.small_n_warning_threshold,
                large_n_threshold=self.config.normality_large_n_threshold,
            )

        global_rate_test = run_proportion_test(
            count_a=int(b_df[rate_col].sum()),
            nobs_a=len(b_df),
            count_b=int(t_df[rate_col].sum()),
            nobs_b=len(t_df),
            alpha=self.config.alpha,
        )

        # Dimensional slicing with min-sample holdout + Stage 4 FDR correction
        raw_findings: list[SegmentFinding] = []
        held_out: list[str] = []

        for dim in self.config.dimensions:
            if dim not in validated.columns:
                continue
            categories = sorted(
                set(b_df[dim].astype(str).unique()).union(set(t_df[dim].astype(str).unique()))
            )
            for cat in categories:
                b_seg = b_df.loc[b_df[dim].astype(str) == cat, metric].to_numpy(dtype=float)
                t_seg = t_df.loc[t_df[dim].astype(str) == cat, metric].to_numpy(dtype=float)
                if (
                    b_seg.size < self.config.min_sample_size
                    or t_seg.size < self.config.min_sample_size
                ):
                    held_out.append(f"{dim}={cat} (b={b_seg.size}, t={t_seg.size})")
                    continue

                if is_binary:
                    seg_test = run_proportion_test(
                        count_a=int(np.sum(b_seg)),
                        nobs_a=int(b_seg.size),
                        count_b=int(np.sum(t_seg)),
                        nobs_b=int(t_seg.size),
                        alpha=self.config.alpha,
                    )
                else:
                    seg_test = run_group_comparison(
                        b_seg,
                        t_seg,
                        alpha=self.config.alpha,
                        small_n_threshold=self.config.small_n_warning_threshold,
                        large_n_threshold=self.config.normality_large_n_threshold,
                    )
                b_mean = float(np.mean(b_seg))
                t_mean = float(np.mean(t_seg))
                raw_findings.append(
                    SegmentFinding(
                        dimension=dim,
                        segment_value=str(cat),
                        baseline_n=int(b_seg.size),
                        target_n=int(t_seg.size),
                        baseline_mean=b_mean,
                        target_mean=t_mean,
                        delta=t_mean - b_mean,
                        test_name=seg_test.test_name,
                        raw_p_value=seg_test.p_value,
                    )
                )

        adjusted_findings: list[SegmentFinding] = []
        if raw_findings:
            fdr = adjust_p_values(
                [f.raw_p_value for f in raw_findings],
                alpha=self.config.alpha,
                method=self.config.multitest_method,
            )
            for finding, adj_p, is_sig in zip(
                raw_findings, fdr.adjusted_p_values, fdr.rejected
            ):
                adjusted_findings.append(
                    SegmentFinding(
                        dimension=finding.dimension,
                        segment_value=finding.segment_value,
                        baseline_n=finding.baseline_n,
                        target_n=finding.target_n,
                        baseline_mean=finding.baseline_mean,
                        target_mean=finding.target_mean,
                        delta=finding.delta,
                        test_name=finding.test_name,
                        raw_p_value=finding.raw_p_value,
                        adjusted_p_value=adj_p,
                        is_significant_after_fdr=is_sig,
                    )
                )
            adjusted_findings.sort(
                key=lambda f: (not f.is_significant_after_fdr, -abs(f.delta))
            )

        # Stage 5: Structural causal inference & refutation
        causal_est: CausalEstimateResult | None = None
        refutation: RefutationReport | None = None
        if run_causal:
            b_df["is_target_period"] = 0
            t_df["is_target_period"] = 1
            combined = pd.concat([b_df, t_df], ignore_index=True)

            # Ensure target metric node exists in the graph if user selects a custom column
            graph_for_run = self.causal_graph.copy()
            if metric not in graph_for_run.nodes:
                graph_for_run.add_node(metric)
                graph_for_run.add_edge("is_target_period", metric)
                for conf in ("support_tier", "service", "region", "severity", "case_domain"):
                    if conf in graph_for_run.nodes:
                        graph_for_run.add_edge(conf, metric)

            identified = identify_backdoor_estimand(
                combined,
                graph_for_run,
                treatment="is_target_period",
                outcome=metric,
            )
            causal_est = estimate_causal_effect(
                combined, identified, alpha=self.config.alpha
            )
            refutation = refute_causal_estimate(
                combined,
                identified,
                causal_est,
                bootstrap_samples=self.config.bootstrap_samples,
                random_seed=self.config.random_seed,
            )

        return RCAReport(
            target_metric=metric,
            granularity=granularity,
            baseline_n=len(b_df),
            target_n=len(t_df),
            ks_statistic=float(ks_stat),
            ks_p_value=float(ks_p),
            noise_gate_passed=noise_gate_passed,
            baseline_profile=b_profile,
            target_profile=t_profile,
            global_duration_test=global_duration_test,
            global_rate_test=global_rate_test,
            segment_findings=adjusted_findings,
            held_out_segments=held_out,
            causal_estimate=causal_est,
            refutation_report=refutation,
            dropped_columns=dropped_cols,
        )
