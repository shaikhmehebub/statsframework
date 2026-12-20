"""Automated statistical impact assessment and causal RCA pipeline."""

from causal_testing_pipeline.contracts.config_schema import PipelineConfig
from causal_testing_pipeline.contracts.data_schema import SupportCaseSchema, validate_support_cases
from causal_testing_pipeline.orchestrator import CausalRCAPipeline, RCAReport, SegmentFinding
from causal_testing_pipeline.preprocessing.cleaner import (
    NUMERIC_KPI_COLUMNS,
    PeriodWindow,
    get_available_periods,
    preprocess_support_cases,
)

__all__ = [
    "CausalRCAPipeline",
    "NUMERIC_KPI_COLUMNS",
    "PeriodWindow",
    "PipelineConfig",
    "RCAReport",
    "SegmentFinding",
    "SupportCaseSchema",
    "get_available_periods",
    "preprocess_support_cases",
    "validate_support_cases",
]
