"""Pydantic v2 runtime configuration contracts for the RCA pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class PipelineConfig(BaseModel):
    """Runtime configuration validated at pipeline startup."""

    alpha: float = Field(default=0.05, gt=0.0, lt=1.0, description="Significance threshold.")
    min_sample_size: int = Field(
        default=30, ge=2, description="Minimum observations required per segment/period."
    )
    normality_large_n_threshold: int = Field(
        default=500,
        ge=50,
        description="Sample size above which D'Agostino-Pearson replaces Shapiro-Wilk.",
    )
    small_n_warning_threshold: int = Field(
        default=8, ge=2, description="Sample size below which normality tests lack power."
    )
    trimmed_mean_proportion: float = Field(
        default=0.1, ge=0.0, lt=0.5, description="Proportion trimmed from each tail."
    )
    multitest_method: Literal["fdr_bh", "fdr_by", "holm-sidak", "bonferroni", "holm"] = Field(
        default="fdr_bh", description="Multiple testing correction method."
    )
    random_seed: int = Field(default=42, ge=0, description="Seed for deterministic execution.")
    bootstrap_samples: int = Field(
        default=100, ge=10, description="Number of bootstrap iterations for refutation."
    )
    dimensions: list[str] = Field(
        default_factory=lambda: [
            "support_tier",
            "service",
            "region",
            "root_cause_category",
            "case_domain",
            "amazon_internal_case",
            "severity",
        ]
    )
    drop_columns: list[str] = Field(
        default_factory=lambda: ["first_agent_login", "last_agent_login"]
    )
    timestamp_column: str = Field(default="created_at")
    completion_timestamp_column: str = Field(default="resolved_at")
    duration_metric: str = Field(default="handle_time_minutes")
    rate_metric: str = Field(default="sla_breached")
    volume_metric: str = Field(default="case_id")

    @field_validator("dimensions")
    @classmethod
    def _non_empty_dimensions(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("At least one dimensional attribute must be configured.")
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load and validate configuration from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        merged: dict = {}
        merged.update(raw.get("pipeline", {}))
        if "preprocessing" in raw and "drop_columns" in raw["preprocessing"]:
            merged["drop_columns"] = raw["preprocessing"]["drop_columns"]
        if "periods" in raw:
            merged["timestamp_column"] = raw["periods"].get(
                "timestamp_column", merged.get("timestamp_column", "created_at")
            )
            merged["completion_timestamp_column"] = raw["periods"].get(
                "completion_timestamp_column",
                merged.get("completion_timestamp_column", "resolved_at"),
            )
        if "dimensions" in raw:
            merged["dimensions"] = raw["dimensions"]
        if "kpis" in raw:
            merged["duration_metric"] = raw["kpis"].get("duration_metric", "handle_time_minutes")
            merged["rate_metric"] = raw["kpis"].get("rate_metric", "sla_breached")
            merged["volume_metric"] = raw["kpis"].get("volume_metric", "case_id")
        if "causal" in raw and "bootstrap_samples" in raw["causal"]:
            merged["bootstrap_samples"] = raw["causal"]["bootstrap_samples"]
        return cls(**merged)
