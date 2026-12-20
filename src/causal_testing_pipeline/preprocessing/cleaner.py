"""Automatic preprocessing and period-bucketing helpers for AWS support case logs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

DEFAULT_DROP_COLUMNS: tuple[str, ...] = ("first_agent_login", "last_agent_login")

TIMESTAMP_ALIASES: dict[str, str] = {
    "creation_time": "created_at",
    "resolution_time": "resolved_at",
}

NUMERIC_KPI_COLUMNS: tuple[str, ...] = (
    "handle_time_minutes",
    "sla_breached",
    "sla_compliance_pct",
    "first_response_minutes",
    "csat_score",
    "engineer_efficiency_score",
    "engineer_hygiene_score",
    "engineer_productivity_score",
    "queue_wait_minutes",
    "wip_minutes",
    "paa_minutes",
    "pma_minutes",
    "state_transition_count",
    "pma_to_wip_loops",
)


@dataclass(frozen=True)
class PeriodWindow:
    """Represents a selectable Weekly, Monthly, or Yearly time window."""

    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    case_count: int


def preprocess_support_cases(
    df: pd.DataFrame,
    drop_columns: tuple[str, ...] | list[str] = DEFAULT_DROP_COLUMNS,
) -> pd.DataFrame:
    """Automatically clean raw AWS support case logs for pipeline ingestion.

    - Drops non-required agent login columns (`first_agent_login`, `last_agent_login`).
    - Normalizes `creation_time` -> `created_at` and `resolution_time` -> `resolved_at`.
    - Parses timestamp columns and normalizes binary string flags (`amazon_internal_case`).
    """
    cleaned = df.copy()

    cols_to_drop = [col for col in drop_columns if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    rename_map = {
        src: dst
        for src, dst in TIMESTAMP_ALIASES.items()
        if src in cleaned.columns and dst not in cleaned.columns
    }
    if rename_map:
        cleaned = cleaned.rename(columns=rename_map)

    if "created_at" in cleaned.columns:
        cleaned["created_at"] = pd.to_datetime(cleaned["created_at"], errors="coerce")
    if "resolved_at" in cleaned.columns:
        cleaned["resolved_at"] = pd.to_datetime(cleaned["resolved_at"], errors="coerce")

    if "amazon_internal_case" in cleaned.columns:
        cleaned["amazon_internal_case"] = (
            cleaned["amazon_internal_case"].astype(str).str.strip().str.lower()
        )

    return cleaned


def get_available_periods(
    df: pd.DataFrame,
    granularity: Literal["weekly", "monthly", "yearly"] = "monthly",
    timestamp_col: str = "resolved_at",
) -> list[PeriodWindow]:
    """Extract sorted, non-empty Weekly, Monthly, or Yearly period windows from a DataFrame."""
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")

    ts = pd.to_datetime(df[timestamp_col], errors="coerce").dropna()
    if ts.empty:
        return []

    freq_map = {"weekly": "W-MON", "monthly": "M", "yearly": "Y"}
    if granularity not in freq_map:
        raise ValueError(f"Unsupported granularity '{granularity}'. Choose weekly, monthly, or yearly.")

    if granularity == "weekly":
        periods = ts.dt.to_period("W-SUN")
        fmt = lambda p: f"{p.start_time.strftime('%Y-%m-%d')} (W{p.start_time.isocalendar().week:02d})"
    elif granularity == "monthly":
        periods = ts.dt.to_period("M")
        fmt = lambda p: p.strftime("%Y-%m")
    else:
        periods = ts.dt.to_period("Y")
        fmt = lambda p: p.strftime("%Y")

    counts = periods.value_counts().sort_index()
    windows: list[PeriodWindow] = []
    for period_obj, cnt in counts.items():
        start = period_obj.start_time.normalize()
        end = (period_obj.end_time + pd.Timedelta(seconds=1)).normalize()
        windows.append(
            PeriodWindow(
                label=fmt(period_obj),
                start=start,
                end=end,
                case_count=int(cnt),
            )
        )
    return windows
