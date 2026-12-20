"""DataFrame boundary validation using Pandera (with strict Pandas fallback)."""

from __future__ import annotations

import pandas as pd

try:
    import pandera.pandas as pa
    from pandera.typing import Series

    HAS_PANDERA = True
except ImportError:  # pragma: no cover - fallback when pandera is not installed
    try:
        import pandera as pa
        from pandera.typing import Series

        HAS_PANDERA = True
    except ImportError:
        pa = None  # type: ignore[assignment]
        Series = object  # type: ignore[assignment,misc]
        HAS_PANDERA = False


class SchemaValidationError(ValueError):
    """Raised when inbound support case telemetry violates the data contract."""


EXTENDED_NUMERIC_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "state_transition_count": (1.0, None),
    "pma_to_wip_loops": (0.0, None),
    "queue_wait_minutes": (0.0, None),
    "wip_minutes": (0.0, None),
    "paa_minutes": (0.0, None),
    "pma_minutes": (0.0, None),
    "sla_target_minutes": (0.0, None),
    "first_response_minutes": (0.0, None),
    "sla_compliance_pct": (0.0, 100.0),
    "csat_score": (1.0, 5.0),
    "engineer_efficiency_score": (0.0, 100.0),
    "engineer_hygiene_score": (0.0, 100.0),
    "engineer_productivity_score": (0.0, 100.0),
}

EXTENDED_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "case_domain",
    "amazon_internal_case",
    "agent_category",
    "current_status",
    "case_state_path",
)

ALLOWED_STATUSES = {"Open", "Queue", "Route", "WIP", "PAA", "PMA", "Resolved"}
ALLOWED_INTERNAL_FLAGS = {"yes", "no"}


if HAS_PANDERA:

    class SupportCaseSchema(pa.DataFrameModel):
        """Pandera DataFrameModel for AWS customer support case telemetry."""

        case_id: Series[str] = pa.Field(unique=True, nullable=False)
        created_at: Series[pd.Timestamp] = pa.Field(nullable=False, coerce=True)
        resolved_at: Series[pd.Timestamp] = pa.Field(nullable=True, coerce=True)
        support_tier: Series[str] = pa.Field(
            isin=["Basic", "Developer", "Business", "Enterprise"], nullable=False
        )
        service: Series[str] = pa.Field(nullable=False)
        region: Series[str] = pa.Field(nullable=False)
        severity: Series[str] = pa.Field(
            isin=["low", "normal", "high", "urgent", "critical"], nullable=False
        )
        root_cause_category: Series[str] = pa.Field(nullable=False)
        handle_time_minutes: Series[float] = pa.Field(ge=0.0, nullable=False, coerce=True)
        sla_breached: Series[int] = pa.Field(isin=[0, 1], nullable=False, coerce=True)

        class Config:
            strict = False
            coerce = True

else:  # pragma: no cover

    class SupportCaseSchema:  # type: ignore[no-redef]
        """Lightweight contract definition when Pandera is unavailable."""

        REQUIRED_COLUMNS = (
            "case_id",
            "created_at",
            "resolved_at",
            "support_tier",
            "service",
            "region",
            "severity",
            "root_cause_category",
            "handle_time_minutes",
            "sla_breached",
        )
        ALLOWED_TIERS = {"Basic", "Developer", "Business", "Enterprise"}
        ALLOWED_SEVERITIES = {"low", "normal", "high", "urgent", "critical"}


def validate_support_cases(
    df: pd.DataFrame,
    require_extended_columns: bool = False,
) -> pd.DataFrame:
    """Validate and normalize an inbound support case DataFrame."""
    if df.empty:
        raise SchemaValidationError("Input DataFrame is empty.")

    if HAS_PANDERA:
        try:
            validated = SupportCaseSchema.validate(df, lazy=True)
        except Exception as exc:
            raise SchemaValidationError(f"Pandera schema validation failed: {exc}") from exc
    else:
        validated = df.copy()
        missing = [c for c in SupportCaseSchema.REQUIRED_COLUMNS if c not in validated.columns]
        if missing:
            raise SchemaValidationError(f"Missing required columns: {missing}")

        if validated["case_id"].isna().any() or not validated["case_id"].is_unique:
            raise SchemaValidationError("Column 'case_id' must be non-null and unique.")

        validated["created_at"] = pd.to_datetime(validated["created_at"], errors="raise")
        validated["resolved_at"] = pd.to_datetime(validated["resolved_at"], errors="coerce")
        validated["handle_time_minutes"] = pd.to_numeric(
            validated["handle_time_minutes"], errors="raise"
        ).astype(float)
        validated["sla_breached"] = pd.to_numeric(
            validated["sla_breached"], errors="raise"
        ).astype(int)

        if (validated["handle_time_minutes"] < 0).any():
            raise SchemaValidationError("Column 'handle_time_minutes' cannot be negative.")
        if not set(validated["sla_breached"].unique()).issubset({0, 1}):
            raise SchemaValidationError("Column 'sla_breached' must contain only 0 or 1.")
        if not set(validated["support_tier"].unique()).issubset(SupportCaseSchema.ALLOWED_TIERS):
            raise SchemaValidationError("Invalid value found in 'support_tier'.")
        if not set(validated["severity"].unique()).issubset(SupportCaseSchema.ALLOWED_SEVERITIES):
            raise SchemaValidationError("Invalid value found in 'severity'.")

    if require_extended_columns:
        expected_ext = list(EXTENDED_CATEGORICAL_COLUMNS) + list(EXTENDED_NUMERIC_BOUNDS.keys())
        missing_ext = [c for c in expected_ext if c not in validated.columns]
        if missing_ext:
            raise SchemaValidationError(f"Missing extended AWS support columns: {missing_ext}")

    # Validate extended columns whenever present
    for col in EXTENDED_CATEGORICAL_COLUMNS:
        if col in validated.columns and validated[col].isna().any():
            raise SchemaValidationError(f"Column '{col}' contains null values.")

    if "amazon_internal_case" in validated.columns:
        flags = set(validated["amazon_internal_case"].astype(str).str.lower().unique())
        if not flags.issubset(ALLOWED_INTERNAL_FLAGS):
            raise SchemaValidationError(
                f"Column 'amazon_internal_case' must be yes/no, got {flags}."
            )

    if "current_status" in validated.columns:
        statuses = set(validated["current_status"].astype(str).unique())
        if not statuses.issubset(ALLOWED_STATUSES):
            raise SchemaValidationError(
                f"Invalid values in 'current_status': {statuses - ALLOWED_STATUSES}"
            )

    for col, (low, high) in EXTENDED_NUMERIC_BOUNDS.items():
        if col not in validated.columns:
            continue
        series = pd.to_numeric(validated[col], errors="raise")
        validated[col] = series
        if low is not None and (series.dropna() < low).any():
            raise SchemaValidationError(f"Column '{col}' contains values below {low}.")
        if high is not None and (series.dropna() > high).any():
            raise SchemaValidationError(f"Column '{col}' contains values above {high}.")

    return validated
