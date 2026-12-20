"""Interactive Streamlit UI Dashboard for Period-over-Period Statistical & Causal RCA."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from causal_testing_pipeline import (
    NUMERIC_KPI_COLUMNS,
    CausalRCAPipeline,
    get_available_periods,
    preprocess_support_cases,
)
from causal_testing_pipeline.contracts.config_schema import PipelineConfig

st.set_page_config(
    page_title="Statistical & Causal RCA Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Statistical Impact Assessment & Causal RCA Dashboard")
st.caption(
    "Automatic period-over-period root cause analysis with parametric/non-parametric "
    "hypothesis testing, FDR correction, and back-door causal inference."
)


@st.cache_data(show_spinner="Loading and preprocessing dataset...")
def load_and_preprocess(file_bytes_or_path: str | bytes, is_parquet: bool = False) -> pd.DataFrame:
    if isinstance(file_bytes_or_path, str):
        path = Path(file_bytes_or_path)
        raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    else:
        import io

        buf = io.BytesIO(file_bytes_or_path)
        raw = pd.read_parquet(buf) if is_parquet else pd.read_csv(buf)
    return preprocess_support_cases(raw)


with st.sidebar:
    st.header("1. Dataset & Pipeline Setup")
    uploaded = st.file_uploader(
        "Upload AWS Support Dataset (CSV or Parquet)",
        type=["csv", "parquet"],
    )
    default_path = st.text_input(
        "Or local dataset path",
        value="data/aws_support_sample_dataset.csv",
    )

    df_clean: pd.DataFrame | None = None
    load_error: str | None = None
    try:
        if uploaded is not None:
            is_pq = uploaded.name.lower().endswith(".parquet")
            df_clean = load_and_preprocess(uploaded.getvalue(), is_parquet=is_pq)
        elif Path(default_path).exists():
            df_clean = load_and_preprocess(default_path)
    except Exception as exc:
        load_error = str(exc)

    if load_error:
        st.error(f"Failed to load dataset: {load_error}")
    elif df_clean is None:
        st.info("Upload a CSV/Parquet file or place your dataset at `data/aws_support_sample_dataset.csv`.")

    st.divider()
    st.header("2. Statistical Settings")
    alpha = st.slider("Significance Level (α)", min_value=0.01, max_value=0.10, value=0.05, step=0.01)
    min_n = st.number_input("Minimum Segment Sample Size", min_value=10, max_value=200, value=30, step=5)
    multitest_method = st.selectbox(
        "Multiple Testing Correction",
        options=["fdr_bh", "fdr_by", "holm-sidak", "bonferroni"],
        index=0,
    )
    run_causal = st.checkbox("Run Causal Inference & Refutation", value=True)


if df_clean is None:
    st.stop()

st.success(
    f"Loaded **{len(df_clean):,}** support cases ({len(df_clean.columns)} preprocessed columns). "
    "`first_agent_login` & `last_agent_login` are automatically excluded."
)

# --- Main Selection Controls: Granularity -> Two Periods -> Target Metric ---
col_g, col_p1, col_p2, col_m = st.columns([1, 1.3, 1.3, 1.4])

with col_g:
    granularity = st.selectbox(
        "Analysis Granularity",
        options=["monthly", "weekly", "yearly"],
        format_func=lambda x: x.capitalize(),
        index=0,
    )

ts_col = "resolved_at" if "resolved_at" in df_clean.columns and df_clean["resolved_at"].notna().any() else "created_at"
periods = get_available_periods(df_clean, granularity=granularity, timestamp_col=ts_col)

if len(periods) < 2:
    st.warning(
        f"Need at least 2 distinct {granularity} periods in `{ts_col}` to compare. "
        f"Found {len(periods)}."
    )
    st.stop()

period_labels = [f"{p.label} ({p.case_count:,} cases)" for p in periods]
default_p2_idx = len(periods) - 1

with col_p1:
    p1_idx = st.selectbox(
        "Period 1 (Baseline)",
        options=list(range(len(periods))),
        format_func=lambda i: period_labels[i],
        index=0,
    )

with col_p2:
    p2_idx = st.selectbox(
        "Period 2 (Target)",
        options=list(range(len(periods))),
        format_func=lambda i: period_labels[i],
        index=default_p2_idx,
    )

available_metrics = [c for c in NUMERIC_KPI_COLUMNS if c in df_clean.columns]
if not available_metrics:
    available_metrics = list(df_clean.select_dtypes(include="number").columns)

with col_m:
    target_metric = st.selectbox(
        "Target Metric Name",
        options=available_metrics,
        index=0,
    )

if p1_idx == p2_idx:
    st.warning("Select two different periods to run period-over-period comparison.")
    st.stop()

run_clicked = st.button("🚀 Run Automated RCA Pipeline", type="primary", width="stretch")

if not run_clicked and "last_report" not in st.session_state:
    st.info("Choose **Weekly / Monthly / Yearly**, pick two periods and a target metric, then click **Run Automated RCA Pipeline**.")
    st.stop()

if run_clicked:
    p1 = periods[p1_idx]
    p2 = periods[p2_idx]

    cfg_path = Path("config/default_config.yaml")
    graph_path = Path("config/causal_graph.gml")
    if cfg_path.exists():
        cfg = PipelineConfig.from_yaml(cfg_path)
    else:
        cfg = PipelineConfig()

    cfg.alpha = float(alpha)
    cfg.min_sample_size = int(min_n)
    cfg.multitest_method = multitest_method  # type: ignore[assignment]
    cfg.duration_metric = target_metric

    pipeline = (
        CausalRCAPipeline.from_yaml(cfg_path, graph_path=graph_path)
        if cfg_path.exists() and graph_path.exists()
        else CausalRCAPipeline(config=cfg)
    )
    pipeline.config = cfg

    with st.spinner("Running 5-stage statistical & causal RCA..."):
        try:
            report = pipeline.run(
                df_clean,
                baseline_start=p1.start,
                baseline_end=p1.end,
                target_start=p2.start,
                target_end=p2.end,
                target_metric=target_metric,
                granularity=granularity,  # type: ignore[arg-type]
                run_causal=run_causal,
            )
            st.session_state["last_report"] = report
            st.session_state["last_periods"] = (p1, p2)
        except Exception as exc:
            st.error(f"Pipeline execution failed: {exc}")
            st.stop()

report = st.session_state["last_report"]
p1, p2 = st.session_state["last_periods"]

# --- Executive KPI Summary ---
st.subheader(f"Results: `{report.target_metric}` ({p1.label} → {p2.label})")

mean_delta = report.target_profile.mean - report.baseline_profile.mean
pct_delta = (mean_delta / report.baseline_profile.mean * 100.0) if report.baseline_profile.mean else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Baseline Cases (P1)", f"{report.baseline_n:,}", help=p1.label)
k2.metric("Target Cases (P2)", f"{report.target_n:,}", f"{report.target_n - report.baseline_n:+,} cases")
k3.metric(
    f"Mean {report.target_metric}",
    f"{report.target_profile.mean:.2f}",
    f"{mean_delta:+.2f} ({pct_delta:+.1f}%)",
    delta_color="inverse" if "handle_time" in report.target_metric or "breach" in report.target_metric else "normal",
)
k4.metric(
    "Noise Gate (K-S Test)",
    "PASSED" if report.noise_gate_passed else "NOISE",
    f"p={report.ks_p_value:.3g}",
)
if report.causal_estimate:
    k5.metric(
        "Causal Period ATE",
        f"{report.causal_estimate.ate:+.2f}",
        f"p={report.causal_estimate.p_value:.3g}",
    )
else:
    k5.metric(
        "Global Test",
        report.global_duration_test.test_name,
        f"p={report.global_duration_test.p_value:.3g}",
    )

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Segment Root Causes",
        "📈 Distribution & Descriptive Stats",
        "🧬 Causal Inference & Refutation",
        "🔄 Case Flow & State Transitions",
    ]
)

with tab1:
    sig_findings = [s for s in report.segment_findings if s.is_significant_after_fdr]
    st.markdown(
        f"**{len(sig_findings)}** statistically significant segment drivers found "
        f"(out of {len(report.segment_findings)} tested, {multitest_method.upper()} adjusted at α={alpha})."
    )

    if report.segment_findings:
        seg_df = pd.DataFrame(
            [
                {
                    "Dimension": s.dimension,
                    "Segment": s.segment_value,
                    "Label": f"{s.dimension}={s.segment_value}",
                    "P1 n": s.baseline_n,
                    "P2 n": s.target_n,
                    "P1 Mean": round(s.baseline_mean, 3),
                    "P2 Mean": round(s.target_mean, 3),
                    "Delta": round(s.delta, 3),
                    "Test": s.test_name,
                    "Raw p-value": s.raw_p_value,
                    "Adjusted p-value": s.adjusted_p_value,
                    "Significant (FDR)": s.is_significant_after_fdr,
                }
                for s in report.segment_findings
            ]
        )

        top_plot = seg_df[seg_df["Significant (FDR)"]].head(12)
        if not top_plot.empty:
            fig = px.bar(
                top_plot.sort_values("Delta"),
                x="Delta",
                y="Label",
                color="Dimension",
                orientation="h",
                title=f"Top FDR-Significant Drivers of {report.target_metric} Change",
                hover_data=["P1 n", "P2 n", "P1 Mean", "P2 Mean", "Test", "Adjusted p-value"],
            )
            st.plotly_chart(fig, width="stretch")

        st.dataframe(seg_df.drop(columns=["Label"]), width="stretch", hide_index=True)

    if report.held_out_segments:
        with st.expander(f"Held-out Sparse Segments (n < {min_n}): {len(report.held_out_segments)}"):
            st.write(report.held_out_segments)

with tab2:
    b_sub = df_clean[(df_clean[ts_col] >= p1.start) & (df_clean[ts_col] < p1.end)][[report.target_metric]].copy()
    b_sub["Period"] = p1.label
    t_sub = df_clean[(df_clean[ts_col] >= p2.start) & (df_clean[ts_col] < p2.end)][[report.target_metric]].copy()
    t_sub["Period"] = p2.label
    dist_df = pd.concat([b_sub, t_sub], ignore_index=True).dropna()

    fig_hist = px.histogram(
        dist_df,
        x=report.target_metric,
        color="Period",
        barmode="overlay",
        histnorm="probability density",
        nbins=40,
        opacity=0.6,
        title=f"Distribution Comparison: {report.target_metric}",
    )
    st.plotly_chart(fig_hist, width="stretch")

    bp = report.baseline_profile
    tp = report.target_profile
    prof_df = pd.DataFrame(
        {
            "Statistic": [
                "Count (n)",
                "Mean",
                "Median",
                "Trimmed Mean (10%)",
                "Std Dev",
                "Variance",
                "IQR",
                "Normalized MAD",
                "Skewness",
                "Excess Kurtosis",
                "Heavy-Tailed?",
                "IQR Outlier Count",
            ],
            p1.label: [
                bp.n,
                round(bp.mean, 3),
                round(bp.median, 3),
                round(bp.trimmed_mean, 3),
                round(bp.std, 3),
                round(bp.variance, 3),
                round(bp.iqr, 3),
                round(bp.mad_normalized, 3),
                round(bp.skewness, 3),
                round(bp.excess_kurtosis, 3),
                bp.is_heavy_tailed,
                bp.iqr_outlier_count,
            ],
            p2.label: [
                tp.n,
                round(tp.mean, 3),
                round(tp.median, 3),
                round(tp.trimmed_mean, 3),
                round(tp.std, 3),
                round(tp.variance, 3),
                round(tp.iqr, 3),
                round(tp.mad_normalized, 3),
                round(tp.skewness, 3),
                round(tp.excess_kurtosis, 3),
                tp.is_heavy_tailed,
                tp.iqr_outlier_count,
            ],
        }
    )
    st.dataframe(prof_df, width="stretch", hide_index=True)

with tab3:
    if report.causal_estimate is None:
        st.info("Causal inference was disabled for this run.")
    else:
        ce = report.causal_estimate
        c1, c2, c3 = st.columns(3)
        c1.metric("Causal Period ATE", f"{ce.ate:+.3f}")
        c2.metric("95% Confidence Interval", f"[{ce.ci_lower:+.3f}, {ce.ci_upper:+.3f}]")
        c3.metric("Backend", ce.backend)
        st.write("**Back-door Adjustment Set (Confounders):**", ce.adjustment_set)

        if report.refutation_report:
            rr = report.refutation_report
            ref_df = pd.DataFrame(
                [
                    {
                        "Refutation Check": "Placebo Treatment",
                        "Estimated ATE": round(rr.placebo_ate, 4),
                        "Bootstrap SD": None,
                        "Passed": rr.placebo_passed,
                    },
                    {
                        "Refutation Check": "Random Common Cause",
                        "Estimated ATE": round(rr.random_common_cause_ate, 4),
                        "Bootstrap SD": None,
                        "Passed": rr.random_common_cause_passed,
                    },
                    {
                        "Refutation Check": "Bootstrap Resampling",
                        "Estimated ATE": round(rr.bootstrap_mean_ate, 4),
                        "Bootstrap SD": round(rr.bootstrap_std_ate, 4),
                        "Passed": True,
                    },
                ]
            )
            st.dataframe(ref_df, width="stretch", hide_index=True)

with tab4:
    if "current_status" in df_clean.columns:
        b_flow = df_clean[(df_clean[ts_col] >= p1.start) & (df_clean[ts_col] < p1.end)].copy()
        t_flow = df_clean[(df_clean[ts_col] >= p2.start) & (df_clean[ts_col] < p2.end)].copy()
        b_flow["Period"] = p1.label
        t_flow["Period"] = p2.label
        flow_df = pd.concat([b_flow, t_flow], ignore_index=True)

        status_counts = (
            flow_df.groupby(["Period", "current_status"])["case_id"]
            .count()
            .reset_index(name="Cases")
        )
        fig_flow = px.bar(
            status_counts,
            x="current_status",
            y="Cases",
            color="Period",
            barmode="group",
            title="Case Status Mix Across Selected Periods",
        )
        st.plotly_chart(fig_flow, width="stretch")

        state_cols = [
            c
            for c in [
                "queue_wait_minutes",
                "wip_minutes",
                "paa_minutes",
                "pma_minutes",
                "state_transition_count",
                "pma_to_wip_loops",
            ]
            if c in flow_df.columns
        ]
        if state_cols:
            summary_flow = flow_df.groupby("Period")[state_cols].mean().round(2).T
            st.dataframe(summary_flow, width="stretch")
    else:
        st.info("Case flow columns (`current_status`, `case_state_path`) not present in this dataset.")
