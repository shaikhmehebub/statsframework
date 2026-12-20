# Statistical Impact Assessment & Causal RCA Pipeline

A production-ready Python pipeline and **interactive Streamlit UI dashboard** for **period-over-period KPI root cause analysis** (Weekly, Monthly, or Yearly) on variable-volume customer support telemetry (such as 160k+ AWS Customer Support case records).

## Architecture

1. **Automatic Preprocessing (`preprocessing/`)**
   - Automatically drops non-required login columns (`first_agent_login`, `last_agent_login`), normalizes `creation_time` → `created_at` and `resolution_time` → `resolved_at`, and extracts selectable **Weekly**, **Monthly**, or **Yearly** windows.
2. **Data & Runtime Contracts (`contracts/`)**
   - **Pydantic v2** runtime configuration (`PipelineConfig`) with YAML loading.
   - **Pandera** `DataFrameModel` (`SupportCaseSchema`) validating all AWS support dimensions (`support_tier`, `service`, `region`, `severity`, `root_cause_category`, `case_domain`, `amazon_internal_case`, `agent_category`), case-flow state columns, Customer SLA metrics, CSAT, and Engineer Efficiency/Hygiene/Productivity scores.
3. **Descriptive Profiling (`descriptive/`)**
   - Arithmetic mean, sample median, trimmed mean, variance, standard deviation, IQR, normalized MAD (`1.4826 * MAD`), skewness, excess kurtosis, and heavy-tail detection.
4. **Automated Statistical Decision Tree (`hypothesis_testing/`)**
   - Pre-screens sample sizes (`n >= 30` segment floor), normality (`Shapiro-Wilk` for `8 <= n < 500`, `D'Agostino-Pearson` for `n >= 500`), and variance homogeneity (`Levene` / `Bartlett`).
   - Dynamically routes comparisons to **1-sample Z/t-test**, **Two-Proportion Z-test**, **Student's t-test**, **Welch's t-test**, **Mann-Whitney U**, **One-Way ANOVA**, **Kruskal-Wallis H**, or **Chi-Square / Fisher's Exact**.
5. **Multiple Testing Correction (`corrections/`)**
   - Controls False Discovery Rate across sliced dimensions using **Benjamini-Hochberg (`fdr_bh`)**, `fdr_by`, or `holm-sidak`.
6. **Structural Causal Inference & Refutation (`causal/`)**
   - **DoWhy** DAG identification, back-door ATE estimation, and automated refutation (**placebo treatment**, **random common cause**, **bootstrap**), with a deterministic NetworkX + Statsmodels fallback.
7. **Interactive UI Dashboard (`ui/dashboard.py`)**
   - Select **Weekly**, **Monthly**, or **Yearly** analysis → pick **two periods** → select any **target metric** (`handle_time_minutes`, `csat_score`, `sla_breached`, `sla_compliance_pct`, `engineer_efficiency_score`, etc.) → inspect interactive charts, FDR-adjusted segment drivers, descriptive stats, causal ATE, and case-flow transitions.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

### Launch the UI Dashboard

Place your dataset at `data/aws_support_sample_dataset.csv` (or upload it directly in the sidebar), then run:

```bash
streamlit run ui/dashboard.py
```

### Programmatic Usage

```python
import pandas as pd
from causal_testing_pipeline import CausalRCAPipeline

df = pd.read_csv("data/aws_support_sample_dataset.csv")
pipeline = CausalRCAPipeline.from_yaml(
    "config/default_config.yaml",
    graph_path="config/causal_graph.gml",
)

report = pipeline.run(
    df,
    baseline_start="2026-01-01",
    baseline_end="2026-02-01",
    target_start="2026-09-01",
    target_end="2026-10-01",
    target_metric="csat_score",
    granularity="monthly",
)

print(f"Baseline n={report.baseline_n}, Target n={report.target_n}")
print(f"Global test: {report.global_duration_test.test_name} (p={report.global_duration_test.p_value:.4g})")
```
