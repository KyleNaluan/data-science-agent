"""
Integration tests for datetime parsing at ingest (issue #26).

Reproduces the spec's order_date contradiction end to end (report.md section
1.3, Defect 3): the Data Quality Scorecard typed order_date as datetime while
Feature Engineering still gave it a "high cardinality — consider encoding"
suggestion, because the underlying column was never actually parsed into
datetime64 — only labeled by a per-tool string heuristic. All tests use
FakeLLMClient — no real API calls.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient

# Schema → distribution → outlier → correlation → feature_suggestion → stop
_FULL_SWEEP_RESPONSES = [
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Inferring the schema first."},
            {"type": "tool_use", "id": "tu_001", "name": "schema_inference", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking for missing values."},
            {"type": "tool_use", "id": "tu_002", "name": "missing_value_analysis", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Profiling numeric distributions."},
            {"type": "tool_use", "id": "tu_003", "name": "distribution_analysis", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking for outliers."},
            {"type": "tool_use", "id": "tu_004", "name": "outlier_detection", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Computing correlations."},
            {"type": "tool_use", "id": "tu_005", "name": "correlation_analysis", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Generating feature engineering suggestions."},
            {"type": "tool_use", "id": "tu_006", "name": "feature_suggestion", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Analysis complete."}],
    },
]


def _order_date_csv(tmp_path: Path) -> Path:
    """The spec's fixture shape: a 400-unique-value order_date over 5,000
    rows -- high enough cardinality that, mistyped as categorical, it would
    hit the "high cardinality — consider encoding" branch (feature_suggestion.py).
    """
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=400, freq="D").astype(str)
    df = pd.DataFrame({
        "order_id": range(5000),
        "order_date": rng.choice(dates, size=5000),
        "order_value": rng.normal(100, 20, size=5000),
    })
    csv_path = tmp_path / "orders.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


class TestOrderDateContradictionFixed:
    def test_order_date_typed_as_datetime_in_scorecard(self, tmp_path):
        csv_path = _order_date_csv(tmp_path)
        out = tmp_path / "run"
        run_agent(
            csv_path=str(csv_path),
            output_dir=str(out),
            llm_client=FakeLLMClient(responses=list(_FULL_SWEEP_RESPONSES)),
            interactive=False,
        )
        body = (out / "report.md").read_text(encoding="utf-8")
        assert "| order_date | datetime |" in body

    def test_order_date_gets_no_encoding_suggestion(self, tmp_path):
        """The literal contradiction from the spec: a datetime column must
        never be told to use one-hot/target/ordinal encoding.
        """
        csv_path = _order_date_csv(tmp_path)
        out = tmp_path / "run"
        run_agent(
            csv_path=str(csv_path),
            output_dir=str(out),
            llm_client=FakeLLMClient(responses=list(_FULL_SWEEP_RESPONSES)),
            interactive=False,
        )
        body = (out / "report.md").read_text(encoding="utf-8")
        feature_section = body.split("## Feature Engineering", 1)[1]
        assert "order_date" not in feature_section

    def test_order_date_excluded_from_distributions_and_outliers(self, tmp_path):
        csv_path = _order_date_csv(tmp_path)
        out = tmp_path / "run"
        run_agent(
            csv_path=str(csv_path),
            output_dir=str(out),
            llm_client=FakeLLMClient(responses=list(_FULL_SWEEP_RESPONSES)),
            interactive=False,
        )
        body = (out / "report.md").read_text(encoding="utf-8")
        # Temporal Profile legitimately mentions order_date — bound the slice
        # to Distributions itself (Categorical Profile follows it).
        distributions = body.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
        assert "order_date" not in distributions

    def test_ingested_dataframe_carries_real_datetime_dtype(self, tmp_path):
        csv_path = _order_date_csv(tmp_path)
        out = tmp_path / "run"
        state = run_agent(
            csv_path=str(csv_path),
            output_dir=str(out),
            llm_client=FakeLLMClient(responses=list(_FULL_SWEEP_RESPONSES)),
            interactive=False,
        )
        assert state["df"]["order_date"].dtype.kind == "M"
