"""
Integration tests for temporal profiling (issue #30).
All tests use FakeLLMClient — no real API calls.
"""
import json
from pathlib import Path

import pytest

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
TEMPORAL_CSV = str(FIXTURES_DIR / "temporal_data.csv")

_TEMPORAL_RESPONSES = [
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Running schema inference."},
            {"type": "tool_use", "id": "tu_001", "name": "schema_inference", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Profiling temporal columns."},
            {"type": "tool_use", "id": "tu_002", "name": "temporal_profile", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Analysis complete."}],
    },
]


def _make_llm() -> FakeLLMClient:
    return FakeLLMClient(responses=_TEMPORAL_RESPONSES)


class TestTemporalProfileSection:
    def test_section_populated(self, tmp_path):
        run_agent(
            csv_path=TEMPORAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Temporal Profile")[1].split("## Correlations")[0]
        assert "_No datetime columns found" not in section
        assert "_Not yet analyzed" not in section

    def test_gap_and_trend_named_in_report(self, tmp_path):
        run_agent(
            csv_path=TEMPORAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Temporal Profile")[1].split("## Correlations")[0]
        assert "order_date" in section
        assert "gap" in section.lower()
        assert "increasing" in section.lower()

    def test_ingest_parses_the_column_to_real_datetime64(self, tmp_path):
        """B2 (issue #26) precondition: the column must already be datetime64
        by the time temporal_profile runs, not just labeled by a heuristic."""
        state = run_agent(
            csv_path=TEMPORAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        assert str(state["df"]["order_date"].dtype).startswith("datetime64")


class TestAggregateOnlyTemporal:
    def test_trace_has_no_raw_rows(self, tmp_path):
        run_agent(
            csv_path=TEMPORAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [
            json.loads(l) for l in lines
            if json.loads(l).get("tool_name") == "temporal_profile"
        ]
        assert len(entries) == 1
        output = entries[0]["tool_output"]
        assert "row_values" not in output
        assert "raw_data" not in output
        for col in output.get("columns", []):
            assert "row_values" not in col
