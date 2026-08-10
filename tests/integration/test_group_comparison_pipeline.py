"""
Integration tests for group comparison (issue #31).
All tests use FakeLLMClient — no real API calls.
"""
import json
from pathlib import Path

import pytest

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
GROUP_CSV = str(FIXTURES_DIR / "group_comparison_data.csv")

_GROUP_RESPONSES = [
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
            {"type": "text", "text": "Comparing groups."},
            {"type": "tool_use", "id": "tu_002", "name": "group_comparison", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Analysis complete."}],
    },
]


def _make_llm() -> FakeLLMClient:
    return FakeLLMClient(responses=_GROUP_RESPONSES)


class TestGroupComparisonChartGeneration:
    def test_boxplot_png_created(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        charts = list((tmp_path / "charts").glob("*_by_*.png"))
        assert charts, "expected at least one grouped boxplot PNG"

    def test_chart_referenced_in_report(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "order_value_by_segment.png" in content


class TestGroupComparisonSection:
    def test_section_populated(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Group Comparisons")[1].split("## Feature Engineering")[0]
        assert "_No valid numeric/categorical pairs" not in section
        assert "_Not yet analyzed" not in section

    def test_eta_squared_comparison_named(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Group Comparisons")[1].split("## Feature Engineering")[0]
        assert "order_value" in section
        assert "segment" in section
        assert "enterprise" in section
        assert "η²" in section

    def test_cliffs_delta_comparison_named(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Group Comparisons")[1].split("## Feature Engineering")[0]
        assert "returned" in section
        assert "Cliff" in section


class TestAggregateOnlyGroupComparison:
    def test_trace_has_no_raw_rows(self, tmp_path):
        run_agent(
            csv_path=GROUP_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [
            json.loads(l) for l in lines
            if json.loads(l).get("tool_name") == "group_comparison"
        ]
        assert len(entries) == 1
        output = entries[0]["tool_output"]
        assert "row_values" not in output
        for comp in output.get("comparisons", []):
            for g in comp["groups"]:
                assert "values" not in g
