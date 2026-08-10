"""
Integration tests for categorical profiling (issue #29).
All tests use FakeLLMClient — no real API calls.
"""
import json
from pathlib import Path

import pytest

from ds_agent.cli import run_agent
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
CATEGORICAL_CSV = str(FIXTURES_DIR / "categorical_data.csv")

# The sweep (Phase A) now runs every default tool automatically, so
# these tests only need Phase B to end without proposing a follow-up.
_make_llm = no_investigation_llm


class TestCategoricalProfileSection:
    def test_section_populated(self, tmp_path):
        run_agent(
            csv_path=CATEGORICAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Categorical Profile")[1].split("## Temporal Profile")[0]
        assert "_No categorical columns found" not in section
        assert "_Not yet analyzed" not in section

    def test_imbalanced_column_named_in_report(self, tmp_path):
        run_agent(
            csv_path=CATEGORICAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Categorical Profile")[1].split("## Temporal Profile")[0]
        assert "region" in section
        assert "channel" in section
        assert "North" in section  # the dominant level

    def test_value_counts_rendered(self, tmp_path):
        run_agent(
            csv_path=CATEGORICAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Categorical Profile")[1].split("## Temporal Profile")[0]
        assert "**Value counts:**" in section

    def test_all_nine_sections_present(self, tmp_path):
        run_agent(
            csv_path=CATEGORICAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        for section in [
            "## Executive Summary",
            "## Data Quality Scorecard",
            "## Distributions",
            "## Categorical Profile",
            "## Temporal Profile",
            "## Correlations",
            "## Group Comparisons",
            "## Feature Engineering Recommendations",
            "## Model Readiness",
        ]:
            assert section in content, f"Missing section: {section}"


class TestAggregateOnlyCategorical:
    def test_trace_has_no_raw_rows(self, tmp_path):
        run_agent(
            csv_path=CATEGORICAL_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [
            json.loads(l) for l in lines
            if json.loads(l).get("tool_name") == "categorical_profile"
        ]
        assert len(entries) == 1
        output = entries[0]["tool_output"]
        assert "row_values" not in output
        assert "raw_data" not in output
        for col in output.get("columns", []):
            assert "row_values" not in col
            # LLM projection truncates value counts to top 10
            assert len(col["value_counts"]) <= 10
