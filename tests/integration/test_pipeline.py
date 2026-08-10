import json
from pathlib import Path

import pytest

from ds_agent.agent.graph import build_graph
from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient
from ds_agent.tools.schema_inference import SchemaInferenceTool
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SIMPLE_CSV = str(FIXTURES_DIR / "simple.csv")

_ONE_TEXT_RESPONSE = [
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Schema analysis is complete. I have all the information needed."},
        ],
    },
]


@pytest.fixture
def fake_llm():
    return FakeLLMClient(responses=_ONE_TEXT_RESPONSE)


class TestFullPipelineSmoke:
    def test_report_file_created(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        assert (tmp_path / "report.md").exists()

    def test_trace_file_created(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        assert (tmp_path / "trace.jsonl").exists()

    def test_report_has_all_sections(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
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

    def test_data_quality_scorecard_has_column_names(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        for col in ["id", "age", "salary", "department", "hire_date"]:
            assert col in content, f"Column {col!r} not found in report"

    def test_placeholder_sections_present(self, tmp_path, fake_llm):
        """A tool that never ran still leaves its section as the generic
        placeholder. Since the sweep (Phase A) now runs every default tool
        automatically, this is exercised with a reduced tool list rather
        than the default run, which populates every section for this
        fixture.
        """
        compiled = build_graph(llm_client=fake_llm, tools=[SchemaInferenceTool()], interactive=False)
        compiled.invoke({
            "csv_path": SIMPLE_CSV,
            "output_dir": str(tmp_path),
            "df": None,
            "messages": [],
            "tool_results": {},
            "trace_entries": [],
            "report_model": None,
            "report": "",
            "flagged_assumptions": [],
            "extra_csv_paths": [],
            "executive_summary": None,
        })
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "_Not yet analyzed in this run._" in content


class TestTraceLog:
    def test_one_entry_per_tool_call(self, tmp_path, fake_llm):
        """One trace entry per sweep tool — the sweep (Phase A) always runs
        every default tool now, regardless of what the LLM does in Phase B.
        """
        from ds_agent.cli import _DEFAULT_TOOLS

        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == len(_DEFAULT_TOOLS)

    def test_trace_entry_structure(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entry = json.loads(lines[0])
        assert entry["tool_name"] == "schema_inference"
        assert "reasoning" in entry
        assert "tool_args" in entry
        assert "tool_output" in entry
        assert entry["step"] == 1

    def test_trace_tool_output_is_aggregate_only(self, tmp_path, fake_llm):
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entry = json.loads(lines[0])
        output = entry["tool_output"]

        assert "row_count" in output
        assert "columns" in output
        for col in output["columns"]:
            # Must not contain raw row data
            assert "row_values" not in col
            assert "raw_data" not in col
            assert "samples" not in col

    def test_sweep_entries_have_no_llm_reasoning(self, tmp_path, fake_llm):
        """The sweep is deterministic Python, not an LLM decision — its trace
        entries carry no reasoning text (issue D1). Any hypothesis text
        belongs to a Phase B investigation, not the sweep.
        """
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake_llm)
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entry = json.loads(lines[0])
        assert entry["reasoning"] == ""


class TestFakeLLMUsedExclusively:
    def test_llm_called_exactly_once(self, tmp_path):
        """The sweep makes zero LLM calls; Phase B makes exactly one bounded
        call for the executive summary at this stage (issue D1).
        """
        fake = no_investigation_llm()
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=fake)
        assert fake.call_count == 1

    def test_no_tool_call_path_produces_report(self, tmp_path):
        """If LLM skips tools entirely, report still has all 5 sections."""
        no_tool_llm = FakeLLMClient(responses=[
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "No tools needed."}],
            }
        ])
        run_agent(csv_path=SIMPLE_CSV, output_dir=str(tmp_path), llm_client=no_tool_llm)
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
            assert section in content
