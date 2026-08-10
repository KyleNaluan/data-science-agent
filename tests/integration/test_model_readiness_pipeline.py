"""
Integration tests for model readiness assessment (issue #32).
All tests use FakeLLMClient — no real API calls.
"""
import json
from pathlib import Path

import pytest

from ds_agent.cli import run_agent
from ds_agent.llm.fake import FakeLLMClient

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
READINESS_CSV = str(FIXTURES_DIR / "model_readiness_data.csv")

_READINESS_RESPONSES = [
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
            {"type": "text", "text": "Assessing model readiness."},
            {"type": "tool_use", "id": "tu_002", "name": "model_readiness", "input": {}},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Analysis complete."}],
    },
]


def _make_llm() -> FakeLLMClient:
    return FakeLLMClient(responses=_READINESS_RESPONSES)


class TestModelReadinessSection:
    def test_section_populated(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "_No model-readiness signals" not in section
        assert "_Not yet analyzed" not in section

    def test_target_candidates_named(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Target Candidates" in section
        assert "converted" in section

    def test_leakage_suspect_flagged(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Leakage Suspects" in section
        assert "score" in section
        assert "leakage" in section.lower()

    def test_multicollinearity_cluster_flagged(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Multicollinearity Clusters" in section
        assert "**a**" in section and "**b**" in section

    def test_cardinality_risk_flagged(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Cardinality Risk" in section
        assert "note" in section

    def test_class_imbalance_flagged(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Class Balance" in section
        assert "imbalanced" in section.lower()

    def test_summary_lead_present(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        section = content.split("## Model Readiness")[1]
        assert "Complete-case retention" in section


class TestAggregateOnlyModelReadiness:
    def test_trace_has_no_raw_rows(self, tmp_path):
        run_agent(
            csv_path=READINESS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_llm(),
            interactive=False,
        )
        lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
        entries = [
            json.loads(l) for l in lines
            if json.loads(l).get("tool_name") == "model_readiness"
        ]
        assert len(entries) == 1
        output = entries[0]["tool_output"]
        assert "row_values" not in output
        assert "raw_data" not in output
