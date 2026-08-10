"""
Integration tests for the uncertainty mechanism (issue #2).

All tests use FakeLLMClient — no real API calls.
"""
from pathlib import Path
from unittest.mock import patch

import pytest

from ds_agent.cli import run_agent
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
AMBIGUOUS_CSV = str(FIXTURES_DIR / "ambiguous_id.csv")
TINY_CSV = str(FIXTURES_DIR / "tiny_dataset.csv")

# The sweep (Phase A) runs schema_inference itself now, and fires uncertainty
# checks as part of that sweep — these tests only need Phase B to end without
# proposing a follow-up.
_make_fake_llm = no_investigation_llm


class TestNonInteractivePath:
    def test_ambiguous_column_scorecard_has_flagged_assumptions(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Flagged assumptions" in content

    def test_flagged_assumptions_name_the_ambiguous_column(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        # ambiguous_id.csv has customer_id and product_id as high-cardinality identifier columns
        assert "customer_id" in content or "product_id" in content

    def test_flagged_assumptions_record_the_assumed_type(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        # The default assumption for ambiguous identifiers is "identifier"
        assert "identifier" in content

    def test_tiny_dataset_produces_flagged_assumption(self, tmp_path):
        run_agent(
            csv_path=TINY_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "tiny_dataset" in content

    def test_tiny_dataset_mentions_row_count(self, tmp_path):
        run_agent(
            csv_path=TINY_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "10 rows" in content

    def test_non_interactive_run_does_not_block(self, tmp_path):
        # If this test completes, the run didn't block waiting for stdin
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        assert (tmp_path / "report.md").exists()


class TestInteractivePath:
    def test_interactive_run_prompts_and_completes(self, tmp_path):
        with patch("builtins.input", return_value="numeric"):
            run_agent(
                csv_path=AMBIGUOUS_CSV,
                output_dir=str(tmp_path),
                llm_client=_make_fake_llm(),
                interactive=True,
            )
        assert (tmp_path / "report.md").exists()

    def test_interactive_run_produces_no_flagged_assumptions(self, tmp_path):
        with patch("builtins.input", return_value="numeric"):
            run_agent(
                csv_path=AMBIGUOUS_CSV,
                output_dir=str(tmp_path),
                llm_client=_make_fake_llm(),
                interactive=True,
            )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "Flagged assumptions" not in content

    def test_interactive_type_override_removes_ambiguous_marker(self, tmp_path):
        with patch("builtins.input", return_value="numeric"):
            run_agent(
                csv_path=AMBIGUOUS_CSV,
                output_dir=str(tmp_path),
                llm_client=_make_fake_llm(),
                interactive=True,
            )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        # After user clarifies types, [!] markers should be gone
        assert "[!]" not in content

    def test_interactive_tiny_dataset_is_only_asked_once(self, tmp_path):
        """Regression test (issue E4): the sweep evaluates uncertainty
        twice -- once after schema_inference, once after
        missing_value_analysis -- so both passes see the tiny_dataset
        trigger. Answering it explicitly (no FlaggedAssumption produced)
        must still count as "checked" on the second pass, or it gets asked
        twice for one dataset.
        """
        with patch("builtins.input", return_value="") as mock_input:
            run_agent(
                csv_path=TINY_CSV,
                output_dir=str(tmp_path),
                llm_client=_make_fake_llm(),
                interactive=True,
            )
        assert mock_input.call_count == 1

    def test_all_five_sections_present_in_uncertainty_run(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=_make_fake_llm(),
            interactive=False,
        )
        content = (tmp_path / "report.md").read_text(encoding="utf-8")
        for section in [
            "## Executive Summary",
            "## Data Quality Scorecard",
            "## Distributions",
            "## Correlations",
            "## Feature Engineering Recommendations",
        ]:
            assert section in content
