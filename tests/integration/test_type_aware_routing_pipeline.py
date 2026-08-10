"""
Integration tests for type-aware analysis routing (issue #17).

All tests use FakeLLMClient — no real API calls.

The unit tests cover the selection rules; these cover the wiring: that the
sweep actually hands schema types to the downstream tools, and that the types
it hands over are the ones a human checkpoint corrected, not the raw guesses.

Phase A (the sweep, ADR-0003 / issue D1) runs every tool sequentially in
plain Python, recomputing `column_types` from whatever schema exists so far
before each tool — so a later sweep tool always sees an earlier one's
(possibly checkpoint-corrected) types. That subsumes what a pre-D1 "parallel
tool_use blocks in one LLM turn" scenario used to test.
"""
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ds_agent.cli import run_agent
from tests.helpers import no_investigation_llm

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
AMBIGUOUS_CSV = str(FIXTURES_DIR / "ambiguous_id.csv")


def _distribution_columns(output_dir: Path) -> set[str]:
    """Column names that got their own Distributions subsection."""
    body = (output_dir / "report.md").read_text(encoding="utf-8")
    distributions = body.split("## Distributions", 1)[1].split("## Categorical Profile", 1)[0]
    return {
        line[4:].strip()
        for line in distributions.splitlines()
        if line.startswith("### ")
    }


class TestSchemaTypesReachTheTools:
    def test_identifier_columns_are_not_profiled(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=no_investigation_llm(),
            interactive=False,
        )
        profiled = _distribution_columns(tmp_path)
        # ambiguous_id.csv: customer_id and product_id are high-cardinality keys,
        # revenue is the only real measurement.
        assert "customer_id" not in profiled
        assert "product_id" not in profiled
        assert "revenue" in profiled

    def test_no_charts_for_identifier_columns(self, tmp_path):
        run_agent(
            csv_path=AMBIGUOUS_CSV,
            output_dir=str(tmp_path),
            llm_client=no_investigation_llm(),
            interactive=False,
        )
        charts = {p.name for p in (tmp_path / "charts").glob("*.png")}
        assert "customer_id.png" not in charts
        assert "product_id.png" not in charts
        assert "revenue.png" in charts


class TestCheckpointCorrectionsWin:
    def test_human_retyped_column_is_analysed(self, tmp_path):
        """A checkpoint answer of 'numeric' must route the column back in.

        This is the difference between reading the raw inference and reading
        the schema after the sweep's uncertainty checks applied the human's
        answer.
        """
        with patch("builtins.input", return_value="numeric"):
            run_agent(
                csv_path=AMBIGUOUS_CSV,
                output_dir=str(tmp_path),
                llm_client=no_investigation_llm(),
                interactive=True,
            )
        profiled = _distribution_columns(tmp_path)
        assert "customer_id" in profiled, (
            "the checkpoint retyped customer_id as numeric, so it should be profiled"
        )

    def test_accepting_the_default_keeps_the_column_out(self, tmp_path):
        """Pressing Enter accepts 'identifier', so the column stays excluded."""
        with patch("builtins.input", return_value=""):
            run_agent(
                csv_path=AMBIGUOUS_CSV,
                output_dir=str(tmp_path),
                llm_client=no_investigation_llm(),
                interactive=True,
            )
        assert "customer_id" not in _distribution_columns(tmp_path)


class TestFlagColumnEndToEnd:
    def test_boolean_flag_is_typed_and_excluded(self, tmp_path):
        """The `returned`-flag case from the audit, end to end."""
        csv = tmp_path / "orders.csv"
        pd.DataFrame({
            "returned": [0, 1] * 60,
            "order_value": [round(10 + i * 1.7, 2) for i in range(120)],
        }).to_csv(csv, index=False)

        out = tmp_path / "run"
        run_agent(
            csv_path=str(csv),
            output_dir=str(out),
            llm_client=no_investigation_llm(),
            interactive=False,
        )
        body = (out / "report.md").read_text(encoding="utf-8")

        assert "| returned | boolean |" in body
        assert "returned" not in _distribution_columns(out)
        # Model Readiness legitimately mentions 'returned' as a classification
        # target candidate — bound the slice to Feature Engineering itself.
        feature_section = body.split("## Feature Engineering", 1)[1].split("## Model Readiness", 1)[0]
        assert "returned" not in feature_section
