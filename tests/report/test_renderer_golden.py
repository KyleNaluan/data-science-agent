"""Characterization test pinning the markdown the renderer emits.

The report is the product's only user-facing artifact, so its exact bytes are
the contract. This test renders a full report and a placeholder-only report
from committed fixtures and compares them against golden files, which is what
lets the renderer be restructured (issue A1: the `ReportModel` seam) with
proof that no reader-visible byte moved.

Regenerate deliberately, never reflexively:
    uv run --extra dev pytest tests/report/test_renderer_golden.py --regen-golden
and review the resulting diff as a report change.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ds_agent.report.builder import build_report_model
from ds_agent.report.renderer import render_report
from ds_agent.tools.categorical_profile import CategoricalProfileTool
from ds_agent.tools.correlation import CorrelationTool
from ds_agent.tools.distribution import DistributionTool
from ds_agent.tools.feature_suggestion import FeatureSuggestionTool
from ds_agent.tools.group_comparison import GroupComparisonTool
from ds_agent.tools.missing_value import MissingValueTool
from ds_agent.tools.model_readiness import ModelReadinessTool
from ds_agent.tools.outlier import OutlierTool
from ds_agent.tools.schema_inference import SchemaInferenceTool
from ds_agent.tools.temporal_profile import TemporalProfileTool

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
GOLDEN_DIR = Path(__file__).parent / "golden"

# One assumption per trigger type, so every branch of the flagged-assumption
# renderer is covered by the golden bytes.
FLAGGED_ASSUMPTIONS = [
    {
        "trigger_type": "ambiguous_column_type",
        "question": "What is the true type of 'user_id'?",
        "assumption": "identifier",
        "context": {"column": "user_id", "ambiguity_reason": "high-cardinality integer"},
    },
    {
        "trigger_type": "tiny_dataset",
        "question": "Only 40 rows — proceed?",
        "assumption": "proceed",
        "context": {"trigger_id": "__tiny_dataset__", "row_count": 40},
    },
    {
        "trigger_type": "high_missing_rate",
        "question": "'score' is 34% missing — proceed?",
        "assumption": "proceed",
        "context": {
            "column": "score",
            "missing_rate": 0.34,
            "threshold": 0.2,
            "imputation_recommendation": "median imputation recommended",
        },
    },
    {
        "trigger_type": "conflicting_schema_hints",
        "question": "Schema file and inference disagree on 'signup'.",
        "assumption": "datetime",
        "context": {"column": "signup", "hint_type": "datetime", "inferred_type": "categorical"},
    },
    {
        "trigger_type": "ambiguous_join_key",
        "question": "Two join candidates — proceed with the best?",
        "assumption": "proceed",
        "context": {"candidates": ["id↔user_id", "email↔email"]},
    },
    {
        "trigger_type": "some_future_trigger",
        "question": "An unrecognised trigger falls through to the generic line.",
        "assumption": "default_value",
        "context": {},
    },
]


def _full_tool_results(df: pd.DataFrame) -> dict:
    schema = SchemaInferenceTool().run(df)
    column_types = {c["name"]: c["inferred_type"] for c in schema["columns"]}
    return {
        "schema_inference": schema,
        "missing_value_analysis": MissingValueTool().run(df, column_types=column_types),
        "distribution_analysis": DistributionTool().run(df, column_types=column_types),
        "outlier_detection": OutlierTool().run(df, column_types=column_types),
        "correlation_analysis": CorrelationTool().run(df, column_types=column_types),
        "categorical_profile": CategoricalProfileTool().run(df, column_types=column_types),
        "temporal_profile": TemporalProfileTool().run(df, column_types=column_types),
        "group_comparison": GroupComparisonTool().run(df, column_types=column_types),
        "feature_suggestion": FeatureSuggestionTool().run(df, column_types=column_types),
        "model_readiness": ModelReadinessTool().run(df, column_types=column_types),
    }


def _assert_matches_golden(rendered: str, name: str, regen: bool) -> None:
    path = GOLDEN_DIR / name
    if regen:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
        pytest.skip(f"regenerated {name}")
    expected = path.read_text(encoding="utf-8")
    assert rendered == expected, (
        f"{name} drifted. Re-run with --regen-golden and review the diff "
        "if the change is intended."
    )


class TestGoldenReport:
    def test_full_report_bytes(self, regen_golden):
        df = pd.read_csv(FIXTURES_DIR / "feature_suggestion_data.csv")
        rendered = render_report(build_report_model(
            tool_results=_full_tool_results(df),
            metadata={"csv_path": "tests/fixtures/feature_suggestion_data.csv"},
            flagged_assumptions=FLAGGED_ASSUMPTIONS,
            executive_summary="The dataset is small but usable; two columns carry heavy skew.",
        ))
        _assert_matches_golden(rendered, "full_report.md", regen_golden)

    def test_missing_data_report_bytes(self, regen_golden):
        """Covers the missing-value breakdown and the ambiguity flags."""
        df = pd.read_csv(FIXTURES_DIR / "missing_data.csv")
        rendered = render_report(build_report_model(
            tool_results=_full_tool_results(df),
            metadata={"csv_path": "tests/fixtures/missing_data.csv"},
            flagged_assumptions=None,
            executive_summary=None,
        ))
        _assert_matches_golden(rendered, "missing_data_report.md", regen_golden)

    def test_ambiguous_report_bytes(self, regen_golden):
        """Covers the flagged-columns callout in the scorecard."""
        df = pd.read_csv(FIXTURES_DIR / "ambiguous_id.csv")
        rendered = render_report(build_report_model(
            tool_results=_full_tool_results(df),
            metadata={"csv_path": "tests/fixtures/ambiguous_id.csv"},
        ))
        _assert_matches_golden(rendered, "ambiguous_report.md", regen_golden)

    def test_empty_report_bytes(self, regen_golden):
        """Every section still present when no tool ran (CLAUDE.md invariant)."""
        rendered = render_report(build_report_model(tool_results={}, metadata=None))
        _assert_matches_golden(rendered, "empty_report.md", regen_golden)

    def test_sparse_report_bytes(self, regen_golden):
        """The degenerate branches: outliers without distributions, too few
        numeric columns to correlate, and no feature suggestions at all."""
        df = pd.read_csv(FIXTURES_DIR / "outlier_data.csv")
        column_types = {
            c["name"]: c["inferred_type"] for c in SchemaInferenceTool().run(df)["columns"]
        }
        rendered = render_report(build_report_model(
            tool_results={
                "outlier_detection": OutlierTool().run(df, column_types=column_types),
                "correlation_analysis": {"columns": [], "ranked_pairs": [], "matrix": {}},
                "feature_suggestion": {"suggestions": []},
            },
            metadata={"csv_path": "tests/fixtures/outlier_data.csv"},
        ))
        _assert_matches_golden(rendered, "sparse_report.md", regen_golden)


class TestTopValueCountsRendering:
    """Issue #27: top_value_counts is already computed and discarded; it
    must reach the rendered scorecard for categorical/boolean columns.
    """

    def test_categorical_column_gets_a_top_values_line(self):
        rendered = render_report(build_report_model(
            tool_results={
                "schema_inference": {
                    "row_count": 6,
                    "column_count": 1,
                    "columns": [{
                        "name": "region",
                        "inferred_type": "categorical",
                        "null_rate": 0.0,
                        "unique_count": 3,
                        "top_value_counts": {"North": 3, "South": 2, "East": 1},
                    }],
                },
            },
        ))
        assert "### Top Values" in rendered
        assert "- **region**: North (3), South (2), East (1)" in rendered

    def test_no_top_values_section_when_nothing_has_value_counts(self):
        df = pd.read_csv(FIXTURES_DIR / "outlier_data.csv")
        rendered = render_report(build_report_model(
            tool_results={"schema_inference": SchemaInferenceTool().run(df)},
        ))
        assert "### Top Values" not in rendered
