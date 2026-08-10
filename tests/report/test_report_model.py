"""The report model is now what the graph produces; the markdown is a view.

These tests are written against the model rather than against rendered text,
which is the point of the seam: a second view can be built against the same
assertions.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ds_agent.report.builder import NO_KEY_FINDINGS_TEXT, build_report_model
from ds_agent.report.model import (
    PLACEHOLDER,
    SECTION_CATEGORICAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_DISTRIBUTIONS,
    SECTION_EXECUTIVE_SUMMARY,
    SECTION_FEATURE_ENGINEERING,
    SECTION_GROUP_COMPARISONS,
    SECTION_KEY_FINDINGS,
    SECTION_MODEL_READINESS,
    SECTION_SCORECARD,
    SECTION_TEMPORAL_PROFILE,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    GROUP_FLAGGED_ASSUMPTIONS,
    GROUP_FLAGGED_COLUMNS,
    GROUP_NOTABLE_CORRELATIONS,
    ChartRef,
    chart_filename,
    chart_path,
)

# Canonical section order (CLAUDE.md). Phase 2 (issues #29-#32) added
# Categorical Profile, Temporal Profile, Group Comparisons, and Model
# Readiness alongside the original five; Phase 3 (issue D3) added Key
# Findings, first, ranked from the other nine.
ALL_SECTIONS = [
    SECTION_KEY_FINDINGS,
    SECTION_EXECUTIVE_SUMMARY,
    SECTION_SCORECARD,
    SECTION_DISTRIBUTIONS,
    SECTION_CATEGORICAL_PROFILE,
    SECTION_TEMPORAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_GROUP_COMPARISONS,
    SECTION_FEATURE_ENGINEERING,
    SECTION_MODEL_READINESS,
]

SCHEMA = {
    "row_count": 3,
    "column_count": 2,
    "columns": [
        {
            "name": "age",
            "inferred_type": "numeric",
            "null_rate": 0.0,
            "unique_count": 3,
        },
        {
            "name": "user_id",
            "inferred_type": "identifier",
            "null_rate": 0.0,
            "unique_count": 3,
            "is_ambiguous": True,
            "ambiguity_reason": "high-cardinality integer column",
        },
    ],
}

SCHEMA_WITH_CATEGORICAL = {
    "row_count": 6,
    "column_count": 1,
    "columns": [
        {
            "name": "region",
            "inferred_type": "categorical",
            "null_rate": 0.0,
            "unique_count": 3,
            "top_value_counts": {"North": 3, "South": 2, "East": 1},
        },
    ],
}

MISSING = {
    "columns": [
        {
            "column": "age",
            "missing_count": 1,
            "missing_rate": 0.3333,
            "imputation_recommendation": "Numeric — mean or median imputation recommended",
        },
        {
            "column": "user_id",
            "missing_count": 0,
            "missing_rate": 0.0,
            "imputation_recommendation": "No missing values",
        },
    ]
}

DISTRIBUTION = {
    "columns": [
        {
            "column": "age",
            "narrative": "**age** (n=3) is approximately symmetric.",
            "skew": 0.0,
            "kurtosis": -1.2,
            "sample_count": 3,
        }
    ]
}

OUTLIERS = {
    "columns": [
        {
            "column": "age",
            "narrative": "**age** (n=3): 1 outlier.",
            "iqr_method": {"outlier_count": 1},
            "zscore_method": {"outlier_count": 0},
        }
    ]
}

CORRELATION = {
    "columns": ["age", "salary"],
    "ranked_pairs": [{"col_a": "age", "col_b": "salary", "r": 0.9}],
    "narrative_pairs": ["**age** and **salary** are strongly positively correlated (r=0.900)."],
    "matrix": {"age": {"age": 1.0, "salary": 0.9}, "salary": {"age": 0.9, "salary": 1.0}},
}

FEATURES = {
    "suggestions": [
        {
            "suggestion_type": "log_transform",
            "columns": ["age"],
            "priority": "high",
            "rationale": "skewed",
        },
        {
            "suggestion_type": "interaction_term",
            "columns": ["age", "salary"],
            "priority": "medium",
            "rationale": "correlated",
        },
    ]
}


class TestSectionInvariant:
    def test_all_sections_present_when_nothing_ran(self):
        model = build_report_model(tool_results={})
        assert [s.kind for s in model.sections] == ALL_SECTIONS

    def test_all_sections_present_on_a_full_run(self):
        model = build_report_model(
            tool_results={
                "schema_inference": SCHEMA,
                "missing_value_analysis": MISSING,
                "distribution_analysis": DISTRIBUTION,
                "outlier_detection": OUTLIERS,
                "correlation_analysis": CORRELATION,
                "feature_suggestion": FEATURES,
            }
        )
        assert [s.kind for s in model.sections] == ALL_SECTIONS

    # Key Findings is derived from the other nine, not tied to one tool's
    # absence — "nothing ran" and "nothing severity-worthy surfaced" are the
    # same case for it, so it carries its own empty text either way rather
    # than the generic "not yet analyzed" PLACEHOLDER (covered separately
    # below in TestKeyFindingsSection).
    @pytest.mark.parametrize("kind", [k for k in ALL_SECTIONS if k != SECTION_KEY_FINDINGS])
    def test_unrun_sections_say_so(self, kind):
        model = build_report_model(tool_results={})
        assert model.section(kind).empty_text == PLACEHOLDER

    def test_a_section_that_ran_and_found_nothing_says_something_else(self):
        model = build_report_model(tool_results={"feature_suggestion": {"suggestions": []}})
        empty_text = model.section(SECTION_FEATURE_ENGINEERING).empty_text
        assert empty_text != PLACEHOLDER
        assert "No feature engineering suggestions" in empty_text


class TestDatasetIdentity:
    def test_source_path_from_metadata(self):
        model = build_report_model(tool_results={}, metadata={"csv_path": "data/x.csv"})
        assert model.source_path == "data/x.csv"

    def test_source_path_defaults_when_metadata_absent(self):
        assert build_report_model(tool_results={}).source_path == "unknown"

    def test_shape_comes_from_the_schema(self):
        model = build_report_model(tool_results={"schema_inference": SCHEMA})
        assert (model.row_count, model.column_count) == (3, 2)

    def test_shape_unknown_without_a_schema(self):
        model = build_report_model(tool_results={})
        assert (model.row_count, model.column_count) == (None, None)


class TestColumnProfiles:
    def _scorecard(self, **tool_results):
        return build_report_model(tool_results=tool_results).section(SECTION_SCORECARD)

    def test_one_profile_per_schema_column(self):
        section = self._scorecard(schema_inference=SCHEMA)
        assert [c.name for c in section.columns] == ["age", "user_id"]

    def test_profile_carries_inferred_type(self):
        section = self._scorecard(schema_inference=SCHEMA)
        assert section.columns[1].inferred_type == "identifier"

    def test_missingness_merges_into_the_same_profile(self):
        section = self._scorecard(schema_inference=SCHEMA, missing_value_analysis=MISSING)
        age = section.columns[0]
        assert age.missing_count == 1
        assert age.imputation_recommendation.startswith("Numeric")

    def test_missingness_matched_by_name_not_position(self):
        reordered = {"columns": list(reversed(MISSING["columns"]))}
        section = self._scorecard(schema_inference=SCHEMA, missing_value_analysis=reordered)
        assert section.columns[0].name == "age"
        assert section.columns[0].missing_count == 1

    def test_missingness_absent_when_the_tool_did_not_run(self):
        section = self._scorecard(schema_inference=SCHEMA)
        assert all(c.missing_count is None for c in section.columns)

    def test_ambiguity_becomes_a_flagged_finding(self):
        section = self._scorecard(schema_inference=SCHEMA)
        group = section.group(GROUP_FLAGGED_COLUMNS)
        assert [f.columns[0] for f in group.findings] == ["user_id"]
        assert group.findings[0].severity == SEVERITY_WARNING

    def test_no_flagged_group_when_nothing_is_ambiguous(self):
        clean = {**SCHEMA, "columns": [SCHEMA["columns"][0]]}
        assert self._scorecard(schema_inference=clean).group(GROUP_FLAGGED_COLUMNS) is None

    def test_top_value_counts_carried_onto_the_profile(self):
        section = self._scorecard(schema_inference=SCHEMA_WITH_CATEGORICAL)
        assert section.columns[0].top_value_counts == {"North": 3, "South": 2, "East": 1}

    def test_top_value_counts_empty_when_schema_omits_it(self):
        section = self._scorecard(schema_inference=SCHEMA)
        assert all(c.top_value_counts == {} for c in section.columns)


class TestFlaggedAssumptions:
    def _findings(self, assumption):
        model = build_report_model(
            tool_results={"schema_inference": SCHEMA}, flagged_assumptions=[assumption]
        )
        group = model.section(SECTION_SCORECARD).group(GROUP_FLAGGED_ASSUMPTIONS)
        return group.findings

    def test_ambiguous_column_type(self):
        (finding,) = self._findings(
            {
                "trigger_type": "ambiguous_column_type",
                "assumption": "identifier",
                "context": {"column": "user_id", "ambiguity_reason": "high-cardinality"},
            }
        )
        assert finding.text == "**user_id**: type assumed to be `identifier` (high-cardinality)"
        assert finding.columns == ("user_id",)

    def test_tiny_dataset(self):
        (finding,) = self._findings(
            {
                "trigger_type": "tiny_dataset",
                "assumption": "proceed",
                "context": {"row_count": 12},
            }
        )
        assert "only 12 rows" in finding.text

    def test_high_missing_rate(self):
        (finding,) = self._findings(
            {
                "trigger_type": "high_missing_rate",
                "assumption": "proceed",
                "context": {"column": "score", "missing_rate": 0.34, "imputation_recommendation": "median"},
            }
        )
        assert "34.0% missing values — median" in finding.text

    def test_conflicting_schema_hints(self):
        (finding,) = self._findings(
            {
                "trigger_type": "conflicting_schema_hints",
                "assumption": "datetime",
                "context": {"column": "signup", "hint_type": "datetime", "inferred_type": "categorical"},
            }
        )
        assert "used schema file hint" in finding.text

    def test_ambiguous_join_key(self):
        (finding,) = self._findings(
            {
                "trigger_type": "ambiguous_join_key",
                "assumption": "proceed",
                "context": {"candidates": ["id↔user_id"]},
            }
        )
        assert "(id↔user_id)" in finding.text

    def test_an_unknown_trigger_type_still_reaches_the_report(self):
        """The uncertainty mechanism is generic; a new trigger must not vanish."""
        (finding,) = self._findings(
            {"trigger_type": "future_trigger", "assumption": "default", "context": {}}
        )
        assert finding.text == "**future_trigger**: assumed `default`"


class TestDistributionsSection:
    def test_one_profile_per_analysed_column(self):
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION}
        ).section(SECTION_DISTRIBUTIONS)
        assert [c.name for c in section.columns] == ["age"]

    def test_distribution_finding_carries_its_histogram(self):
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION}
        ).section(SECTION_DISTRIBUTIONS)
        finding = section.columns[0].findings[0]
        assert finding.chart == ChartRef(path="charts/age.png", alt="age histogram")
        assert finding.source == "distribution_analysis"

    def test_outliers_attach_to_the_column_they_describe(self):
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION, "outlier_detection": OUTLIERS}
        ).section(SECTION_DISTRIBUTIONS)
        outlier_finding = section.columns[0].findings[1]
        assert outlier_finding.source == "outlier_detection"
        assert outlier_finding.chart.path == "charts/age_outliers.png"

    def test_outliers_found_are_a_warning(self):
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION, "outlier_detection": OUTLIERS}
        ).section(SECTION_DISTRIBUTIONS)
        assert section.columns[0].findings[1].severity == SEVERITY_WARNING


class TestCorrelationsSection:
    def test_narratives_become_findings(self):
        section = build_report_model(
            tool_results={"correlation_analysis": CORRELATION}
        ).section(SECTION_CORRELATIONS)
        group = section.group(GROUP_NOTABLE_CORRELATIONS)
        assert len(group.findings) == 1

    def test_matrix_is_preserved_for_rendering(self):
        section = build_report_model(
            tool_results={"correlation_analysis": CORRELATION}
        ).section(SECTION_CORRELATIONS)
        assert section.matrix.columns == ("age", "salary")
        assert section.matrix.value("age", "salary") == pytest.approx(0.9)

    def test_missing_matrix_cells_read_as_zero(self):
        section = build_report_model(
            tool_results={"correlation_analysis": {**CORRELATION, "matrix": {}}}
        ).section(SECTION_CORRELATIONS)
        assert section.matrix.value("age", "salary") == 0.0

    def test_too_few_columns_is_not_a_matrix(self):
        section = build_report_model(
            tool_results={"correlation_analysis": {"columns": ["age"], "matrix": {}}}
        ).section(SECTION_CORRELATIONS)
        assert section.matrix is None


class TestKeyFindingsSection:
    """Issue D3: severity x confidence ranking, evidence-linked."""

    def test_empty_when_nothing_ran(self):
        section = build_report_model(tool_results={}).section(SECTION_KEY_FINDINGS)
        assert section.groups == ()
        assert section.empty_text == NO_KEY_FINDINGS_TEXT

    def test_routine_info_findings_are_excluded(self):
        # DISTRIBUTION alone (no outliers) produces only an INFO-severity
        # "approximately symmetric" narrative — routine, not a key finding.
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION}
        ).section(SECTION_KEY_FINDINGS)
        assert section.groups == ()

    def test_warning_finding_from_another_section_is_promoted(self):
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION, "outlier_detection": OUTLIERS}
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].severity == SEVERITY_WARNING
        assert findings[0].source == "outlier_detection"
        # Evidence link: the same chart the Distributions section would show.
        assert findings[0].chart is not None

    def test_confirmed_investigation_is_a_warning(self):
        investigations = [{
            "hypothesis": "age might be skewed",
            "tool_name": "distribution_analysis",
            "tool_args": {},
            "evidence": {"columns": []},
            "verdict": "CONFIRMED: age is right-skewed",
            "verdict_status": "confirmed",
            "executed": True,
        }]
        section = build_report_model(
            tool_results={}, investigations=investigations
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].text == "CONFIRMED: age is right-skewed"
        assert findings[0].severity == SEVERITY_WARNING
        assert "age might be skewed" in findings[0].detail
        assert findings[0].source == "investigation:distribution_analysis"

    def test_refuted_investigation_is_info_not_a_warning(self):
        # A refuted hypothesis is a non-finding: it must not outrank real
        # sweep findings in Key Findings.
        investigations = [{
            "hypothesis": "age and salary might correlate",
            "tool_name": "correlation_analysis",
            "tool_args": {},
            "evidence": {"columns": []},
            "verdict": "REFUTED: no meaningful correlation (r=0.02)",
            "verdict_status": "refuted",
            "executed": True,
        }]
        section = build_report_model(
            tool_results={}, investigations=investigations
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].severity == SEVERITY_INFO

    def test_inconclusive_investigation_is_info_not_a_warning(self):
        investigations = [{
            "hypothesis": "the gap might be seasonal",
            "tool_name": "temporal_profile",
            "tool_args": {},
            "evidence": {"columns": []},
            "verdict": "INCONCLUSIVE: not enough data to tell",
            "verdict_status": "inconclusive",
            "executed": True,
        }]
        section = build_report_model(
            tool_results={}, investigations=investigations
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].severity == SEVERITY_INFO

    def test_missing_verdict_status_defaults_to_info(self):
        # A false WARNING is the exact bug being guarded against: an executed
        # investigation with no explicit classification must not be promoted.
        investigations = [{
            "hypothesis": "age might be skewed",
            "tool_name": "distribution_analysis",
            "tool_args": {},
            "evidence": {"columns": []},
            "verdict": "age is right-skewed",
            "executed": True,
        }]
        section = build_report_model(
            tool_results={}, investigations=investigations
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].severity == SEVERITY_INFO

    def test_unexecuted_investigation_is_low_confidence_info(self):
        investigations = [{
            "hypothesis": "salary might have outliers",
            "tool_name": "outlier_detection",
            "tool_args": {},
            "evidence": None,
            "verdict": None,
            "executed": False,
        }]
        section = build_report_model(
            tool_results={}, investigations=investigations
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        assert len(findings) == 1
        assert findings[0].severity == SEVERITY_INFO
        assert findings[0].confidence < 1.0
        assert "not executed" in findings[0].text.lower()

    def test_ranked_by_severity_then_confidence(self):
        investigations = [{
            "hypothesis": "h1", "tool_name": "t1", "tool_args": {},
            "evidence": {}, "verdict": "CONFIRMED: v1", "verdict_status": "confirmed",
            "executed": True,
        }]
        section = build_report_model(
            tool_results={"distribution_analysis": DISTRIBUTION, "outlier_detection": OUTLIERS},
            investigations=investigations,
        ).section(SECTION_KEY_FINDINGS)
        findings = section.group("ranked").findings
        # Both are WARNING severity; whichever sorts first must not have a
        # lower confidence than the one behind it.
        assert len(findings) == 2
        assert findings[0].confidence >= findings[1].confidence


class TestFeatureEngineeringSection:
    def test_suggestions_group_by_priority(self):
        section = build_report_model(
            tool_results={"feature_suggestion": FEATURES}
        ).section(SECTION_FEATURE_ENGINEERING)
        assert [g.key for g in section.groups] == ["high", "medium"]

    def test_finding_names_its_columns(self):
        section = build_report_model(
            tool_results={"feature_suggestion": FEATURES}
        ).section(SECTION_FEATURE_ENGINEERING)
        assert section.group("medium").findings[0].columns == ("age", "salary")


class TestChartNaming:
    def test_path_is_relative_to_the_report(self):
        assert chart_path("age") == "charts/age.png"

    def test_suffix_distinguishes_chart_kinds(self):
        assert chart_path("age", "_outliers") == "charts/age_outliers.png"

    def test_awkward_column_names_are_made_filesystem_safe(self):
        assert chart_filename("order date (utc)") == "order_date__utc_.png"

    def test_the_link_matches_the_written_file(self):
        """One helper for both, so a link can never point at a missing file."""
        assert chart_path("a/b").endswith(chart_filename("a/b"))

    def test_markdown_link_shape(self):
        assert ChartRef(path="charts/age.png", alt="age histogram").to_markdown() == (
            "![age histogram](charts/age.png)"
        )


class TestGraphPopulatesTheModel:
    def test_report_model_reaches_state(self, tmp_path):
        from ds_agent.cli import run_agent
        from ds_agent.llm.fake import FakeLLMClient

        csv = tmp_path / "in.csv"
        pd.DataFrame({"age": [1, 2, 3], "name": ["a", "b", "c"]}).to_csv(csv, index=False)
        # Phase A (the sweep) runs schema_inference itself now — the LLM only
        # sees Phase B, a single bounded call over the sweep's results.
        client = FakeLLMClient(
            responses=[
                {"role": "assistant", "content": [{"type": "text", "text": "Two columns, no gaps."}]},
            ]
        )
        state = run_agent(
            csv_path=str(csv),
            output_dir=str(tmp_path / "out"),
            llm_client=client,
            interactive=False,
        )
        model = state["report_model"]
        assert model.source_path == str(csv)
        assert model.section(SECTION_EXECUTIVE_SUMMARY).lead == "Two columns, no gaps."
        assert [c.name for c in model.section(SECTION_SCORECARD).columns] == ["age", "name"]
