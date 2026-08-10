"""Markdown view over a `ReportModel`.

Every function here is a pure function of the model — no tool-output dicts, no
pandas, no filesystem. The wording, headings and table layout a reader sees are
decided here and nowhere else, which is what lets a second view (the web
templates) present the same report differently without forking the content.
"""

from __future__ import annotations

from .model import (
    FEATURE_PRIORITIES,
    GROUP_CARDINALITY_RISK,
    GROUP_CLASS_BALANCE,
    GROUP_FLAGGED_ASSUMPTIONS,
    GROUP_FLAGGED_COLUMNS,
    GROUP_LEAKAGE_SUSPECTS,
    GROUP_MULTICOLLINEARITY,
    GROUP_NOTABLE_CORRELATIONS,
    GROUP_TARGET_CANDIDATES,
    MODEL_READINESS_GROUPS,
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
    SEVERITY_CRITICAL,
    SEVERITY_INFO,
    SEVERITY_WARNING,
    ColumnProfile,
    ReportModel,
    SectionBody,
)

_PLACEHOLDER = PLACEHOLDER  # kept for internal use

NO_CORRELATIONS_TEXT = "_No strong correlations found (|r| ≥ 0.3)._"

_SEVERITY_LABELS = {
    SEVERITY_CRITICAL: "CRITICAL",
    SEVERITY_WARNING: "WARNING",
    SEVERITY_INFO: "INFO",
}

_PRIORITY_HEADINGS = {
    "high": "High Priority",
    "medium": "Medium Priority",
    "low": "Low Priority",
}

_READINESS_HEADINGS = {
    GROUP_TARGET_CANDIDATES: "Target Candidates",
    GROUP_LEAKAGE_SUSPECTS: "Leakage Suspects",
    GROUP_MULTICOLLINEARITY: "Multicollinearity Clusters",
    GROUP_CARDINALITY_RISK: "Cardinality Risk",
    GROUP_CLASS_BALANCE: "Class Balance",
}


def render_report(model: ReportModel) -> str:
    """Render the whole report as markdown."""
    parts = [f"# EDA Report\n\n**Source:** `{model.source_path}`\n"]
    for section in model.sections:
        parts.append(f"## {section.title}\n\n" + _render_section(section, model))
    return "\n\n".join(parts) + "\n"


def _render_section(section: SectionBody, model: ReportModel) -> str:
    renderer = _SECTION_RENDERERS.get(section.kind)
    if renderer is None:
        return section.empty_text
    return renderer(section, model)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _render_key_findings(section: SectionBody, model: ReportModel) -> str:
    group = section.group("ranked")
    if not group or not group.findings:
        return section.empty_text

    lines: list[str] = []
    for i, finding in enumerate(group.findings, start=1):
        label = _SEVERITY_LABELS.get(finding.severity, finding.severity.upper())
        lines.append(f"{i}. **[{label}]** {finding.text}")
        if finding.detail:
            lines.append(f"   {finding.detail}")
        if finding.chart:
            lines.append(f"   {finding.chart.to_markdown()}")
        lines.append("")

    return "\n".join(lines)


def _render_executive_summary(section: SectionBody, model: ReportModel) -> str:
    return section.lead or section.empty_text


def _render_data_quality_scorecard(section: SectionBody, model: ReportModel) -> str:
    if not section.columns:
        return section.empty_text

    lines = [
        f"**Dataset:** {_or_unknown(model.row_count)} rows × "
        f"{_or_unknown(model.column_count)} columns\n",
        "| Column | Type | Nullity | Cardinality | Notes |",
        "|--------|------|---------|-------------|-------|",
    ]
    for col in section.columns:
        note = f"[!] {col.ambiguity_reason or 'ambiguous'}" if col.is_ambiguous else ""
        lines.append(
            f"| {col.name} | {col.inferred_type} | {_percent(col.null_rate)} "
            f"| {col.unique_count} | {note} |"
        )

    flagged = section.group(GROUP_FLAGGED_COLUMNS)
    if flagged:
        lines.append("")
        lines.append("**Flagged columns** (require review before downstream analysis):\n\n")
        for finding in flagged.findings:
            lines.append(f"- **{finding.columns[0]}**: {finding.text}")

    assumptions = section.group(GROUP_FLAGGED_ASSUMPTIONS)
    if assumptions:
        lines.append("")
        lines.append("**Flagged assumptions** (agent proceeded using documented defaults):\n")
        for finding in assumptions.findings:
            lines.append(f"- {finding.text}")

    profiled = [c for c in section.columns if c.missing_count is not None]
    if any(c.missing_count for c in profiled):
        lines.append("")
        lines.append("### Missing Value Breakdown\n")
        lines.append("| Column | Missing Count | Missing Rate | Imputation Recommendation |")
        lines.append("|--------|--------------|--------------|--------------------------|")
        for col in profiled:
            lines.append(
                f"| {col.name} | {col.missing_count} | {_percent(col.missing_rate)} "
                f"| {col.imputation_recommendation} |"
            )

    with_top_values = [c for c in section.columns if c.top_value_counts]
    if with_top_values:
        lines.append("")
        lines.append("### Top Values\n")
        for col in with_top_values:
            pairs = ", ".join(f"{v} ({n})" for v, n in col.top_value_counts.items())
            lines.append(f"- **{col.name}**: {pairs}")

    return "\n".join(lines) + "\n"


def _render_columns_as_findings(section: SectionBody) -> str:
    """Shared body for sections that are just a list of per-column findings.

    Distributions, Temporal Profile, and Group Comparisons all present as one
    `### <name>` block per `ColumnProfile` with its findings underneath —
    only the empty-state text and, for Categorical Profile, an extra value-
    counts line differ.
    """
    if not section.columns:
        return section.empty_text

    lines: list[str] = []
    if section.lead:
        lines.append(section.lead)
        lines.append("")
    for col in section.columns:
        lines.extend(_render_column_findings(col))
    return "\n".join(lines)


def _render_distributions(section: SectionBody, model: ReportModel) -> str:
    return _render_columns_as_findings(section)


def _render_column_findings(col: ColumnProfile) -> list[str]:
    lines = [f"### {col.name}", ""]
    for finding in col.findings:
        lines.append(finding.text)
        if finding.detail:
            lines.append(finding.detail)
        lines.append("")
        if finding.chart:
            lines.append(finding.chart.to_markdown())
            lines.append("")
    return lines


def _render_categorical_profile(section: SectionBody, model: ReportModel) -> str:
    if not section.columns:
        return section.empty_text

    lines: list[str] = []
    if section.lead:
        lines.append(section.lead)
        lines.append("")
    for col in section.columns:
        lines.extend(_render_column_findings(col))
        if col.top_value_counts:
            pairs = ", ".join(f"{v} ({n})" for v, n in col.top_value_counts.items())
            lines.append(f"**Value counts:** {pairs}")
            lines.append("")
    return "\n".join(lines)


def _render_temporal_profile(section: SectionBody, model: ReportModel) -> str:
    return _render_columns_as_findings(section)


def _render_group_comparisons(section: SectionBody, model: ReportModel) -> str:
    return _render_columns_as_findings(section)


def _render_model_readiness(section: SectionBody, model: ReportModel) -> str:
    if not section.lead and not section.groups:
        return section.empty_text

    lines: list[str] = []
    if section.lead:
        lines.append(section.lead)
        lines.append("")

    for key in MODEL_READINESS_GROUPS:
        group = section.group(key)
        if not group or not group.findings:
            continue
        lines.append(f"### {_READINESS_HEADINGS[key]}\n")
        for finding in group.findings:
            lines.append(f"- {finding.text}")
            if finding.detail:
                lines.append(f"  {finding.detail}")
        lines.append("")

    return "\n".join(lines)


def _render_correlations(section: SectionBody, model: ReportModel) -> str:
    if section.matrix is None:
        return section.empty_text

    lines: list[str] = []
    if section.lead:
        lines.append(section.lead)
        lines.append("")
    lines.append("### Notable Relationships\n")
    notable = section.group(GROUP_NOTABLE_CORRELATIONS)
    if notable and notable.findings:
        lines.extend(f"- {finding.text}" for finding in notable.findings)
    else:
        lines.append(NO_CORRELATIONS_TEXT)
    lines.append("")

    for chart in section.charts:
        lines.append(chart.to_markdown() + "\n")

    columns = section.matrix.columns
    lines.append("### Full Correlation Matrix\n")
    lines.append("| |" + "|".join(f" {c} " for c in columns) + "|")
    lines.append("|---|" + "|".join("---" for _ in columns) + "|")
    for row in columns:
        values = "|".join(f"{section.matrix.value(row, col):.3f}" for col in columns)
        lines.append(f"| **{row}** |" + values + "|")

    return "\n".join(lines)


def _render_feature_engineering(section: SectionBody, model: ReportModel) -> str:
    if not section.groups:
        return section.empty_text

    lines: list[str] = []
    if section.lead:
        lines.append(section.lead)
        lines.append("")
    for priority in FEATURE_PRIORITIES:
        group = section.group(priority)
        if not group or not group.findings:
            continue
        lines.append(f"### {_PRIORITY_HEADINGS[priority]}\n")
        lines.extend(f"- {finding.text}" for finding in group.findings)
        lines.append("")

    return "\n".join(lines)


_SECTION_RENDERERS = {
    SECTION_KEY_FINDINGS: _render_key_findings,
    SECTION_EXECUTIVE_SUMMARY: _render_executive_summary,
    SECTION_SCORECARD: _render_data_quality_scorecard,
    SECTION_DISTRIBUTIONS: _render_distributions,
    SECTION_CATEGORICAL_PROFILE: _render_categorical_profile,
    SECTION_TEMPORAL_PROFILE: _render_temporal_profile,
    SECTION_CORRELATIONS: _render_correlations,
    SECTION_GROUP_COMPARISONS: _render_group_comparisons,
    SECTION_FEATURE_ENGINEERING: _render_feature_engineering,
    SECTION_MODEL_READINESS: _render_model_readiness,
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _percent(rate: float | None) -> str:
    return "?" if rate is None else f"{rate * 100:.1f}%"


def _or_unknown(value: int | None) -> str:
    return "?" if value is None else str(value)
