"""Markdown view over a `ReportModel`.

Every function here is a pure function of the model — no tool-output dicts, no
pandas, no filesystem. The wording, headings and table layout a reader sees are
decided here and nowhere else, which is what lets a second view (the web
templates) present the same report differently without forking the content.
"""

from __future__ import annotations

from .model import (
    FEATURE_PRIORITIES,
    GROUP_FLAGGED_ASSUMPTIONS,
    GROUP_FLAGGED_COLUMNS,
    GROUP_NOTABLE_CORRELATIONS,
    PLACEHOLDER,
    SECTION_CORRELATIONS,
    SECTION_DISTRIBUTIONS,
    SECTION_EXECUTIVE_SUMMARY,
    SECTION_FEATURE_ENGINEERING,
    SECTION_SCORECARD,
    ColumnProfile,
    ReportModel,
    SectionBody,
)

_PLACEHOLDER = PLACEHOLDER  # kept for internal use

NO_CORRELATIONS_TEXT = "_No strong correlations found (|r| ≥ 0.3)._"

_PRIORITY_HEADINGS = {
    "high": "High Priority",
    "medium": "Medium Priority",
    "low": "Low Priority",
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


def _render_distributions(section: SectionBody, model: ReportModel) -> str:
    if not section.columns:
        return section.empty_text

    lines: list[str] = []
    for col in section.columns:
        lines.extend(_render_column_findings(col))
    return "\n".join(lines)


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


def _render_correlations(section: SectionBody, model: ReportModel) -> str:
    if section.matrix is None:
        return section.empty_text

    lines = ["### Notable Relationships\n"]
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
    for priority in FEATURE_PRIORITIES:
        group = section.group(priority)
        if not group or not group.findings:
            continue
        lines.append(f"### {_PRIORITY_HEADINGS[priority]}\n")
        lines.extend(f"- {finding.text}" for finding in group.findings)
        lines.append("")

    return "\n".join(lines)


_SECTION_RENDERERS = {
    SECTION_EXECUTIVE_SUMMARY: _render_executive_summary,
    SECTION_SCORECARD: _render_data_quality_scorecard,
    SECTION_DISTRIBUTIONS: _render_distributions,
    SECTION_CORRELATIONS: _render_correlations,
    SECTION_FEATURE_ENGINEERING: _render_feature_engineering,
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _percent(rate: float | None) -> str:
    return "?" if rate is None else f"{rate * 100:.1f}%"


def _or_unknown(value: int | None) -> str:
    return "?" if value is None else str(value)
