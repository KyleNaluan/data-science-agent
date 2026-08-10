"""The structured report the graph produces and the renderers consume.

Before this model existed, `render_report` read `tool_results` — raw tool
output dicts — and built markdown from them directly, so anything that wanted
the report in another form (a web template, a findings ranking, a diff between
two runs) had to re-parse markdown or re-derive the same shapes from the tool
dicts a second time.

The model is the seam: the graph populates it once (`report.builder`), and
markdown rendering (`report.renderer`) is a pure view over it. A second view
renders the same objects without touching the graph or the tools.

Everything here is frozen and free of pandas and of tool-output vocabulary, so
a view can be written against these types alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PLACEHOLDER = "_Not yet analyzed in this run._"

# Charts are written to a `charts/` subdirectory of output_dir and referenced
# by a relative link (CLAUDE.md).
CHARTS_DIR_NAME = "charts"

_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w\-]")

# Section identity. A view dispatches on these rather than on the section
# title, which is display text and may be reworded.
# Key Findings is first (issue D3): a ranked, evidence-linked summary the
# reader sees before anything else, directly addressing the "hard to track"
# complaint that motivated it (report.md section 1.3 / 2.7).
SECTION_KEY_FINDINGS = "key_findings"
SECTION_EXECUTIVE_SUMMARY = "executive_summary"
SECTION_SCORECARD = "data_quality_scorecard"
SECTION_DISTRIBUTIONS = "distributions"
SECTION_CATEGORICAL_PROFILE = "categorical_profile"
SECTION_TEMPORAL_PROFILE = "temporal_profile"
SECTION_CORRELATIONS = "correlations"
SECTION_GROUP_COMPARISONS = "group_comparisons"
SECTION_FEATURE_ENGINEERING = "feature_engineering"
SECTION_MODEL_READINESS = "model_readiness"

# Finding.severity vocabulary.
SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"

# Ranking weight for Key Findings (issue D3): severity is the primary key,
# confidence (Finding.confidence) the tiebreaker. Kept alongside the
# vocabulary it ranks rather than inside the builder, since a view that
# wants to re-sort findings itself needs the same weights.
SEVERITY_RANK = {SEVERITY_INFO: 0, SEVERITY_WARNING: 1, SEVERITY_CRITICAL: 2}

# FindingGroup.key vocabulary. Shared between the builder that fills the
# groups and the views that look them up.
GROUP_FLAGGED_COLUMNS = "flagged_columns"
GROUP_FLAGGED_ASSUMPTIONS = "flagged_assumptions"
GROUP_NOTABLE_CORRELATIONS = "notable_correlations"
FEATURE_PRIORITIES = ("high", "medium", "low")

# Model Readiness FindingGroup keys (issue #32).
GROUP_TARGET_CANDIDATES = "target_candidates"
GROUP_LEAKAGE_SUSPECTS = "leakage_suspects"
GROUP_MULTICOLLINEARITY = "multicollinearity"
GROUP_CARDINALITY_RISK = "cardinality_risk"
GROUP_CLASS_BALANCE = "class_balance"
MODEL_READINESS_GROUPS = (
    GROUP_TARGET_CANDIDATES,
    GROUP_LEAKAGE_SUSPECTS,
    GROUP_MULTICOLLINEARITY,
    GROUP_CARDINALITY_RISK,
    GROUP_CLASS_BALANCE,
)


def chart_filename(column: str, suffix: str = "") -> str:
    """Name of the chart file for a column, safe for any filesystem.

    The chart writer and the report both call this, so a column named
    `order date (utc)` cannot end up with a file under one name and a link
    under another.
    """
    safe = _UNSAFE_FILENAME_CHARS.sub("_", column)
    return f"{safe}{suffix}.png"


def chart_path(column: str, suffix: str = "") -> str:
    """Report-relative path to a column's chart."""
    return f"{CHARTS_DIR_NAME}/{chart_filename(column, suffix)}"


@dataclass(frozen=True)
class ChartRef:
    """A chart file on disk, referenced from the report.

    `path` is relative to the report's output directory (charts live in a
    `charts/` subdirectory per CLAUDE.md), which is what makes the markdown
    image link work from `report.md` and what a web view turns into a URL.
    """

    path: str
    alt: str

    def to_markdown(self) -> str:
        return f"![{self.alt}]({self.path})"


@dataclass(frozen=True)
class Finding:
    """One statement the report makes about the data.

    `text` is the claim, `detail` the supporting numbers, `chart` the evidence.
    `severity` and `confidence` are what the Key Findings section (issue D3)
    ranks by: severity primary, confidence the tiebreaker. `confidence`
    defaults to 1.0 — a deterministic aggregate statistic is certain by
    construction; an investigation's LLM-interpreted verdict (report.builder)
    is given a lower default since it is read, not computed.
    """

    text: str
    detail: str = ""
    severity: str = SEVERITY_INFO
    confidence: float = 1.0
    columns: tuple[str, ...] = ()
    source: str = ""  # the tool this came from
    chart: ChartRef | None = None


@dataclass(frozen=True)
class FindingGroup:
    """Findings a section presents together under one heading.

    `key` is semantic ("high", "flagged_columns"); the heading text a reader
    sees belongs to the view, not here.
    """

    key: str
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class ColumnProfile:
    """Everything the report knows about one column.

    Fields are optional because they arrive from different tools: schema
    inference fills the type and cardinality, missing-value analysis the
    missingness, distribution and outlier analysis the findings. A column that
    no analysis reached still gets a profile with just its name.
    """

    name: str
    inferred_type: str = ""
    null_rate: float | None = None
    unique_count: int | None = None
    is_ambiguous: bool = False
    ambiguity_reason: str = ""
    missing_count: int | None = None
    missing_rate: float | None = None
    imputation_recommendation: str = ""
    # Populated by schema_inference for categorical/boolean columns only
    # (issue #27); empty for every other type. Ordered most-frequent first,
    # already truncated to the tool's top-N -- this is a view, not a place
    # to re-rank or re-truncate it.
    top_value_counts: dict[str, int] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class CorrelationMatrix:
    """The full pairwise matrix, kept for rendering only.

    It never reaches the LLM — `CorrelationTool.to_llm_dict` drops it in favour
    of the ranked pairs (ADR-0002, issue #16).
    """

    columns: tuple[str, ...] = ()
    values: dict[str, dict[str, float]] = field(default_factory=dict)

    def value(self, row: str, col: str) -> float:
        return self.values.get(row, {}).get(col, 0.0)


@dataclass(frozen=True)
class SectionBody:
    """One report section's content, independent of how it is displayed.

    `empty_text` is what a view shows when the section carries no content —
    either because the tool never ran or because it ran and found nothing to
    report. The distinction matters to the reader, so the builder chooses the
    wording and the view renders it verbatim.
    """

    kind: str
    title: str
    lead: str = ""
    empty_text: str = PLACEHOLDER
    columns: tuple[ColumnProfile, ...] = ()
    groups: tuple[FindingGroup, ...] = ()
    charts: tuple[ChartRef, ...] = ()
    matrix: CorrelationMatrix | None = None

    def group(self, key: str) -> FindingGroup | None:
        for group in self.groups:
            if group.key == key:
                return group
        return None


@dataclass(frozen=True)
class ReportModel:
    """A whole report: dataset identity plus its fixed sections.

    The sections (see CLAUDE.md for the current canonical list) are always
    present even when empty — that invariant is the product's, not the
    renderer's, so it is enforced here in the builder's output rather than in
    any one view.
    """

    source_path: str = "unknown"
    row_count: int | None = None
    column_count: int | None = None
    sections: tuple[SectionBody, ...] = ()

    def section(self, kind: str) -> SectionBody | None:
        for section in self.sections:
            if section.kind == kind:
                return section
        return None
