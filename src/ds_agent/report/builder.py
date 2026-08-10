"""Turn accumulated tool output into a `ReportModel`.

This is the one place that knows the shape of each tool's `run()` dict. Views
(`report.renderer`, and later the web templates) read the model instead, so a
tool changing a key name is a one-file change here rather than a change in
every renderer.

Sections are always emitted, even when the tool behind them never ran — the
report's fixed section list (CLAUDE.md) is a property of the model, not of
any one view. A section that has nothing to say carries `empty_text` saying
which kind of nothing it is: the analysis did not run, or it ran and found
nothing.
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
    SEVERITY_RANK,
    SEVERITY_WARNING,
    ChartRef,
    ColumnProfile,
    CorrelationMatrix,
    Finding,
    FindingGroup,
    ReportModel,
    SectionBody,
    chart_path,
)

NO_COLUMNS_TEXT = "_No columns found._\n"
NO_NUMERIC_COLUMNS_TEXT = "_No numeric columns found for distribution analysis._\n"
NOT_ENOUGH_COLUMNS_TEXT = "_Not enough numeric columns for correlation analysis._\n"
NO_SUGGESTIONS_TEXT = "_No feature engineering suggestions generated for this dataset._\n"
NO_CATEGORICAL_COLUMNS_TEXT = "_No categorical columns found for profiling._\n"
NO_DATETIME_COLUMNS_TEXT = "_No datetime columns found for temporal analysis._\n"
NO_GROUP_COMPARISONS_TEXT = "_No valid numeric/categorical pairs found for group comparison._\n"
NO_READINESS_SIGNAL_TEXT = "_No model-readiness signals to report for this dataset._\n"
NO_KEY_FINDINGS_TEXT = "_No high-severity findings surfaced by this run._\n"

# Ranked list length (issue D3) — the same "cap and rank-first" shape
# group_comparison's max_pairs and correlation_analysis's top_n already use,
# so Key Findings stays a skim, not a second copy of every section.
MAX_KEY_FINDINGS = 10

# Confidence defaults for investigation-derived findings (report.builder,
# not report.model, since it is the builder that knows what "investigation"
# vs. "sweep" means). A completed hypothesis is an LLM's read of evidence,
# not a computed statistic, so it ranks below a sweep finding of the same
# severity by default; a budget-exhausted proposal has no evidence at all.
_INVESTIGATION_CONFIDENCE = 0.75
_UNEXECUTED_INVESTIGATION_CONFIDENCE = 0.2


def build_report_model(
    tool_results: dict,
    metadata: dict | None = None,
    flagged_assumptions: list[dict] | None = None,
    executive_summary: str | None = None,
    investigations: list[dict] | None = None,
) -> ReportModel:
    """Assemble the report model from a run's accumulated state.

    tool_results: keyed by tool name (e.g. "schema_inference" -> schema dict)
    metadata: optional dict with "csv_path" for the report header
    flagged_assumptions: uncertainty resolutions taken without asking the user
    executive_summary: the LLM's closing synthesis, if it produced one
    investigations: Phase B's hypothesis -> tool -> evidence -> verdict
      records (issue D2), folded into Key Findings (issue D3)
    """
    schema = tool_results.get("schema_inference")

    # Built before Key Findings so it can rank across everything else's
    # findings — Key Findings is derived from these, not a tenth data source.
    other_sections = (
        _executive_summary_section(executive_summary),
        _scorecard_section(
            schema,
            tool_results.get("missing_value_analysis"),
            flagged_assumptions,
        ),
        _distributions_section(
            tool_results.get("distribution_analysis"),
            tool_results.get("outlier_detection"),
        ),
        _categorical_profile_section(tool_results.get("categorical_profile")),
        _temporal_profile_section(tool_results.get("temporal_profile")),
        _correlations_section(tool_results.get("correlation_analysis")),
        _group_comparisons_section(tool_results.get("group_comparison")),
        _feature_engineering_section(tool_results.get("feature_suggestion")),
        _model_readiness_section(tool_results.get("model_readiness")),
    )

    return ReportModel(
        source_path=(metadata or {}).get("csv_path", "unknown"),
        row_count=schema.get("row_count") if schema else None,
        column_count=schema.get("column_count") if schema else None,
        sections=(_key_findings_section(other_sections, investigations),) + other_sections,
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _key_findings_section(
    other_sections: tuple[SectionBody, ...],
    investigations: list[dict] | None,
) -> SectionBody:
    """Rank every warning/critical finding across the other sections plus
    Phase B's investigation verdicts, severity first then confidence
    (issue D3). Routine info-level findings (a distribution that is merely
    symmetric, a low-cardinality categorical) are excluded — the point is a
    skim, and everything routine is still in its home section. Investigation
    findings are never excluded this way, budget-exhausted ones included,
    since a proposal the model couldn't afford to run is exactly the kind of
    thing a reader benefits from seeing even at low confidence.
    """
    candidates: list[Finding] = []
    for section in other_sections:
        for col in section.columns:
            candidates.extend(f for f in col.findings if f.severity != SEVERITY_INFO)
        for group in section.groups:
            candidates.extend(f for f in group.findings if f.severity != SEVERITY_INFO)
    candidates.extend(_investigation_finding(inv) for inv in (investigations or []))

    ranked = sorted(
        candidates,
        key=lambda f: (SEVERITY_RANK.get(f.severity, 0), f.confidence),
        reverse=True,
    )
    top = tuple(ranked[:MAX_KEY_FINDINGS])

    if not top:
        return SectionBody(
            kind=SECTION_KEY_FINDINGS,
            title="Key Findings",
            empty_text=NO_KEY_FINDINGS_TEXT,
        )

    return SectionBody(
        kind=SECTION_KEY_FINDINGS,
        title="Key Findings",
        empty_text=NO_KEY_FINDINGS_TEXT,
        groups=(FindingGroup(key="ranked", findings=top),),
    )


def _investigation_finding(investigation: dict) -> Finding:
    tool_name = investigation.get("tool_name", "?")
    hypothesis = investigation.get("hypothesis", "")

    if not investigation.get("executed", True):
        return Finding(
            text=f"Investigation proposed but not executed (budget exhausted): {hypothesis}",
            severity=SEVERITY_INFO,
            confidence=_UNEXECUTED_INVESTIGATION_CONFIDENCE,
            source=f"investigation:{tool_name}",
        )

    verdict = investigation.get("verdict")
    # Only a confirmed hypothesis is a warning worth a top-of-report skim; a
    # refuted or inconclusive one is a non-finding and must not outrank real
    # sweep findings in Key Findings. The classification is explicit
    # (investigation['verdict_status'], from the model's verdict marker in
    # agent/graph.py) — never inferred from the free-text verdict here. A
    # missing or unrecognised status defaults to INFO, so a false WARNING is
    # never the failure mode.
    verdict_status = investigation.get("verdict_status")
    severity = SEVERITY_WARNING if verdict_status == "confirmed" else SEVERITY_INFO
    return Finding(
        text=verdict or hypothesis,
        detail=f"- Hypothesis: {hypothesis} | Investigated via: {tool_name}",
        severity=severity,
        confidence=_INVESTIGATION_CONFIDENCE,
        source=f"investigation:{tool_name}",
    )


def _executive_summary_section(executive_summary: str | None) -> SectionBody:
    return SectionBody(
        kind=SECTION_EXECUTIVE_SUMMARY,
        title="Executive Summary",
        lead=executive_summary or "",
    )


def _scorecard_section(
    schema: dict | None,
    missing_value_data: dict | None,
    flagged_assumptions: list[dict] | None,
) -> SectionBody:
    if not schema:
        return SectionBody(kind=SECTION_SCORECARD, title="Data Quality Scorecard")

    schema_columns = schema.get("columns", [])
    if not schema_columns:
        # A schema with no columns says nothing about the data, so the
        # assumptions taken along the way have nothing to qualify.
        return SectionBody(
            kind=SECTION_SCORECARD,
            title="Data Quality Scorecard",
            empty_text=NO_COLUMNS_TEXT,
        )

    # Missingness is keyed by name rather than zipped by position: both tools
    # walk df.columns so the orders agree today, but a name lookup keeps a
    # future tool that profiles a subset from silently shifting every row.
    missing_by_column = {
        col["column"]: col for col in (missing_value_data or {}).get("columns", [])
    }

    columns = tuple(
        _column_profile(col, missing_by_column.get(col["name"]))
        for col in schema_columns
    )

    groups: list[FindingGroup] = []
    flagged_columns = tuple(
        Finding(
            text=col.ambiguity_reason,
            severity=SEVERITY_WARNING,
            columns=(col.name,),
            source="schema_inference",
        )
        for col in columns
        if col.is_ambiguous
    )
    if flagged_columns:
        groups.append(FindingGroup(key=GROUP_FLAGGED_COLUMNS, findings=flagged_columns))

    assumptions = tuple(
        Finding(
            text=_assumption_text(a),
            severity=SEVERITY_WARNING,
            columns=tuple(c for c in [a.get("context", {}).get("column")] if c),
            source="uncertainty",
        )
        for a in (flagged_assumptions or [])
    )
    if assumptions:
        groups.append(FindingGroup(key=GROUP_FLAGGED_ASSUMPTIONS, findings=assumptions))

    return SectionBody(
        kind=SECTION_SCORECARD,
        title="Data Quality Scorecard",
        empty_text=NO_COLUMNS_TEXT,
        columns=columns,
        groups=tuple(groups),
    )


def _distributions_section(
    dist_data: dict | None,
    outlier_data: dict | None,
) -> SectionBody:
    if not dist_data:
        # Outlier findings hang off the distribution columns, so with no
        # distribution analysis there is nothing to hang them on. Preserved
        # from the pre-model renderer, which reached the same dead end.
        return SectionBody(kind=SECTION_DISTRIBUTIONS, title="Distributions")

    outlier_by_column = {
        col["column"]: col for col in (outlier_data or {}).get("columns", [])
    }

    columns = tuple(
        ColumnProfile(
            name=col["column"],
            findings=_distribution_findings(col, outlier_by_column.get(col["column"])),
        )
        for col in dist_data.get("columns", [])
    )

    return SectionBody(
        kind=SECTION_DISTRIBUTIONS,
        title="Distributions",
        lead=_distributions_lead(dist_data, outlier_data),
        empty_text=NO_NUMERIC_COLUMNS_TEXT,
        columns=columns,
    )


def _categorical_profile_section(cat_data: dict | None) -> SectionBody:
    if not cat_data:
        # Tool never ran — the generic PLACEHOLDER, not the "ran and found
        # nothing" text below (same distinction every other section makes).
        return SectionBody(kind=SECTION_CATEGORICAL_PROFILE, title="Categorical Profile")

    columns = tuple(
        ColumnProfile(
            name=col["column"],
            unique_count=col.get("unique_count"),
            missing_count=col.get("missing_count"),
            missing_rate=col.get("missing_rate"),
            top_value_counts=col.get("value_counts") or {},
            findings=(
                Finding(
                    text=col["narrative"],
                    detail=_categorical_detail_line(col),
                    severity=SEVERITY_WARNING if col.get("rare_level_count") else SEVERITY_INFO,
                    columns=(col["column"],),
                    source="categorical_profile",
                ),
            ),
        )
        for col in cat_data.get("columns", [])
    )

    return SectionBody(
        kind=SECTION_CATEGORICAL_PROFILE,
        title="Categorical Profile",
        lead=_categorical_profile_lead(cat_data),
        empty_text=NO_CATEGORICAL_COLUMNS_TEXT,
        columns=columns,
    )


def _correlations_section(corr_data: dict | None) -> SectionBody:
    if not corr_data:
        return SectionBody(kind=SECTION_CORRELATIONS, title="Correlations")

    columns = corr_data.get("columns", [])
    if len(columns) < 2:
        return SectionBody(
            kind=SECTION_CORRELATIONS,
            title="Correlations",
            empty_text=NOT_ENOUGH_COLUMNS_TEXT,
        )

    notable = tuple(
        Finding(text=narrative, severity=SEVERITY_INFO, source="correlation_analysis")
        for narrative in corr_data.get("narrative_pairs", [])
    )

    return SectionBody(
        kind=SECTION_CORRELATIONS,
        title="Correlations",
        lead=_correlations_lead(corr_data),
        groups=(FindingGroup(key=GROUP_NOTABLE_CORRELATIONS, findings=notable),),
        charts=(ChartRef(path=chart_path("correlation_heatmap"), alt="Correlation Heatmap"),),
        matrix=CorrelationMatrix(
            columns=tuple(columns),
            values=corr_data.get("matrix", {}),
        ),
    )


def _feature_engineering_section(feat_data: dict | None) -> SectionBody:
    if feat_data is None:
        return SectionBody(
            kind=SECTION_FEATURE_ENGINEERING,
            title="Feature Engineering Recommendations",
        )

    suggestions = feat_data.get("suggestions", [])
    groups = tuple(
        FindingGroup(
            key=priority,
            findings=tuple(
                _suggestion_finding(s)
                for s in suggestions
                if s.get("priority") == priority
            ),
        )
        for priority in FEATURE_PRIORITIES
    )

    return SectionBody(
        kind=SECTION_FEATURE_ENGINEERING,
        title="Feature Engineering Recommendations",
        lead=_feature_engineering_lead(feat_data),
        empty_text=NO_SUGGESTIONS_TEXT,
        groups=tuple(g for g in groups if g.findings),
    )


def _temporal_profile_section(temporal_data: dict | None) -> SectionBody:
    if not temporal_data:
        return SectionBody(kind=SECTION_TEMPORAL_PROFILE, title="Temporal Profile")

    columns = tuple(
        ColumnProfile(
            name=col["column"],
            findings=(
                Finding(
                    text=col["narrative"],
                    detail=_temporal_detail_line(col),
                    severity=SEVERITY_WARNING if col.get("gap_count") else SEVERITY_INFO,
                    columns=(col["column"],),
                    source="temporal_profile",
                ),
            ),
        )
        for col in temporal_data.get("columns", [])
    )

    return SectionBody(
        kind=SECTION_TEMPORAL_PROFILE,
        title="Temporal Profile",
        lead=_temporal_profile_lead(temporal_data),
        empty_text=NO_DATETIME_COLUMNS_TEXT,
        columns=columns,
    )


def _group_comparisons_section(group_data: dict | None) -> SectionBody:
    if group_data is None:
        return SectionBody(kind=SECTION_GROUP_COMPARISONS, title="Group Comparisons")

    if not group_data.get("comparisons"):
        return SectionBody(
            kind=SECTION_GROUP_COMPARISONS,
            title="Group Comparisons",
            empty_text=NO_GROUP_COMPARISONS_TEXT,
        )

    columns = tuple(
        ColumnProfile(
            name=f"{comp['numeric']} by {comp['group_by']}",
            findings=(
                Finding(
                    text=comp["narrative"],
                    detail=_group_comparison_detail_line(comp),
                    severity=SEVERITY_INFO,
                    columns=(comp["numeric"], comp["group_by"]),
                    source="group_comparison",
                    chart=ChartRef(
                        path=chart_path(f"{comp['numeric']}_by_{comp['group_by']}"),
                        alt=f"{comp['numeric']} by {comp['group_by']}",
                    ),
                ),
            ),
        )
        for comp in group_data.get("comparisons", [])
    )

    return SectionBody(
        kind=SECTION_GROUP_COMPARISONS,
        title="Group Comparisons",
        lead=_group_comparisons_lead(group_data),
        empty_text=NO_GROUP_COMPARISONS_TEXT,
        columns=columns,
    )


def _model_readiness_section(readiness_data: dict | None) -> SectionBody:
    if readiness_data is None:
        return SectionBody(kind=SECTION_MODEL_READINESS, title="Model Readiness")

    group_specs = (
        (GROUP_TARGET_CANDIDATES, "target_candidates", SEVERITY_INFO),
        (GROUP_LEAKAGE_SUSPECTS, "leakage_suspects", SEVERITY_CRITICAL),
        (GROUP_MULTICOLLINEARITY, "multicollinearity_clusters", SEVERITY_WARNING),
        (GROUP_CARDINALITY_RISK, "cardinality_risks", SEVERITY_WARNING),
        (GROUP_CLASS_BALANCE, "class_balance_flags", SEVERITY_WARNING),
    )
    groups = tuple(
        FindingGroup(
            key=key,
            findings=tuple(
                Finding(
                    text=item["text"],
                    detail=item.get("detail", ""),
                    severity=severity,
                    columns=tuple(item.get("columns", [])),
                    source="model_readiness",
                )
                for item in readiness_data.get(data_key, [])
            ),
        )
        for key, data_key, severity in group_specs
    )

    lead = readiness_data.get("summary", "")

    return SectionBody(
        kind=SECTION_MODEL_READINESS,
        title="Model Readiness",
        lead=lead,
        empty_text=NO_READINESS_SIGNAL_TEXT,
        groups=tuple(g for g in groups if g.findings),
    )


# ---------------------------------------------------------------------------
# Deterministic section leads (issue D4)
#
# Every "narratable" section always gets one of these, computed purely from
# its own tool output -- no LLM involved. The graph (report_assembly,
# agent/graph.py) may replace it with an LLM-authored narrative from a
# configured narrator client; when no narrator is configured, or the call
# fails, this is what the reader sees. Each one is a synthesis (a count, a
# highlight), not a restatement of the per-item findings that render right
# underneath it -- the same job model_readiness's own `summary` (issue #32)
# already did, generalised to the other narratable sections.
# ---------------------------------------------------------------------------

def _distributions_lead(dist_data: dict, outlier_data: dict | None) -> str:
    n = len(dist_data.get("columns", []))
    outlier_cols = [
        col for col in (outlier_data or {}).get("columns", [])
        if col["iqr_method"]["outlier_count"] or col["zscore_method"]["outlier_count"]
    ]
    if outlier_cols:
        return f"{n} numeric column(s) profiled; {len(outlier_cols)} with detected outliers."
    return f"{n} numeric column(s) profiled."


def _categorical_profile_lead(cat_data: dict) -> str:
    cols = cat_data.get("columns", [])
    n_rare = sum(1 for c in cols if c.get("rare_level_count"))
    if n_rare:
        return f"{len(cols)} categorical column(s) profiled; {n_rare} with rare or imbalanced levels."
    return f"{len(cols)} categorical column(s) profiled."


def _temporal_profile_lead(temporal_data: dict) -> str:
    cols = temporal_data.get("columns", [])
    n_gaps = sum(1 for c in cols if c.get("gap_count"))
    if n_gaps:
        return f"{len(cols)} datetime column(s) profiled; {n_gaps} with detected gaps."
    return f"{len(cols)} datetime column(s) profiled."


def _correlations_lead(corr_data: dict) -> str:
    n = len(corr_data.get("narrative_pairs", []))
    if n:
        return f"{n} notable correlation(s) found (|r| ≥ 0.3)."
    return "No pairwise correlation exceeded the notability threshold (|r| ≥ 0.3)."


def _group_comparisons_lead(group_data: dict) -> str:
    n = len(group_data.get("comparisons", []))
    return f"{n} group comparison(s) found."


def _feature_engineering_lead(feat_data: dict) -> str:
    suggestions = feat_data.get("suggestions", [])
    by_priority = {
        p: sum(1 for s in suggestions if s.get("priority") == p) for p in FEATURE_PRIORITIES
    }
    parts = ", ".join(f"{by_priority[p]} {p}" for p in FEATURE_PRIORITIES if by_priority[p])
    if parts:
        return f"{len(suggestions)} suggestion(s) ({parts} priority)."
    return f"{len(suggestions)} suggestion(s)."


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def _column_profile(schema_col: dict, missing_col: dict | None) -> ColumnProfile:
    return ColumnProfile(
        name=schema_col["name"],
        inferred_type=schema_col.get("inferred_type", ""),
        null_rate=schema_col.get("null_rate"),
        unique_count=schema_col.get("unique_count"),
        is_ambiguous=bool(schema_col.get("is_ambiguous")),
        ambiguity_reason=schema_col.get("ambiguity_reason", "") or "",
        missing_count=(missing_col or {}).get("missing_count"),
        missing_rate=(missing_col or {}).get("missing_rate"),
        imputation_recommendation=(missing_col or {}).get("imputation_recommendation", ""),
        top_value_counts=schema_col.get("top_value_counts") or {},
    )


def _categorical_detail_line(col: dict) -> str:
    ratio = col.get("imbalance_ratio")
    ratio_text = f"{ratio:.2f}x" if ratio is not None else "n/a"
    return (
        f"- Unique levels: {col['unique_count']} | Imbalance ratio: {ratio_text} | "
        f"Rare levels: {col['rare_level_count']} | Entropy: {col['normalized_entropy']:.2f}"
    )


def _temporal_detail_line(col: dict) -> str:
    return (
        f"- Range: {col['min_date']} to {col['max_date']} ({col['span_days']} days) | "
        f"Granularity: {col['granularity']} | Gaps: {col['gap_count']} | "
        f"Trend: {col['trend_direction']}"
    )


def _group_comparison_detail_line(comp: dict) -> str:
    return (
        f"- {comp['effect_size_label']}={comp['effect_size']:.3f} "
        f"({comp['effect_magnitude']} effect) | Groups: {comp['group_count']}"
    )


def _distribution_findings(dist_col: dict, outlier_col: dict | None) -> tuple[Finding, ...]:
    name = dist_col["column"]
    findings = [
        Finding(
            text=dist_col["narrative"],
            detail=(
                f"- Skew: {dist_col['skew']:.4f} | "
                f"Excess kurtosis: {dist_col['kurtosis']:.4f} | "
                f"n={dist_col['sample_count']}"
            ),
            severity=SEVERITY_INFO,
            columns=(name,),
            source="distribution_analysis",
            chart=ChartRef(path=chart_path(name), alt=f"{name} histogram"),
        )
    ]

    if outlier_col:
        iqr_count = outlier_col["iqr_method"]["outlier_count"]
        zscore_count = outlier_col["zscore_method"]["outlier_count"]
        findings.append(
            Finding(
                text=outlier_col["narrative"],
                detail=f"- IQR outliers: {iqr_count} | Z-score outliers: {zscore_count}",
                severity=SEVERITY_WARNING if iqr_count or zscore_count else SEVERITY_INFO,
                columns=(name,),
                source="outlier_detection",
                chart=ChartRef(path=chart_path(name, "_outliers"), alt=f"{name} outliers"),
            )
        )

    return tuple(findings)


def _suggestion_finding(suggestion: dict) -> Finding:
    columns = tuple(suggestion.get("columns", []))
    column_display = " × ".join(f"**{c}**" for c in columns) if columns else "?"
    suggestion_type = suggestion.get("suggestion_type", "").replace("_", " ").title()
    return Finding(
        text=f"**{suggestion_type}** — {column_display}: {suggestion.get('rationale', '')}",
        severity=SEVERITY_INFO,
        columns=columns,
        source="feature_suggestion",
    )


def _assumption_text(assumption: dict) -> str:
    """Render one uncertainty resolution as the sentence the reader gets.

    Keyed by trigger type, matching `uncertainty.py`'s generic mechanism: a new
    trigger type that has no case here still gets the closing generic line
    rather than disappearing from the report.
    """
    ctx = assumption.get("context", {})
    trigger_type = assumption.get("trigger_type", "")

    if trigger_type == "ambiguous_column_type":
        return (
            f"**{ctx.get('column', '?')}**: type assumed to be "
            f"`{assumption.get('assumption', '?')}` ({ctx.get('ambiguity_reason', '')})"
        )
    if trigger_type == "tiny_dataset":
        return (
            f"**tiny_dataset**: dataset has only {ctx.get('row_count', '?')} rows; "
            "analysis proceeded with defaults"
        )
    if trigger_type == "high_missing_rate":
        return (
            f"**{ctx.get('column', '?')}**: {ctx.get('missing_rate', 0) * 100:.1f}% "
            f"missing values — {ctx.get('imputation_recommendation', '')}"
        )
    if trigger_type == "conflicting_schema_hints":
        return (
            f"**{ctx.get('column', '?')}**: schema file specifies "
            f"`{ctx.get('hint_type', '?')}`, inference suggested "
            f"`{ctx.get('inferred_type', '?')}` — used schema file hint"
        )
    if trigger_type == "ambiguous_join_key":
        candidates = ctx.get("candidates", [])
        suffix = f" ({candidates[0]})" if candidates else ""
        return f"**ambiguous_join_key**: proceeded with best join candidate{suffix}"

    return f"**{trigger_type}**: assumed `{assumption.get('assumption', '?')}`"


__all__ = ["build_report_model"]
