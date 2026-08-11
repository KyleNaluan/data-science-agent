from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, StateGraph

from ..config import ThresholdConfig, load_thresholds
from ..llm.base import LLMClient
from ..llm.roles import LLMClientMap
from ..report.builder import build_report_model
from ..report.model import (
    SECTION_CATEGORICAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_DISTRIBUTIONS,
    SECTION_FEATURE_ENGINEERING,
    SECTION_GROUP_COMPARISONS,
    SECTION_MODEL_READINESS,
    SECTION_TEMPORAL_PROFILE,
    ReportModel,
    SectionBody,
    chart_filename,
)
from ..report.renderer import render_report
from ..tools.base import Tool
from ..tools.join_key import JoinKeyInferenceTool
from ..tools.schema_inference import parse_datetime_columns
from ..uncertainty import (
    TINY_DATASET_THRESHOLD,
    CheckpointHandler,
    UncertaintyTrigger,
    handle_uncertainty,
    is_interactive,
)
from .state import AgentState

# Issue D4: sections with a per-section narrative worth writing. Excludes
# Key Findings (derived from these, not a source itself), Executive Summary
# (already Phase B's own synthesis), and Data Quality Scorecard (tabular).
_NARRATABLE_SECTIONS = frozenset({
    SECTION_DISTRIBUTIONS,
    SECTION_CATEGORICAL_PROFILE,
    SECTION_TEMPORAL_PROFILE,
    SECTION_CORRELATIONS,
    SECTION_GROUP_COMPARISONS,
    SECTION_FEATURE_ENGINEERING,
    SECTION_MODEL_READINESS,
})

_NARRATIVE_TOOL_NAME = "write_section_narrative"
_NARRATIVE_TOOL_DEF = {
    "name": _NARRATIVE_TOOL_NAME,
    "description": (
        "Write a short narrative (2-4 sentences) synthesizing this report "
        "section's aggregate findings for a human reader."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "narrative": {
                "type": "string",
                "description": "The narrative paragraph, 2-4 sentences.",
            },
        },
        "required": ["narrative"],
    },
}

_NARRATIVE_SYSTEM_PROMPT = """\
You are writing the opening narrative for one section of a data-analysis \
report. Its aggregate findings are in the message below; the detailed \
per-item findings render underneath your narrative, so synthesize what they \
mean together rather than restating them one by one.
IMPORTANT: You must never request or reference individual rows of data.

Respond ONLY by calling the write_section_narrative tool with a 2-4 \
sentence narrative for a non-technical stakeholder.
"""

# Phase B (ADR-0003, issue D2): the LLM investigates what the sweep found,
# under a bounded follow-up-call budget, stating a hypothesis before each
# tool call and a verdict once its evidence comes back. It may only call the
# tools the sweep already used (ADR-0001 is untouched -- fixed, predefined
# tools; only *which question to ask next* is the model's decision now).
#
# This prompt is deliberately static -- no per-turn interpolation (issue F2:
# Anthropic prompt caching). It used to embed the remaining call budget
# inline (`{remaining}`), which meant the system prompt differed on every
# turn of the loop below and could never be served from cache: with the very
# thing prompt caching hashes on (the request prefix) changing every call,
# every turn would pay the cache-write premium and never get a cache read.
# The budget is now communicated per turn via `_append_budget_reminder`
# instead, on the growing `messages` list, where cache_control (see
# `llm/anthropic.py`) is expected to land anyway -- so the [tools + system]
# prefix, and increasingly the conversation history itself, are byte-
# identical call over call within a run and actually get served from cache.
_INVESTIGATION_SYSTEM_PROMPT = """\
You are a data science agent investigating the results of a completed, \
deterministic exploratory-analysis sweep. The sweep's results are in the \
message below. You may call the same tools the sweep already used, with \
arguments of your own choosing, to follow up on something those results \
raised.
IMPORTANT: You must never request or reference individual rows of data.

Each user turn tells you how many follow-up tool calls you have left. \
Before each tool call, state in one sentence what you expect to find (a \
hypothesis), then call exactly one tool. After a tool call's result comes \
back, open your next reply with a one-word verdict marker — exactly one of \
CONFIRMED:, REFUTED:, or INCONCLUSIVE: — followed by a one-sentence \
justification citing the evidence. Use REFUTED: or INCONCLUSIVE: honestly \
when the evidence does not support the hypothesis; a non-finding is a real \
result, not a failure.

When you are done investigating, or your budget reaches zero, stop calling \
tools and respond with a 3-5 sentence executive summary of the sweep and \
your investigation findings for a non-technical stakeholder. Reference \
specific column names and numeric values. Do not reference individual \
data rows.
"""


def _append_budget_reminder(messages: list[dict], remaining: int) -> None:
    """Append this turn's remaining-budget reminder onto the last message.

    Mutates `messages` in place. Handles both shapes the last message's
    content can take: a bare string (the seed message) or a list of content
    blocks (a tool_result turn) -- appending a plain text block either way.
    """
    reminder = f"[{remaining} follow-up tool call(s) remaining this run.]"
    last = messages[-1]
    if isinstance(last["content"], str):
        last["content"] = f"{last['content']}\n\n{reminder}"
    else:
        last["content"] = [*last["content"], {"type": "text", "text": reminder}]


def _col_summary(df: pd.DataFrame) -> str:
    parts = []
    for col in df.columns:
        parts.append(f"  - {col} ({df[col].dtype})")
    return "\n".join(parts)


def _build_investigation_seed_message(df: pd.DataFrame, csv_path: str, projected_results: dict) -> dict:
    body = (
        f"A deterministic analysis sweep already ran against this dataset.\n\n"
        f"File: {csv_path}\n"
        f"Shape: {len(df)} rows × {len(df.columns)} columns\n"
        f"Columns:\n{_col_summary(df)}\n\n"
        f"Sweep results (aggregate projections, one entry per tool):\n"
        f"{json.dumps(projected_results, indent=2, default=str)}"
    )
    return {"role": "user", "content": body}


def _extract_tool_use_blocks(message: dict) -> list[dict]:
    content = message.get("content") or []
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]


def _extract_reasoning_text(message: dict) -> str:
    content = message.get("content") or []
    texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    return " ".join(texts).strip()


# Explicit verdict classification (issue D2 follow-up): Phase B's system prompt
# instructs the model to open each verdict with a literal CONFIRMED:/REFUTED:/
# INCONCLUSIVE: marker. We classify off that marker word alone — never off the
# sentiment of the free text — so a refuted or inconclusive hypothesis is a
# non-finding that report.builder keeps at INFO rather than promoting to a
# WARNING in Key Findings. Anything unmarked or ambiguous defaults to
# inconclusive: a missing marker must never be read as a confirmation.
VERDICT_CONFIRMED = "confirmed"
VERDICT_REFUTED = "refuted"
VERDICT_INCONCLUSIVE = "inconclusive"


def _classify_verdict(text: str | None) -> str:
    match = re.match(r"\s*([a-zA-Z]+)", text or "")
    if match:
        word = match.group(1).lower()
        if word == VERDICT_CONFIRMED:
            return VERDICT_CONFIRMED
        if word == VERDICT_REFUTED:
            return VERDICT_REFUTED
    return VERDICT_INCONCLUSIVE


def _investigation_trace_entry(step: int, investigation: dict) -> dict:
    return {
        "step": step,
        "phase": "investigation",
        "reasoning": investigation["hypothesis"],
        "tool_name": investigation["tool_name"],
        "tool_args": investigation["tool_args"],
        "tool_output": investigation["evidence"],
        "verdict": investigation.get("verdict"),
        "verdict_status": investigation.get("verdict_status"),
    }


# ---------------------------------------------------------------------------
# Uncertainty (fired incrementally during the sweep -- ADR-0003: "Uncertainty
# triggers stay where they are -- they fire during the sweep")
# ---------------------------------------------------------------------------

def _assumption_key(a: dict) -> tuple[str, str]:
    ctx = a.get("context", {})
    tt = a.get("trigger_type", "")
    col = ctx.get("column") or ctx.get("trigger_id") or ""
    return (tt, col)


def _apply_type_overrides(schema: dict, type_overrides: dict[str, str]) -> dict:
    updated_cols = [
        {**col, "inferred_type": type_overrides[col["name"]], "is_ambiguous": False}
        if col["name"] in type_overrides else col
        for col in schema.get("columns", [])
    ]
    return {**schema, "columns": updated_cols}


def _evaluate_uncertainty(
    tool_results: dict,
    existing_checked: set[tuple[str, str]],
    interactive: bool,
    thresholds: ThresholdConfig,
    schema_hints: dict[str, str] | None,
    handler: CheckpointHandler | None = None,
) -> tuple[list[dict], dict[str, str], set[tuple[str, str]]]:
    """One pass of every uncertainty trigger over the tool results seen so far.

    Mirrors the checks the pre-Phase-3 per-turn `uncertainty_check` node ran,
    as a plain function the sweep calls incrementally: once after
    schema_inference (tiny dataset, ambiguous types, schema-hint conflicts)
    and once after missing_value_analysis (high missing rate), so later sweep
    tools see corrected types (issue #17) exactly as before. `existing_checked`
    dedupes across those calls the same way the old node deduped across turns.

    handler: forwarded to every `handle_uncertainty` call below unchanged
    (section 3.1's blocker #2) -- None keeps today's Cli/AutoDefault
    behavior; a `WebHandler` (issue E4) pauses this call until a human
    answers instead.

    Returns a third element, `newly_checked`: every trigger key evaluated in
    this pass, flagged or not. A trigger a human explicitly answers (via
    CliHandler or WebHandler) returns no FlaggedAssumption -- the caller's
    dedup set must still record it as checked, or the tiny_dataset trigger
    (evaluated on both the schema_inference and missing_value_analysis
    passes, since both share this function) asks the same question twice
    within one sweep whenever nothing was silently defaulted (issue E4).
    """
    new_flagged: list[dict] = []
    type_overrides: dict[str, str] = {}
    newly_checked: set[tuple[str, str]] = set()

    schema = tool_results.get("schema_inference")
    if schema:
        row_count = schema.get("row_count", 0)
        tiny_key = ("tiny_dataset", "__tiny_dataset__")
        if row_count < TINY_DATASET_THRESHOLD and tiny_key not in existing_checked:
            trigger = UncertaintyTrigger(
                trigger_type="tiny_dataset",
                question=(
                    f"Dataset has only {row_count} rows "
                    f"(minimum recommended: {TINY_DATASET_THRESHOLD}). "
                    "Statistical findings may be unreliable. Proceed with defaults?"
                ),
                default="proceed",
                context={"trigger_id": "__tiny_dataset__", "row_count": row_count},
            )
            _, assumption = handle_uncertainty(trigger, interactive=interactive, handler=handler)
            newly_checked.add(tiny_key)
            if assumption:
                new_flagged.append(assumption.to_dict())

        for col in schema.get("columns", []):
            if not col.get("is_ambiguous"):
                continue
            col_name = col["name"]
            check_key = ("ambiguous_column_type", col_name)
            if check_key in existing_checked:
                continue
            trigger = UncertaintyTrigger(
                trigger_type="ambiguous_column_type",
                question=(
                    f"Column '{col_name}' has an ambiguous type: "
                    f"{col.get('ambiguity_reason', '')}. "
                    f"Inferred as '{col['inferred_type']}'. "
                    "What is its true type? "
                    "(numeric / categorical / datetime / identifier / boolean / text)"
                ),
                default=col["inferred_type"],
                context={
                    "column": col_name,
                    "ambiguity_reason": col.get("ambiguity_reason", ""),
                },
            )
            resolved, assumption = handle_uncertainty(trigger, interactive=interactive, handler=handler)
            newly_checked.add(check_key)
            if assumption:
                new_flagged.append(assumption.to_dict())
            else:
                type_overrides[col_name] = resolved

        if schema_hints:
            for col in schema.get("columns", []):
                col_name = col["name"]
                if col_name not in schema_hints:
                    continue
                hint_type = schema_hints[col_name]
                inferred_type = col["inferred_type"]
                check_key = ("conflicting_schema_hints", col_name)
                if check_key in existing_checked:
                    continue
                if hint_type != inferred_type:
                    trigger = UncertaintyTrigger(
                        trigger_type="conflicting_schema_hints",
                        question=(
                            f"Schema file specifies '{col_name}' as '{hint_type}', "
                            f"but inference suggests '{inferred_type}'. "
                            "Which type should be used?"
                        ),
                        default=hint_type,
                        context={
                            "column": col_name,
                            "hint_type": hint_type,
                            "inferred_type": inferred_type,
                        },
                    )
                    resolved, assumption = handle_uncertainty(trigger, interactive=interactive, handler=handler)
                    newly_checked.add(check_key)
                    if assumption:
                        new_flagged.append(assumption.to_dict())
                    else:
                        type_overrides[col_name] = resolved

    mv_data = tool_results.get("missing_value_analysis")
    if mv_data:
        mv_threshold = thresholds.missing_value_rate
        for col in mv_data.get("columns", []):
            col_name = col["column"]
            check_key = ("high_missing_rate", col_name)
            if check_key in existing_checked:
                continue
            if col["missing_rate"] > mv_threshold:
                trigger = UncertaintyTrigger(
                    trigger_type="high_missing_rate",
                    question=(
                        f"Column '{col_name}' has {col['missing_rate'] * 100:.1f}% missing values "
                        f"(threshold: {mv_threshold * 100:.0f}%). "
                        f"Recommendation: {col['imputation_recommendation']}. "
                        "Proceed with analysis?"
                    ),
                    default="proceed",
                    context={
                        "column": col_name,
                        "missing_rate": col["missing_rate"],
                        "threshold": mv_threshold,
                        "imputation_recommendation": col["imputation_recommendation"],
                    },
                )
                _, assumption = handle_uncertainty(trigger, interactive=interactive, handler=handler)
                newly_checked.add(check_key)
                if assumption:
                    new_flagged.append(assumption.to_dict())

    return new_flagged, type_overrides, newly_checked


# ---------------------------------------------------------------------------
# Per-section narrative (issue D4)
#
# Off by default: narration only fires when a caller explicitly configures a
# narrator client (build_graph(narrator_client=...), D5 formalizes this into
# a per-role client map). report.builder already gives every narratable
# section a deterministic lead computed from its own tool output with no LLM
# involved; this replaces it with a bounded, structured-output call when
# available and falls back to that deterministic lead on any failure.
# ---------------------------------------------------------------------------

def _section_payload(section: SectionBody) -> dict:
    """The aggregate-only data a narrator sees for one section — the same
    Finding.text/detail strings the reader sees, never raw tool output or a
    row (ADR-0002 holds transitively: these are already tool projections)."""
    return {
        "title": section.title,
        "lead": section.lead,
        "columns": [
            {
                "name": col.name,
                "findings": [{"text": f.text, "detail": f.detail} for f in col.findings],
            }
            for col in section.columns
        ],
        "groups": [
            {
                "key": group.key,
                "findings": [{"text": f.text, "detail": f.detail} for f in group.findings],
            }
            for group in section.groups
        ],
    }


def _narrate_section(narrator: LLMClient, section: SectionBody) -> str | None:
    """One bounded structured-output call for this section's narrative.
    Returns None on any failure — the caller keeps the deterministic lead
    report.builder already computed.
    """
    payload = _section_payload(section)
    try:
        response = narrator.complete(
            system=_NARRATIVE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": json.dumps(payload, default=str)}],
            tools=[_NARRATIVE_TOOL_DEF],
        )
    except Exception:
        return None

    for block in _extract_tool_use_blocks(response):
        if block.get("name") != _NARRATIVE_TOOL_NAME:
            continue
        narrative = (block.get("input") or {}).get("narrative")
        if isinstance(narrative, str) and narrative.strip():
            return narrative.strip()
    return None


def _apply_section_narratives(narrator: LLMClient | None, model: ReportModel) -> ReportModel:
    if narrator is None:
        return model

    new_sections = []
    for section in model.sections:
        has_content = section.columns or section.groups
        if section.kind in _NARRATABLE_SECTIONS and has_content:
            narrative = _narrate_section(narrator, section)
            if narrative:
                section = dataclasses.replace(section, lead=narrative)
        new_sections.append(section)

    return dataclasses.replace(model, sections=tuple(new_sections))


# ---------------------------------------------------------------------------
# Chart generation helpers (called from the deliver node)
# ---------------------------------------------------------------------------

def _generate_histograms(dist_columns: list[dict], charts_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for col in dist_columns:
        counts = col["bin_counts"]
        edges = col["bin_edges"]
        if not counts or not edges:
            continue

        widths = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            edges[:-1], counts, width=widths, align="edge",
            color="steelblue", edgecolor="white", linewidth=0.5,
        )
        ax.set_title(f"Distribution of {col['column']}")
        ax.set_xlabel(col["column"])
        ax.set_ylabel("Count")
        ax.text(
            0.98, 0.97,
            f"skew={col.get('skew', 0):.2f}, kurt={col.get('kurtosis', 0):.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="gray",
        )
        fig.tight_layout()
        fig.savefig(charts_dir / chart_filename(col["column"]), dpi=96)
        plt.close(fig)


def _generate_outlier_plots(
    outlier_columns: list[dict],
    df: pd.DataFrame,
    charts_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for col in outlier_columns:
        col_name = col["column"]
        if col_name not in df.columns:
            continue

        series = df[col_name].dropna()
        if len(series) == 0:
            continue

        iqr_indices = set(col["iqr_method"]["outlier_indices"])

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot(series.values, orientation="horizontal", widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="steelblue", alpha=0.6),
                   medianprops=dict(color="white", linewidth=2))

        if iqr_indices:
            outlier_vals = series[series.index.isin(iqr_indices)].values
            ax.scatter(outlier_vals, [1] * len(outlier_vals),
                       color="crimson", s=50, zorder=5,
                       label=f"IQR outliers (n={len(outlier_vals)})")
            ax.legend(fontsize=8)

        ax.set_title(f"Outliers: {col_name}")
        ax.set_xlabel(col_name)
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(charts_dir / chart_filename(col_name, "_outliers"), dpi=96)
        plt.close(fig)


def _generate_group_comparison_boxplots(
    comparisons: list[dict],
    df: pd.DataFrame,
    charts_dir: Path,
) -> None:
    """One grouped boxplot per retained comparison (issue #31).

    Redrawn from `state["df"]` rather than from the tool's own output, same
    as the histogram/outlier-plot generators above — `group_comparison`'s
    `run()` returns per-group summary stats only (ADR-0002), not raw values,
    so the chart needs the DataFrame that never reaches the LLM.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for comp in comparisons:
        numeric_col = comp["numeric"]
        group_col = comp["group_by"]
        if numeric_col not in df.columns or group_col not in df.columns:
            continue

        sub = df[[numeric_col, group_col]].dropna()
        group_keys = sub[group_col].astype(str)

        data, labels = [], []
        for level_stats in comp["groups"]:
            level = level_stats["level"]
            values = sub.loc[group_keys == level, numeric_col]
            if len(values) == 0:
                continue
            data.append(values.values)
            labels.append(level)

        if len(data) < 2:
            continue

        fig, ax = plt.subplots(figsize=(max(6, len(data) * 1.5), 4.5))
        ax.boxplot(
            data, tick_labels=labels, patch_artist=True,
            boxprops=dict(facecolor="steelblue", alpha=0.6),
            medianprops=dict(color="white", linewidth=2),
        )
        ax.set_title(f"{numeric_col} by {group_col}")
        ax.set_xlabel(group_col)
        ax.set_ylabel(numeric_col)
        ax.text(
            0.98, 0.97,
            f"{comp['effect_size_label']}={comp['effect_size']:.2f} ({comp['effect_magnitude']})",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="gray",
        )
        fig.tight_layout()
        fig.savefig(
            charts_dir / chart_filename(f"{numeric_col}_by_{group_col}"), dpi=96
        )
        plt.close(fig)


def _generate_correlation_heatmap(corr_data: dict, charts_dir: Path) -> None:
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = corr_data.get("matrix", {})
    columns = corr_data.get("columns", [])
    if not columns or len(columns) < 2:
        return

    n = len(columns)
    arr = np.zeros((n, n))
    for i, col_a in enumerate(columns):
        for j, col_b in enumerate(columns):
            v = matrix.get(col_a, {}).get(col_b, 0.0)
            arr[i, j] = v if math.isfinite(v) else 0.0

    fig_size = max(6, n * 0.8)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(columns, fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(arr[i, j]) < 0.7 else "white")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation Heatmap (Pearson r)")
    fig.tight_layout()
    fig.savefig(charts_dir / chart_filename("correlation_heatmap"), dpi=96)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(
    llm_client: LLMClient | LLMClientMap | None,
    tools: list[Tool],
    interactive: bool | None = None,
    thresholds: ThresholdConfig | None = None,
    schema_hints: dict[str, str] | None = None,
    narrator_client: LLMClient | None = None,
    checkpoint_handler: CheckpointHandler | None = None,
) -> Any:
    """
    Build and compile the LangGraph state machine.

    Graph flow (ADR-0003, the two-phase loop):
      ingest → sweep → investigate → report_assembly → deliver → END

    sweep is Phase A: every tool in `tools` runs deterministically, in order,
    with zero LLM calls (issue D1). investigate is Phase B: the LLM's turn,
    scoped to what the sweep found (issue D2).

    llm_client: the investigator (Phase B). Either a bare `LLMClient`, an
      `LLMClientMap` (issue D5), or None. None runs the sweep with no LLM
      phase at all -- the report is still complete, just without an
      executive summary or investigation findings (ADR-0003's "the model
      becomes an enhancement, not a dependency").

    interactive controls the uncertainty checkpoint behaviour:
      None  → auto-detect via sys.stdin.isatty() at runtime
      True  → always prompt the user
      False → always apply defaults and record FlaggedAssumptions (test mode)

    thresholds: ThresholdConfig controlling when uncertainty triggers fire.
      None → load from ds_agent.toml / built-in defaults.

    schema_hints: pre-parsed column→type mapping from an optional schema file.
      None → no schema hints applied.

    narrator_client: LLMClient used for per-section narrative synthesis
      (issue D4). Resolution order: this parameter, if given, always wins;
      otherwise, if `llm_client` is an `LLMClientMap`, its `.narrator` is
      used (defaulting to its `.investigator` when the map itself didn't
      specify one — issue D5's "a single injected client continues to work
      for both roles" default); otherwise narration is disabled. A bare
      `llm_client` (the pre-D5 call shape almost every test and caller
      still uses) therefore keeps narration off by default and makes zero
      extra LLM calls, exactly as issue D4 shipped it — reusing a single
      client for both roles is an explicit `LLMClientMap`, not implicit.

    checkpoint_handler: how every uncertainty trigger raised during this run
      is answered (report.md section 3.1's blocker #2). None (the default,
      what every caller before issue E4 passes) keeps the existing
      behaviour unchanged: `handle_uncertainty` falls back to
      `default_handler(interactive)` -- `CliHandler` at a terminal,
      `AutoDefaultHandler` otherwise. A `WebHandler` (ds_agent_web) pauses
      the run and waits for a human to answer through the web UI instead;
      any `CheckpointHandler` works here, since the graph never constructs
      one itself.
    """
    if isinstance(llm_client, LLMClientMap):
        _investigator = llm_client.investigator
        _narrator = narrator_client if narrator_client is not None else llm_client.narrator
    else:
        _investigator = llm_client
        _narrator = narrator_client

    tool_map: dict[str, Tool] = {t.name: t for t in tools}
    tool_defs = [t.to_anthropic_def() for t in tools]
    _thresholds = thresholds if thresholds is not None else load_thresholds()
    _investigation_budget = _thresholds.investigation_call_budget
    _join_tool = JoinKeyInferenceTool()

    def ingest(state: AgentState) -> dict:
        # Datetime-looking string columns are parsed into real datetime64
        # values here, before any tool or the schema hint check sees the
        # DataFrame — see parse_datetime_columns (issue #26).
        df = parse_datetime_columns(pd.read_csv(state["csv_path"]))
        flagged: list[dict] = []

        extra_paths = state.get("extra_csv_paths") or []
        if extra_paths:
            _interactive = interactive if interactive is not None else is_interactive()
            extra_df = parse_datetime_columns(pd.read_csv(extra_paths[0]))
            join_result = _join_tool.run(df, extra_df=extra_df)
            confidence = join_result["confidence"]
            candidates = join_result["candidates"]

            if confidence == "high" and join_result["best_candidate"]:
                best = join_result["best_candidate"]
                df = df.merge(
                    extra_df,
                    left_on=best["col_a"],
                    right_on=best["col_b"],
                    how="inner",
                )
            elif candidates:
                best = candidates[0]
                trigger = UncertaintyTrigger(
                    trigger_type="ambiguous_join_key",
                    question=(
                        f"Found {len(candidates)} join key candidate(s). "
                        f"Best: '{best['col_a']}' ↔ '{best['col_b']}' "
                        f"(score={best['score']:.2f}, confidence={confidence}). "
                        "Proceed with best candidate?"
                    ),
                    default="proceed",
                    context={
                        "candidates": [
                            f"{c['col_a']}↔{c['col_b']}" for c in candidates[:3]
                        ],
                        "best_col_a": best["col_a"],
                        "best_col_b": best["col_b"],
                        "confidence": confidence,
                    },
                )
                _, assumption = handle_uncertainty(
                    trigger, interactive=_interactive, handler=checkpoint_handler
                )
                if assumption:
                    flagged.append(assumption.to_dict())
                # Proceed with best candidate regardless (default = "proceed")
                df = df.merge(
                    extra_df,
                    left_on=best["col_a"],
                    right_on=best["col_b"],
                    how="inner",
                )

        return {
            "df": df,
            "tool_results": {},
            "trace_entries": [],
            "report_model": None,
            "report": "",
            "flagged_assumptions": flagged,
            "executive_summary": None,
            "investigations": [],
        }

    def sweep(state: AgentState) -> dict:
        """Phase A (ADR-0003, issue D1): deterministic tool sweep, zero LLM calls.

        Runs every tool in `tools` order, threading corrected column types
        the same way the old LLM-dispatched loop did, and firing uncertainty
        checks incrementally so downstream tools in the same sweep see
        corrected types.
        """
        df = state["df"]
        _interactive = interactive if interactive is not None else is_interactive()

        tool_results: dict = {}
        trace_entries: list[dict] = []
        new_flagged: list[dict] = []
        seen = list(state["flagged_assumptions"])
        # Every trigger key evaluated so far in this sweep, whether or not it
        # produced a FlaggedAssumption. Tracked separately from `seen`
        # because a trigger a human explicitly answers (CliHandler,
        # WebHandler) never flags one -- deriving "already checked" purely
        # from `seen` re-asks that same question on the next pass below
        # (issue E4; tiny_dataset is evaluated on both the schema_inference
        # and missing_value_analysis passes).
        checked_keys: set[tuple[str, str]] = {_assumption_key(a) for a in seen}

        for i, tool in enumerate(tools):
            schema = tool_results.get("schema_inference")
            column_types = (
                {col["name"]: col["inferred_type"] for col in schema.get("columns", [])}
                if schema else None
            )
            output = tool.run(df, column_types=column_types)
            llm_output = tool.to_llm_dict(output)
            tool_results[tool.name] = output

            trace_entries.append({
                "step": i + 1,
                "reasoning": "",
                "tool_name": tool.name,
                "tool_args": {},
                # What the model would see if it asked for this again in
                # Phase B — the projection, not the render payload.
                "tool_output": llm_output,
            })

            # Fire uncertainty checks as soon as their prerequisite tool has
            # run, so later sweep tools route on corrected types (issue #17).
            if tool.name in ("schema_inference", "missing_value_analysis"):
                pass_flagged, type_overrides, newly_checked = _evaluate_uncertainty(
                    tool_results, checked_keys, _interactive, _thresholds, schema_hints,
                    handler=checkpoint_handler,
                )
                new_flagged.extend(pass_flagged)
                seen.extend(pass_flagged)
                checked_keys |= newly_checked
                if type_overrides:
                    tool_results["schema_inference"] = _apply_type_overrides(
                        tool_results["schema_inference"], type_overrides
                    )

        return {
            "tool_results": tool_results,
            "trace_entries": trace_entries,
            "flagged_assumptions": new_flagged,
        }

    def investigate(state: AgentState) -> dict:
        """Phase B (ADR-0003, issue D2): a bounded hypothesis → tool →
        evidence → verdict loop over the sweep's results.

        Investigations may only call the tools the sweep already calls, with
        arguments the model chooses (ADR-0003) — Phase A's output is not
        revised, only added to. The budget is a correctness boundary, not
        only a cost control: when it is exhausted the run proceeds to report
        assembly with whatever investigations completed, and a proposed but
        unexecuted call is recorded too, since that is information the
        reader can act on.
        """
        if _investigator is None:
            return {"investigations": [], "executive_summary": None}

        df = state["df"]
        schema = state["tool_results"].get("schema_inference")
        column_types = (
            {col["name"]: col["inferred_type"] for col in schema.get("columns", [])}
            if schema else None
        )
        projected = {
            name: (tool_map[name].to_llm_dict(output) if name in tool_map else output)
            for name, output in state["tool_results"].items()
        }
        messages = [_build_investigation_seed_message(df, state["csv_path"], projected)]

        investigations: list[dict] = []
        trace_entries: list[dict] = []
        step_base = len(state["trace_entries"])
        calls_used = 0
        pending: dict | None = None
        executive_summary_text: str | None = None

        while True:
            remaining = _investigation_budget - calls_used
            _append_budget_reminder(messages, remaining)
            try:
                response = _investigator.complete(
                    system=_INVESTIGATION_SYSTEM_PROMPT,
                    messages=messages,
                    tools=tool_defs,
                )
            except Exception:
                # ADR-0003: a provider outage degrades the report, it does
                # not fail the run. Investigations already completed stand.
                break

            messages.append({"role": response["role"], "content": response["content"]})
            text = _extract_reasoning_text(response)
            tool_use_blocks = _extract_tool_use_blocks(response)

            if pending is not None:
                investigations.append({
                    **pending,
                    "verdict": text or "(no verdict stated)",
                    "verdict_status": _classify_verdict(text),
                })
                trace_entries.append(
                    _investigation_trace_entry(step_base + len(trace_entries) + 1, investigations[-1])
                )
                pending = None

            if not tool_use_blocks:
                executive_summary_text = text or None
                break

            if remaining <= 0:
                # The budget is exhausted: don't execute, but record what was
                # proposed — "the agent wanted to check this and ran out of
                # budget" is information the reader can act on (ADR-0003).
                for block in tool_use_blocks:
                    unexecuted = {
                        "hypothesis": text or "(no hypothesis stated)",
                        "tool_name": block["name"],
                        "tool_args": block.get("input") or {},
                        "evidence": None,
                        "verdict": None,
                        "executed": False,
                    }
                    investigations.append(unexecuted)
                    trace_entries.append(
                        _investigation_trace_entry(step_base + len(trace_entries) + 1, unexecuted)
                    )
                break

            # One investigation per turn — "before each call" is singular in
            # ADR-0003; a turn proposing several calls only spends the
            # budget on, and gets a verdict on, the first.
            block = tool_use_blocks[0]
            tool = tool_map.get(block["name"])
            args = dict(block.get("input") or {})
            if column_types is not None:
                args.setdefault("column_types", column_types)

            if tool is None:
                evidence: dict = {"error": f"Unknown tool: {block['name']}"}
            else:
                try:
                    evidence = tool.to_llm_dict(tool.run(df, **args))
                except Exception as exc:
                    # A bad model-chosen argument degrades this investigation
                    # rather than crashing the run, matching the provider-outage
                    # path above (ADR-0003).
                    evidence = {"error": f"{type(exc).__name__}: {exc}"}

            calls_used += 1
            pending = {
                "hypothesis": text or "(no hypothesis stated)",
                "tool_name": block["name"],
                "tool_args": block.get("input") or {},
                "evidence": evidence,
                "executed": True,
            }
            # Every tool_use block in the assistant turn needs a matching
            # tool_result or the next request carries dangling tool_use ids
            # (the real Anthropic API rejects that with a 400). Only the first
            # is executed per the one-tool-per-turn policy; the rest are stubbed.
            tool_results = [{
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": json.dumps(evidence, default=str),
            }]
            tool_results.extend(
                {
                    "type": "tool_result",
                    "tool_use_id": extra["id"],
                    "content": "Skipped: one investigation per turn (ADR-0003).",
                }
                for extra in tool_use_blocks[1:]
            )
            messages.append({"role": "user", "content": tool_results})

        if pending is not None:
            # The loop exited (provider outage) before the model could give
            # this investigation's verdict — still recorded, just unresolved.
            # No verdict means no confirmation: classified inconclusive so it
            # never outranks a real sweep finding in Key Findings.
            investigations.append({
                **pending,
                "verdict": None,
                "verdict_status": VERDICT_INCONCLUSIVE,
            })
            trace_entries.append(
                _investigation_trace_entry(step_base + len(trace_entries) + 1, investigations[-1])
            )

        return {
            "investigations": investigations,
            "trace_entries": trace_entries,
            "executive_summary": executive_summary_text,
        }

    def report_assembly(state: AgentState) -> dict:
        # The model is the report; markdown is one view of it. It stays in
        # state so a caller that wants the report in another form (a web
        # template, a findings ranking) reads it instead of parsing markdown.
        model = build_report_model(
            tool_results=state["tool_results"],
            metadata={"csv_path": state["csv_path"]},
            flagged_assumptions=state["flagged_assumptions"],
            executive_summary=state.get("executive_summary"),
            investigations=state.get("investigations"),
        )
        # Issue D4: replaces each narratable section's deterministic lead
        # with an LLM-authored one when a narrator is configured; a no-op
        # (and zero extra LLM calls) when it is not.
        model = _apply_section_narratives(_narrator, model)
        return {"report_model": model, "report": render_report(model)}

    def deliver(state: AgentState) -> dict:
        out = Path(state["output_dir"])
        out.mkdir(parents=True, exist_ok=True)

        charts_dir = out / "charts"
        needs_charts = (
            state["tool_results"].get("distribution_analysis")
            or state["tool_results"].get("outlier_detection")
            or state["tool_results"].get("correlation_analysis")
            or state["tool_results"].get("group_comparison")
        )
        if needs_charts:
            charts_dir.mkdir(exist_ok=True)

        dist_data = state["tool_results"].get("distribution_analysis")
        if dist_data and dist_data.get("columns"):
            _generate_histograms(dist_data["columns"], charts_dir)

        outlier_data = state["tool_results"].get("outlier_detection")
        if outlier_data and outlier_data.get("columns"):
            _generate_outlier_plots(outlier_data["columns"], state["df"], charts_dir)

        corr_data = state["tool_results"].get("correlation_analysis")
        if corr_data and corr_data.get("columns"):
            _generate_correlation_heatmap(corr_data, charts_dir)

        group_data = state["tool_results"].get("group_comparison")
        if group_data and group_data.get("comparisons"):
            _generate_group_comparison_boxplots(
                group_data["comparisons"], state["df"], charts_dir
            )

        (out / "report.md").write_text(state["report"], encoding="utf-8")

        trace_path = out / "trace.jsonl"
        trace_path.write_text(
            "\n".join(
                json.dumps(e, default=str)
                for e in state["trace_entries"]
            ) + ("\n" if state["trace_entries"] else ""),
            encoding="utf-8",
        )
        return {}

    graph = StateGraph(AgentState)
    graph.add_node("ingest", ingest)
    graph.add_node("sweep", sweep)
    graph.add_node("investigate", investigate)
    graph.add_node("report_assembly", report_assembly)
    graph.add_node("deliver", deliver)

    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "sweep")
    graph.add_edge("sweep", "investigate")
    graph.add_edge("investigate", "report_assembly")
    graph.add_edge("report_assembly", "deliver")
    graph.add_edge("deliver", END)

    return graph.compile()
