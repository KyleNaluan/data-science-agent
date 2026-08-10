from __future__ import annotations

import pandas as pd

from .base import Tool, select_groupable_columns, select_numeric_columns
from .effect_size import (
    cliffs_delta,
    cliffs_delta_magnitude,
    eta_squared,
    eta_squared_magnitude,
    overlap_verdict,
)

# A groupable column with more distinct levels than this is too fragmented
# for a readable comparison (and for eta squared's per-group means to mean
# much) — skipped entirely, not truncated to a subset of its levels.
MAX_GROUP_LEVELS = 10

# A level with fewer than this many non-null numeric observations is not
# large enough to summarize meaningfully; dropped before the comparison
# rather than reported with an unstable mean.
MIN_GROUP_SIZE = 2

# Ranked comparisons kept in the output, strongest |effect size| first — the
# same "cap and ranked-first" shape correlation_analysis's top_n uses, so the
# report stays readable when many numeric x groupable pairs are possible.
DEFAULT_MAX_PAIRS = 8


def _valid_group_columns(df: pd.DataFrame, group_cols: list[str]) -> list[str]:
    valid = []
    for col in group_cols:
        n = df[col].nunique(dropna=True)
        if 2 <= n <= MAX_GROUP_LEVELS:
            valid.append(col)
    return valid


def _group_stats(values: pd.Series, level: str) -> dict:
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    return {
        "level": level,
        "n": int(len(values)),
        "mean": round(float(values.mean()), 4),
        "median": round(float(values.median()), 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(q3 - q1, 4),
    }


def _describe_group_comparison(
    numeric_col: str,
    group_col: str,
    groups_stats: list[dict],
    effect_size_label: str,
    effect_size: float,
    magnitude: str,
    verdict: str,
) -> str:
    ranked = sorted(groups_stats, key=lambda g: -g["mean"])
    higher, lower = ranked[0], ranked[-1]

    if len(groups_stats) == 2:
        if higher["mean"] > 0 and lower["mean"] > 0:
            ratio = higher["mean"] / lower["mean"]
            comparison_text = f"{ratio:.1f}x higher"
        else:
            comparison_text = f"higher by {higher['mean'] - lower['mean']:.2f}"
        return (
            f"**{numeric_col}** is {comparison_text} for **{higher['level']}** than "
            f"**{lower['level']}** ({effect_size_label}={effect_size:.3f}, {magnitude} effect; "
            f"{verdict}; n={higher['n']} vs n={lower['n']})."
        )

    return (
        f"**{numeric_col}** varies by **{group_col}** ({effect_size_label}={effect_size:.3f}, "
        f"{magnitude} effect; {verdict}): highest in **{higher['level']}** "
        f"(mean={higher['mean']:.2f}, n={higher['n']}), lowest in **{lower['level']}** "
        f"(mean={lower['mean']:.2f}, n={lower['n']})."
    )


def _compare_pair(numeric_col: str, group_col: str, sub: pd.DataFrame) -> dict | None:
    """sub: [numeric_col, group_col] with nulls already dropped."""
    grouped = sub.groupby(group_col)[numeric_col]
    sizes = grouped.size()
    kept_levels = sizes[sizes >= MIN_GROUP_SIZE].index.tolist()
    if len(kept_levels) < 2:
        return None

    groups_stats = []
    groups_values = []
    for level in kept_levels:
        values = grouped.get_group(level)
        groups_stats.append(_group_stats(values, str(level)))
        groups_values.append(values.values)

    group_count = len(kept_levels)
    if group_count == 2:
        if groups_stats[0]["mean"] >= groups_stats[1]["mean"]:
            higher_values, lower_values = groups_values[0], groups_values[1]
        else:
            higher_values, lower_values = groups_values[1], groups_values[0]
        effect_size = cliffs_delta(higher_values, lower_values)
        effect_size_type = "cliffs_delta"
        effect_size_label = "Cliff's δ"
        magnitude = cliffs_delta_magnitude(effect_size)
    else:
        effect_size = eta_squared(groups_values)
        effect_size_type = "eta_squared"
        effect_size_label = "η²"
        magnitude = eta_squared_magnitude(effect_size)

    verdict = overlap_verdict(magnitude)
    narrative = _describe_group_comparison(
        numeric_col, group_col, groups_stats, effect_size_label, effect_size, magnitude, verdict
    )

    return {
        "numeric": numeric_col,
        "group_by": group_col,
        "group_count": group_count,
        "groups": groups_stats,
        "effect_size_type": effect_size_type,
        "effect_size_label": effect_size_label,
        "effect_size": round(effect_size, 4),
        "effect_magnitude": magnitude,
        "overlap_verdict": verdict,
        "narrative": narrative,
    }


class GroupComparisonTool(Tool):
    @property
    def name(self) -> str:
        return "group_comparison"

    @property
    def description(self) -> str:
        return (
            "Compare a numeric column's distribution across the levels of a categorical or "
            "boolean column: per-group n/mean/median/IQR plus an effect size — Cliff's delta "
            "for two groups, eta squared for three or more. Returns aggregate statistics only, "
            "ranked by effect size (ADR-0002); no raw rows. "
            "Call after schema_inference to fill the bivariate gap numeric-only and "
            "categorical-only analyses cannot: how a measurement differs by group. "
            "Populates the Group Comparisons report section with a grouped boxplot per pair."
        )

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "numeric_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Numeric column names to compare. If omitted, every column inferred "
                        "as numeric."
                    ),
                },
                "group_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Categorical/boolean column names to group by. If omitted, every "
                        "column inferred as categorical or boolean, excluding those with "
                        f"more than {MAX_GROUP_LEVELS} distinct levels."
                    ),
                },
                "max_pairs": {
                    "type": "integer",
                    "description": (
                        f"Maximum number of ranked comparisons to keep, strongest effect "
                        f"size first. Default {DEFAULT_MAX_PAIRS}."
                    ),
                },
            },
            "required": [],
        }

    def run(
        self,
        df: pd.DataFrame,
        numeric_columns: list[str] | None = None,
        group_columns: list[str] | None = None,
        max_pairs: int = DEFAULT_MAX_PAIRS,
        column_types: dict[str, str] | None = None,
        **kwargs,
    ) -> dict:
        numeric_cols = select_numeric_columns(df, numeric_columns, column_types)

        group_candidates = (
            group_columns if group_columns is not None
            else select_groupable_columns(df, column_types)
        )
        group_cols = [
            c for c in group_candidates
            if c in df.columns
            and (column_types is None or column_types.get(c) in ("categorical", "boolean"))
        ]
        group_cols = _valid_group_columns(df, group_cols)

        comparisons = []
        for group_col in group_cols:
            for numeric_col in numeric_cols:
                if numeric_col == group_col:
                    continue
                sub = df[[numeric_col, group_col]].dropna()
                if sub.empty:
                    continue
                comp = _compare_pair(numeric_col, group_col, sub)
                if comp is not None:
                    comparisons.append(comp)

        comparisons.sort(key=lambda c: -abs(c["effect_size"]))
        return {"comparisons": comparisons[:max_pairs]}
