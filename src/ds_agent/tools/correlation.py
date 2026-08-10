from __future__ import annotations

import math

import pandas as pd

from .base import Tool, select_numeric_columns


# Minimum |r| for a pair to be surfaced as notable. Shared by run() and the
# narrative so the wording and the inclusion rule cannot drift apart.
DEFAULT_MIN_ABS_CORRELATION = 0.3


def _describe_correlation(
    col_a: str,
    col_b: str,
    r: float,
    min_abs_correlation: float = DEFAULT_MIN_ABS_CORRELATION,
) -> str:
    """Describe a pair's strength, anchored on the notability cutoff.

    The lowest band is the cutoff itself rather than a fixed 0.5, because
    every pair described here cleared that cutoff to be listed under "Notable
    Relationships". Calling one of them "weakly correlated" made the section
    contradict its own heading. "weak" stays reachable for a direct call
    below the cutoff.
    """
    abs_r = abs(r)
    direction = "positively" if r > 0 else "negatively"

    # Adverbs, not adjectives + "ly" — "notable" would give "notablely".
    if abs_r >= 0.9:
        strength = "very strongly"
    elif abs_r >= 0.7:
        strength = "strongly"
    elif abs_r >= 0.5:
        strength = "moderately"
    elif abs_r >= min_abs_correlation:
        strength = "notably"
    else:
        strength = "weakly"

    return f"**{col_a}** and **{col_b}** are {strength} {direction} correlated (r={r:.3f})."


class CorrelationTool(Tool):
    @property
    def name(self) -> str:
        return "correlation_analysis"

    @property
    def description(self) -> str:
        return (
            "Compute Pearson correlation matrix and identify notable pairwise relationships. "
            "Returns the ranked notable pairs and their narratives — no row-level data "
            "(ADR-0002). The full matrix is computed for the report's heatmap but is not "
            "returned to you. "
            "Populates the Correlations report section with a heatmap and narrative."
        )

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "min_abs_correlation": {
                    "type": "number",
                    "description": "Minimum |r| to include in ranked pairs list. Default 0.3.",
                },
                "top_n": {
                    "type": "integer",
                    "description": "Maximum number of notable pairs to surface. Default 10.",
                },
            },
            "required": [],
        }

    def run(
        self,
        df: pd.DataFrame,
        min_abs_correlation: float = DEFAULT_MIN_ABS_CORRELATION,
        top_n: int = 10,
        column_types: dict[str, str] | None = None,
        **kwargs,
    ) -> dict:
        numeric_df = df[select_numeric_columns(df, None, column_types)]
        if numeric_df.shape[1] < 2:
            return {"columns": [], "matrix": {}, "ranked_pairs": [], "narrative_pairs": []}

        corr = numeric_df.corr(method="pearson")
        columns = corr.columns.tolist()

        matrix: dict[str, dict[str, float]] = {
            col: {other: round(float(corr.loc[col, other]), 4) for other in columns}
            for col in columns
        }

        pairs = []
        for i, col_a in enumerate(columns):
            for j, col_b in enumerate(columns):
                if j <= i:
                    continue
                r = float(corr.loc[col_a, col_b])
                if not math.isfinite(r):
                    continue
                abs_r = abs(r)
                if abs_r >= min_abs_correlation:
                    pairs.append({
                        "col_a": col_a,
                        "col_b": col_b,
                        "correlation": round(r, 4),
                        "abs_correlation": round(abs_r, 4),
                    })

        pairs.sort(key=lambda p: -p["abs_correlation"])
        top_pairs = pairs[:top_n]

        narrative_pairs = [
            _describe_correlation(
                p["col_a"], p["col_b"], p["correlation"], min_abs_correlation
            )
            for p in top_pairs
        ]

        return {
            "columns": columns,
            "matrix": matrix,
            "ranked_pairs": top_pairs,
            "narrative_pairs": narrative_pairs,
        }

    def to_llm_dict(self, output: dict) -> dict:
        """Drop the full NxN matrix.

        The matrix exists so the deliver node can draw the heatmap and the
        renderer can print the full table. It grows quadratically — 15,841
        tokens on a 40-column fixture — while `ranked_pairs` already carries
        the pairs above the notability cutoff, which is what the model uses.
        """
        return {k: v for k, v in output.items() if k != "matrix"}
