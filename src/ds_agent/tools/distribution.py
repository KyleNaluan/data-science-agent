from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Tool, select_numeric_columns


def _describe_distribution(col: str, skew: float, kurt: float, n: int) -> str:
    if abs(skew) < 0.5:
        skew_desc = "approximately symmetric"
    elif skew >= 1.5:
        skew_desc = "strongly right-skewed"
    elif skew >= 0.5:
        skew_desc = "moderately right-skewed"
    elif skew <= -1.5:
        skew_desc = "strongly left-skewed"
    else:
        skew_desc = "moderately left-skewed"

    if kurt > 1.0:
        kurt_desc = "with heavy tails (leptokurtic)"
    elif kurt < -1.0:
        kurt_desc = "with light tails (platykurtic)"
    else:
        kurt_desc = "with near-normal tail behavior"

    return f"**{col}** (n={n}) is {skew_desc} {kurt_desc}."


class DistributionTool(Tool):
    @property
    def name(self) -> str:
        return "distribution_analysis"

    @property
    def description(self) -> str:
        return (
            "Compute histograms, skew, and kurtosis for numeric columns. "
            "Returns aggregate statistics only — a five-number summary, modal bin, skew and "
            "kurtosis per column (ADR-0002). Histogram bins are computed for the report's "
            "charts but are not returned to you. "
            "Call after schema_inference to summarize numeric distributions."
        )

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Column names to analyze. If omitted, every column inferred as "
                        "numeric. Identifiers, boolean flags, datetimes and categoricals "
                        "are skipped even if requested."
                    ),
                }
            },
            "required": [],
        }

    def run(
        self,
        df: pd.DataFrame,
        columns: list[str] | None = None,
        column_types: dict[str, str] | None = None,
        **kwargs,
    ) -> dict:
        numeric_cols = select_numeric_columns(df, columns, column_types)

        results = []
        for col_name in numeric_cols:
            series = df[col_name].dropna()
            if len(series) == 0:
                continue

            counts, edges = np.histogram(series.values, bins="auto")
            skew = float(series.skew())
            kurt = float(series.kurtosis())  # excess kurtosis (Fisher definition)
            narrative = _describe_distribution(col_name, skew, kurt, len(series))

            modal_index = int(np.argmax(counts)) if len(counts) else 0

            results.append({
                "column": col_name,
                "bin_counts": counts.tolist(),
                "bin_edges": [round(e, 6) for e in edges.tolist()],
                # Five-number summary and modal bin carry the shape information
                # the bin arrays were conveying, at a fraction of the tokens —
                # they are what the LLM projection keeps (see to_llm_dict).
                "five_number_summary": {
                    "min": round(float(series.min()), 6),
                    "q1": round(float(series.quantile(0.25)), 6),
                    "median": round(float(series.quantile(0.5)), 6),
                    "q3": round(float(series.quantile(0.75)), 6),
                    "max": round(float(series.max()), 6),
                },
                "modal_bin": {
                    "lower": round(float(edges[modal_index]), 6),
                    "upper": round(float(edges[modal_index + 1]), 6),
                    "count": int(counts[modal_index]) if len(counts) else 0,
                },
                "skew": round(skew, 4),
                "kurtosis": round(kurt, 4),
                "sample_count": len(series),
                "narrative": narrative,
            })

        return {"columns": results}

    # Bin arrays exist only so the deliver node can draw the histogram.
    _RENDER_ONLY_KEYS = ("bin_counts", "bin_edges")

    def to_llm_dict(self, output: dict) -> dict:
        return {
            "columns": [
                {k: v for k, v in col.items() if k not in self._RENDER_ONLY_KEYS}
                for col in output.get("columns", [])
            ]
        }
