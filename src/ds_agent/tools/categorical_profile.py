from __future__ import annotations

import math

import pandas as pd

from .base import Tool, select_categorical_columns

# Share below which a level counts as "rare" — small enough that one-hot
# encoding it mostly adds sparse noise rather than signal.
RARE_LEVEL_SHARE = 0.01

# Matches schema_inference's _TOP_VALUE_COUNTS_LIMIT (issue #27) — the model
# reasons about shape (imbalance ratio, entropy, rare-level count), not a
# long tail of levels, so the LLM projection truncates to the same N.
_TOP_VALUE_COUNTS_LIMIT = 10


def _normalized_entropy(counts: list[int]) -> float:
    """Shannon entropy of the level distribution, scaled to [0, 1].

    1.0 is a uniform distribution across all observed levels; 0.0 is a single
    dominant level. Scaling by log2(level_count) makes the number comparable
    across columns with different cardinalities, which raw entropy (in bits)
    is not.
    """
    total = sum(counts)
    if total == 0 or len(counts) <= 1:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    raw_entropy = -sum(p * math.log2(p) for p in probs)
    max_entropy = math.log2(len(counts))
    return raw_entropy / max_entropy if max_entropy > 0 else 0.0


def _balance_description(normalized_entropy: float) -> str:
    if normalized_entropy >= 0.9:
        return "well-balanced"
    if normalized_entropy >= 0.6:
        return "moderately balanced"
    if normalized_entropy >= 0.3:
        return "imbalanced"
    return "highly imbalanced"


def _describe_categorical(
    col: str,
    n: int,
    unique_count: int,
    top_value: str,
    top_share: float,
    imbalance_ratio: float | None,
    rare_level_count: int,
    normalized_entropy: float,
) -> str:
    ratio_text = "n/a" if imbalance_ratio is None else f"{imbalance_ratio:.1f}x"
    return (
        f"**{col}** (n={n}) has {unique_count} level(s); **{top_value}** dominates at "
        f"{top_share * 100:.1f}% (imbalance ratio {ratio_text}); "
        f"{rare_level_count} rare level(s) (<{RARE_LEVEL_SHARE * 100:.0f}% share); "
        f"distribution is {_balance_description(normalized_entropy)} "
        f"(entropy={normalized_entropy:.2f})."
    )


class CategoricalProfileTool(Tool):
    @property
    def name(self) -> str:
        return "categorical_profile"

    @property
    def description(self) -> str:
        return (
            "Profile categorical columns: full value counts, imbalance ratio, rare-level "
            "count, and distribution entropy. Returns aggregate statistics only — level "
            "counts, not raw rows (ADR-0002). "
            "Call after schema_inference to cover the class of columns numeric analyses skip. "
            "Populates the Categorical Profile report section."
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
                        "Column names to profile. If omitted, every column inferred as "
                        "categorical. Numeric, boolean, datetime, and identifier columns "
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
        candidates = columns if columns is not None else select_categorical_columns(df, column_types)
        cat_cols = [
            c for c in candidates
            if c in df.columns
            and (column_types is None or column_types.get(c) == "categorical")
        ]

        results = []
        for col_name in cat_cols:
            series = df[col_name].dropna()
            n = len(series)
            if n == 0:
                continue

            value_counts = series.value_counts()  # sorted descending by count
            counts = [int(c) for c in value_counts.tolist()]
            unique_count = len(counts)
            top_value = str(value_counts.index[0])
            top_count = counts[0]
            top_share = top_count / n
            min_count = counts[-1]
            imbalance_ratio = top_count / min_count if min_count > 0 else None
            rare_level_count = sum(1 for c in counts if (c / n) < RARE_LEVEL_SHARE)
            normalized_entropy = _normalized_entropy(counts)

            narrative = _describe_categorical(
                col_name, n, unique_count, top_value, top_share,
                imbalance_ratio, rare_level_count, normalized_entropy,
            )

            results.append({
                "column": col_name,
                "sample_count": n,
                "unique_count": unique_count,
                "value_counts": {str(k): int(v) for k, v in value_counts.items()},
                "top_value": top_value,
                "top_share": round(top_share, 4),
                "imbalance_ratio": round(imbalance_ratio, 4) if imbalance_ratio is not None else None,
                "rare_level_count": rare_level_count,
                "normalized_entropy": round(normalized_entropy, 4),
                "missing_count": int(df[col_name].isna().sum()),
                "missing_rate": round(float(df[col_name].isna().mean()), 4),
                "narrative": narrative,
            })

        return {"columns": results}

    def to_llm_dict(self, output: dict) -> dict:
        """Truncate full value counts to the top-N convention schema_inference
        already uses. The model reasons from the shape summary — imbalance
        ratio, entropy, rare-level count — not a long tail of levels, and a
        high-cardinality categorical's full `value_counts` is the one field
        here that can grow large.
        """
        return {
            "columns": [
                {
                    **col,
                    "value_counts": dict(list(col["value_counts"].items())[:_TOP_VALUE_COUNTS_LIMIT]),
                }
                for col in output.get("columns", [])
            ]
        }
