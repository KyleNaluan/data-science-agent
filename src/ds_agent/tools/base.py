from abc import ABC, abstractmethod

import pandas as pd


def select_numeric_columns(
    df: pd.DataFrame,
    requested: list[str] | None = None,
    column_types: dict[str, str] | None = None,
) -> list[str]:
    """Choose the columns a numeric analysis should actually run over.

    With `column_types` — the inferred types from schema_inference, after any
    checkpoint correction — only columns typed `numeric` qualify. Identifiers,
    boolean flags, datetimes and categoricals are excluded even when pandas
    happened to store them as numbers, which is what stopped primary keys from
    getting histograms and 0/1 flags from getting outlier analyses.

    Without `column_types` the selection falls back to dtype, so every tool
    stays directly callable against a bare DataFrame with no LLM and no schema
    in play. The type filter applies to an explicitly requested column list
    too: a caller asking for an identifier still does not get one analysed.
    """
    candidates = list(df.columns) if requested is None else requested
    selected = []
    for name in candidates:
        if name not in df.columns:
            continue
        series = df[name]
        # is_numeric_dtype() accepts bool, select_dtypes("number") does not.
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        if column_types is not None and column_types.get(name) != "numeric":
            continue
        selected.append(name)
    return selected


def select_categorical_columns(
    df: pd.DataFrame,
    column_types: dict[str, str] | None = None,
) -> list[str]:
    """Choose the columns a categorical analysis should run over.

    With `column_types`, `inferred_type == "categorical"` decides. Without it,
    fall back to dtype — which is what let a datetime column stored as strings
    be handed one-hot encoding advice.
    """
    if column_types is not None:
        return [c for c in df.columns if column_types.get(c) == "categorical"]
    return df.select_dtypes(include=["str", "object", "category"]).columns.tolist()


def select_datetime_columns(
    df: pd.DataFrame,
    column_types: dict[str, str] | None = None,
) -> list[str]:
    """Choose the columns a temporal analysis should run over.

    With `column_types`, `inferred_type == "datetime"` decides — the same
    types `uncertainty_check` may have corrected are what routes here, not a
    dtype guess. Without it, fall back to pandas' own datetime64 dtype, which
    is reliable now that `parse_datetime_columns` runs at ingest (issue #26)
    and date-like string columns arrive as real `datetime64` values.
    """
    if column_types is not None:
        return [c for c in df.columns if column_types.get(c) == "datetime"]
    return df.select_dtypes(include=["datetime64"]).columns.tolist()


def select_groupable_columns(
    df: pd.DataFrame,
    column_types: dict[str, str] | None = None,
) -> list[str]:
    """Choose the columns a group-by analysis can split on.

    Categorical columns are the obvious case; boolean flags are included too
    — a 0/1 column is the most natural two-group split there is, and
    `group_comparison` would otherwise miss it entirely (schema_inference
    routes flags to "boolean", not "categorical" — see `_is_binary_flag`).

    Without `column_types` the fallback is object/category dtype plus bool,
    which is the same dtype union the typed path selects by name.
    """
    if column_types is not None:
        return [
            c for c in df.columns
            if column_types.get(c) in ("categorical", "boolean")
        ]
    return df.select_dtypes(include=["str", "object", "category", "bool"]).columns.tolist()


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def input_schema(self) -> dict: ...

    @abstractmethod
    def run(self, df: pd.DataFrame, **kwargs) -> dict:
        """Execute tool on a DataFrame.

        MUST return aggregate-only data (column-level stats, counts, schema).
        Must never include a row that ties multiple field values together.
        See ADR-0002.
        """
        ...

    def to_llm_dict(self, output: dict) -> dict:
        """Project a run() result down to what the LLM can reason about.

        run() returns everything the chart renderer and the report need, which
        for some tools includes bulk arrays — histogram bin counts and edges,
        outlier row indices, the full NxN correlation matrix. The model cannot
        reason about those, but they dominate the request payload: measured on
        a 5,000-row, 15-column CSV they are 72% of the tokens sent.

        The graph stores run()'s full output for rendering and sends this
        projection to the model, so tools that carry such arrays override this
        to drop them. The default is the identity projection.
        """
        return output

    def to_anthropic_def(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
