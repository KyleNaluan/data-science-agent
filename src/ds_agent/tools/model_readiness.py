"""Model-readiness assessment (issue #32).

A diagnostic, EDA-time tool — it never trains anything (that stays scoped to
#11/#13). It exists to surface, ahead of any ML run, the signals the ML
issues need:

- Target candidates (classification: low-cardinality categorical/boolean;
  regression: high coefficient-of-variation numeric) are the same signal
  #13's task-type detection and #14's target inference read from
  schema_inference output — made visible in the report instead of only
  inferred at ML-run time.
- Class balance uses the same 80%-majority-share convention #14 plans as its
  `class_imbalance` trigger default.
- Effective sample size after listwise deletion is exactly the "small
  dataset for split" signal #14 needs, surfaced here rather than only
  discovered when a split is attempted.

This is a *different* section from #15's ML-mode-only "Modeling" section:
Model Readiness assesses whether the data is usable for modeling at all;
Modeling (future) reports what a trained model did.

Self-contained from `df` + `column_types`, matching the existing pattern of
independently-computed tools — `feature_suggestion` already recomputes its
own correlation matrix rather than reading `correlation_analysis`'s output.
"""

from __future__ import annotations

import pandas as pd

from .base import Tool, select_categorical_columns, select_numeric_columns
from .effect_size import eta_squared

# A categorical/boolean column with this many levels or fewer reads as a
# plausible classification target; more than that is describing individuals,
# not classes.
MAX_CLASSIFICATION_LEVELS = 20

# A column where most rows carry a distinct level (e.g. 20 unique names in a
# 20-row dataset) is a row identifier in categorical clothing, not a class
# label, even when the absolute level count clears MAX_CLASSIFICATION_LEVELS
# on a small dataset. Below this unique-rate a column reads as genuinely
# repeated categories instead. Also protects the eta^2 leakage check below:
# with near-one-row-per-level groups, every within-group variance is ~0 and
# eta^2 trivially reads 1.0 regardless of any real relationship.
MAX_CLASSIFICATION_UNIQUE_RATE = 0.5

# A group with fewer than this many members contributes no meaningful
# within-group variance to eta squared — the same MIN_GROUP_SIZE concept
# group_comparison (C3) uses, applied here to the leakage check.
MIN_LEAKAGE_GROUP_SIZE = 2

# Candidates surfaced per task type, ranked (classification: fewest levels
# first; regression: highest coefficient of variation first).
MAX_TARGET_CANDIDATES_PER_TYPE = 5

# |r| / eta^2 above which another column is "practically a copy of" a
# candidate target — high enough that it reads as leakage, not a genuine
# predictive relationship.
LEAKAGE_PEARSON_THRESHOLD = 0.95
LEAKAGE_ETA_THRESHOLD = 0.80
MAX_LEAKAGE_SUSPECTS = 10

# Stricter than correlation_analysis's 0.3 notability cutoff on purpose —
# this flags pairs redundant enough to threaten a linear model's
# coefficients, not merely "worth mentioning".
MULTICOLLINEARITY_THRESHOLD = 0.80

# A categorical column with more levels than this blows up one-hot width.
CARDINALITY_RISK_THRESHOLD = 20

# Mirrors issue #14's planned `class_imbalance` uncertainty trigger default.
CLASS_IMBALANCE_THRESHOLD = 0.80


def _classification_candidates(
    df: pd.DataFrame, columns: list[str], max_levels: int
) -> list[tuple[str, int]]:
    candidates = []
    for col in columns:
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue
        n_unique = int(non_null.nunique())
        unique_rate = n_unique / len(non_null)
        if 2 <= n_unique <= max_levels and unique_rate <= MAX_CLASSIFICATION_UNIQUE_RATE:
            candidates.append((col, n_unique))
    candidates.sort(key=lambda t: t[1])  # fewest levels first
    return candidates


def _regression_candidates(df: pd.DataFrame, columns: list[str]) -> list[tuple[str, float]]:
    candidates = []
    for col in columns:
        series = df[col].dropna()
        if len(series) < 2:
            continue
        mean = float(series.mean())
        std = float(series.std())
        if mean == 0:
            continue
        cv = abs(std / mean)
        candidates.append((col, cv))
    candidates.sort(key=lambda t: -t[1])  # highest variance first
    return candidates


def _describe_target_candidate(column: str, task_type: str, detail_stat: float | int) -> dict:
    if task_type == "classification":
        text = f"**{column}** — possible classification target ({detail_stat} levels)"
        detail = f"- Unique levels: {detail_stat}"
    else:
        text = f"**{column}** — possible regression target (high variance, CV={detail_stat:.2f})"
        detail = f"- Coefficient of variation: {detail_stat:.2f}"
    return {"text": text, "detail": detail, "columns": [column]}


def _leakage_suspects(
    df: pd.DataFrame,
    target_candidates: list[dict],
    numeric_cols: list[str],
    pearson_threshold: float,
    eta_threshold: float,
) -> list[dict]:
    suspects = []
    for cand in target_candidates:
        target = cand["column"]
        others = [c for c in numeric_cols if c != target]

        if cand["task_type"] == "regression":
            for other in others:
                sub = df[[target, other]].dropna()
                if len(sub) < 3:
                    continue
                r = sub[target].corr(sub[other])
                if pd.notna(r) and abs(r) >= pearson_threshold:
                    suspects.append({
                        "target": target,
                        "other": other,
                        "relationship": "pearson_r",
                        "strength": round(abs(float(r)), 4),
                        "text": (
                            f"**{other}** is nearly identical to candidate target **{target}** "
                            f"(r={r:.3f}) — check for label leakage before training"
                        ),
                        "columns": [target, other],
                    })
        else:
            for other in others:
                sub = df[[target, other]].dropna()
                if len(sub) < 3:
                    continue
                groups = [
                    g[other].values for _, g in sub.groupby(target)
                    if len(g) >= MIN_LEAKAGE_GROUP_SIZE
                ]
                if len(groups) < 2:
                    continue
                e = eta_squared(groups)
                if e >= eta_threshold:
                    suspects.append({
                        "target": target,
                        "other": other,
                        "relationship": "eta_squared",
                        "strength": round(float(e), 4),
                        "text": (
                            f"**{other}** nearly determines candidate target **{target}** "
                            f"(η²={e:.3f}) — check for label leakage before training"
                        ),
                        "columns": [target, other],
                    })

    suspects.sort(key=lambda s: -s["strength"])
    return suspects[:MAX_LEAKAGE_SUSPECTS]


def _multicollinearity_clusters(
    df: pd.DataFrame, numeric_cols: list[str], threshold: float
) -> list[dict]:
    if len(numeric_cols) < 2:
        return []

    corr = df[numeric_cols].corr(method="pearson")
    parent = {c: c for c in numeric_cols}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    pair_strength: dict[tuple[str, str], float] = {}
    for i, a in enumerate(numeric_cols):
        for b in numeric_cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                union(a, b)
                pair_strength[(a, b)] = abs(float(r))

    grouped: dict[str, list[str]] = {}
    for c in numeric_cols:
        grouped.setdefault(find(c), []).append(c)

    clusters = []
    for cols in grouped.values():
        if len(cols) < 2:
            continue
        cols_set = set(cols)
        max_r = max(
            (v for (a, b), v in pair_strength.items() if a in cols_set and b in cols_set),
            default=0.0,
        )
        sorted_cols = sorted(cols)
        clusters.append({
            "columns": sorted_cols,
            "max_abs_correlation": round(max_r, 4),
            "text": (
                f"{', '.join(f'**{c}**' for c in sorted_cols)} are highly intercorrelated "
                f"(max |r|={max_r:.3f}) — consider dropping or combining before modeling"
            ),
        })

    clusters.sort(key=lambda c: -c["max_abs_correlation"])
    return clusters


def _cardinality_risks(df: pd.DataFrame, categorical_cols: list[str], threshold: int) -> list[dict]:
    risks = []
    for col in categorical_cols:
        n_unique = int(df[col].nunique(dropna=True))
        if n_unique > threshold:
            risks.append({
                "column": col,
                "unique_count": n_unique,
                "text": (
                    f"**{col}** has {n_unique} levels — one-hot encoding would add "
                    f"{n_unique} sparse columns; consider target/ordinal encoding or embeddings"
                ),
                "columns": [col],
            })
    risks.sort(key=lambda r: -r["unique_count"])
    return risks


def _class_balance_flags(
    df: pd.DataFrame, target_candidates: list[dict], threshold: float
) -> list[dict]:
    flags = []
    for cand in target_candidates:
        if cand["task_type"] != "classification":
            continue
        col = cand["column"]
        vc = df[col].value_counts(dropna=True)
        if vc.empty:
            continue
        total = int(vc.sum())
        majority_level = str(vc.index[0])
        majority_share = float(vc.iloc[0]) / total
        if majority_share >= threshold:
            flags.append({
                "column": col,
                "majority_level": majority_level,
                "majority_share": round(majority_share, 4),
                "text": (
                    f"**{col}** is imbalanced: majority level **{majority_level}** is "
                    f"{majority_share * 100:.1f}% of non-null values "
                    f"(threshold {threshold * 100:.0f}%)"
                ),
                "columns": [col],
            })
    flags.sort(key=lambda f: -f["majority_share"])
    return flags


def _summary_text(
    target_candidates: list[dict],
    leakage_suspects: list[dict],
    clusters: list[dict],
    cardinality_risks: list[dict],
    class_balance_flags: list[dict],
    total_rows: int,
    complete_case_rows: int,
    retention_rate: float,
) -> str:
    return (
        f"{len(target_candidates)} target candidate(s), {len(leakage_suspects)} leakage "
        f"suspect(s), {len(clusters)} multicollinearity cluster(s), "
        f"{len(cardinality_risks)} cardinality risk(s), {len(class_balance_flags)} class "
        f"imbalance flag(s). Complete-case retention: {retention_rate * 100:.1f}% "
        f"({complete_case_rows}/{total_rows} rows survive listwise deletion)."
    )


class ModelReadinessTool(Tool):
    @property
    def name(self) -> str:
        return "model_readiness"

    @property
    def description(self) -> str:
        return (
            "Assess whether the dataset is ready to model: target candidates "
            "(classification/regression), leakage suspects, multicollinearity clusters, "
            "cardinality blow-up risk, class balance, and complete-case sample size. "
            "Diagnostic only — trains nothing. Returns aggregate statistics only (ADR-0002). "
            "Call after schema_inference. Populates the Model Readiness report section."
        )

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "classification_max_levels": {
                    "type": "integer",
                    "description": (
                        f"Max distinct levels for a categorical/boolean column to be a "
                        f"classification-target candidate. Default {MAX_CLASSIFICATION_LEVELS}."
                    ),
                },
                "leakage_pearson_threshold": {
                    "type": "number",
                    "description": (
                        f"Minimum |r| between a numeric target candidate and another numeric "
                        f"column to flag as a leakage suspect. Default {LEAKAGE_PEARSON_THRESHOLD}."
                    ),
                },
                "leakage_eta_threshold": {
                    "type": "number",
                    "description": (
                        f"Minimum eta squared between a categorical target candidate and a "
                        f"numeric column to flag as a leakage suspect. "
                        f"Default {LEAKAGE_ETA_THRESHOLD}."
                    ),
                },
                "multicollinearity_threshold": {
                    "type": "number",
                    "description": (
                        f"Minimum |r| between two numeric columns to cluster them as "
                        f"multicollinear. Default {MULTICOLLINEARITY_THRESHOLD}."
                    ),
                },
                "cardinality_threshold": {
                    "type": "integer",
                    "description": (
                        f"Unique-value count above which a categorical column is flagged for "
                        f"one-hot blow-up risk. Default {CARDINALITY_RISK_THRESHOLD}."
                    ),
                },
                "imbalance_threshold": {
                    "type": "number",
                    "description": (
                        f"Majority-class share above which a classification target candidate "
                        f"is flagged imbalanced. Default {CLASS_IMBALANCE_THRESHOLD}."
                    ),
                },
            },
            "required": [],
        }

    def run(
        self,
        df: pd.DataFrame,
        column_types: dict[str, str] | None = None,
        classification_max_levels: int = MAX_CLASSIFICATION_LEVELS,
        leakage_pearson_threshold: float = LEAKAGE_PEARSON_THRESHOLD,
        leakage_eta_threshold: float = LEAKAGE_ETA_THRESHOLD,
        multicollinearity_threshold: float = MULTICOLLINEARITY_THRESHOLD,
        cardinality_threshold: int = CARDINALITY_RISK_THRESHOLD,
        imbalance_threshold: float = CLASS_IMBALANCE_THRESHOLD,
        **kwargs,
    ) -> dict:
        numeric_cols = select_numeric_columns(df, None, column_types)
        categorical_cols = select_categorical_columns(df, column_types)
        if column_types is not None:
            boolean_cols = [c for c in df.columns if column_types.get(c) == "boolean"]
        else:
            boolean_cols = df.select_dtypes(include=["bool"]).columns.tolist()

        classification_raw = _classification_candidates(
            df, categorical_cols + boolean_cols, classification_max_levels
        )
        regression_raw = _regression_candidates(df, numeric_cols)

        target_candidates = []
        for col, n_unique in classification_raw[:MAX_TARGET_CANDIDATES_PER_TYPE]:
            desc = _describe_target_candidate(col, "classification", n_unique)
            target_candidates.append({
                "column": col, "task_type": "classification", "unique_count": n_unique, **desc,
            })
        for col, cv in regression_raw[:MAX_TARGET_CANDIDATES_PER_TYPE]:
            desc = _describe_target_candidate(col, "regression", cv)
            target_candidates.append({
                "column": col, "task_type": "regression", "coefficient_of_variation": round(cv, 4),
                **desc,
            })

        leakage_suspects = _leakage_suspects(
            df, target_candidates, numeric_cols, leakage_pearson_threshold, leakage_eta_threshold
        )
        multicollinearity_clusters = _multicollinearity_clusters(
            df, numeric_cols, multicollinearity_threshold
        )
        cardinality_risks = _cardinality_risks(df, categorical_cols, cardinality_threshold)
        class_balance_flags = _class_balance_flags(df, target_candidates, imbalance_threshold)

        total_rows = len(df)
        complete_case_rows = int(len(df.dropna()))
        retention_rate = complete_case_rows / total_rows if total_rows else 0.0

        summary = _summary_text(
            target_candidates, leakage_suspects, multicollinearity_clusters,
            cardinality_risks, class_balance_flags, total_rows, complete_case_rows, retention_rate,
        )

        return {
            "target_candidates": target_candidates,
            "leakage_suspects": leakage_suspects,
            "multicollinearity_clusters": multicollinearity_clusters,
            "cardinality_risks": cardinality_risks,
            "class_balance_flags": class_balance_flags,
            "effective_sample_size": {
                "total_rows": total_rows,
                "complete_case_rows": complete_case_rows,
                "retention_rate": round(retention_rate, 4),
            },
            "summary": summary,
        }
