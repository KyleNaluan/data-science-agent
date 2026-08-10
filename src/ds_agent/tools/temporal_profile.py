from __future__ import annotations

import pandas as pd

from .base import Tool, select_datetime_columns

# A period-over-period change below this magnitude reads as "flat" rather
# than a real trend — avoids calling small sampling noise a trend.
TREND_THRESHOLD = 0.10

# Pandas resample frequency alias per inferred granularity. "irregular" bins
# by day as a reasonable default for the records-per-period / weekday /
# seasonal breakdowns even when no clean cadence was found.
_FREQ_ALIAS = {
    "daily": "D",
    "weekly": "W",
    "monthly": "MS",
    "quarterly": "QS",
    "yearly": "YS",
    "irregular": "D",
}


def _infer_granularity(modal_gap_days: float) -> str:
    """Classify cadence from the modal gap between consecutive unique dates.

    Bin edges are generous on purpose — real calendars are not exact (28-31
    day months, 90-92 day quarters) and timestamps carry sub-day jitter even
    for daily data.
    """
    if modal_gap_days <= 0:
        return "irregular"
    if modal_gap_days <= 1.5:
        return "daily"
    if modal_gap_days <= 9:
        return "weekly"
    if modal_gap_days <= 35:
        return "monthly"
    if modal_gap_days <= 100:
        return "quarterly"
    if modal_gap_days <= 400:
        return "yearly"
    return "irregular"


def _analyze_gaps(unique_sorted: pd.Series) -> tuple[int, float, float]:
    """Return (gap_count, modal_gap_days, largest_gap_days).

    Computed over deduplicated, sorted timestamps — the cadence question is
    "how far apart are the dates that appear", not "how far apart are the
    rows", so repeated same-day records must not manufacture zero-gaps that
    dilute the modal value.

    A gap is a consecutive-date jump past twice the modal spacing (or modal
    + 1 day for sub-daily modal gaps) — big enough that at least one
    expected occurrence was plausibly skipped, not just gap-length jitter.
    """
    if len(unique_sorted) < 2:
        return 0, 0.0, 0.0

    diffs_days = unique_sorted.diff().dropna().dt.total_seconds() / 86400.0
    if diffs_days.empty:
        return 0, 0.0, 0.0

    modal_gap_days = float(diffs_days.round(2).mode().iloc[0])
    largest_gap_days = float(diffs_days.max())
    gap_threshold = max(modal_gap_days * 2, modal_gap_days + 1) if modal_gap_days > 0 else 1.0
    gap_count = int((diffs_days > gap_threshold).sum())
    return gap_count, modal_gap_days, largest_gap_days


def _trend_direction(period_counts: pd.Series) -> tuple[str, float, float]:
    """Compare first-half vs second-half mean volume, chronologically split.

    Returns (direction, first_half_mean, second_half_mean). Relative change
    within TREND_THRESHOLD reads as "flat" rather than noise dressed up as a
    trend.
    """
    n = len(period_counts)
    if n < 2:
        mean = float(period_counts.mean()) if n else 0.0
        return "flat", mean, mean

    mid = n // 2
    first_mean = float(period_counts.iloc[:mid].mean())
    second_mean = float(period_counts.iloc[mid:].mean())

    if first_mean == 0:
        change = 1.0 if second_mean > 0 else 0.0
    else:
        change = (second_mean - first_mean) / first_mean

    if change > TREND_THRESHOLD:
        return "increasing", first_mean, second_mean
    if change < -TREND_THRESHOLD:
        return "decreasing", first_mean, second_mean
    return "flat", first_mean, second_mean


def _describe_temporal(
    col: str,
    n: int,
    min_date: str,
    max_date: str,
    span_days: int,
    granularity: str,
    gap_count: int,
    largest_gap_days: float,
    trend_direction: str,
    first_mean: float,
    second_mean: float,
) -> str:
    gap_text = (
        f"{gap_count} gap(s) detected (largest: {largest_gap_days:.1f} days)"
        if gap_count
        else "no gaps detected"
    )
    return (
        f"**{col}** (n={n}) spans {min_date} to {max_date} ({span_days} days) at "
        f"{granularity} granularity; volume is {trend_direction} "
        f"(first-half avg {first_mean:.1f}/period → second-half avg {second_mean:.1f}/period); "
        f"{gap_text}."
    )


class TemporalProfileTool(Tool):
    @property
    def name(self) -> str:
        return "temporal_profile"

    @property
    def description(self) -> str:
        return (
            "Profile datetime columns: date range, inferred granularity, gap detection, "
            "records-per-period, weekday/seasonal shape, and trend direction. Returns "
            "aggregate statistics only — no raw row data (ADR-0002). "
            "Call after schema_inference to cover datetime columns, which numeric and "
            "categorical analyses skip. Populates the Temporal Profile report section."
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
                        "datetime. Non-datetime columns are skipped even if requested."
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
        candidates = columns if columns is not None else select_datetime_columns(df, column_types)
        dt_cols = [
            c for c in candidates
            if c in df.columns
            and (column_types is None or column_types.get(c) == "datetime")
        ]

        results = []
        for col_name in dt_cols:
            series = pd.to_datetime(df[col_name], errors="coerce").dropna().sort_values()
            n = len(series)
            if n < 2:
                continue

            min_date = series.iloc[0]
            max_date = series.iloc[-1]
            span_days = int((max_date - min_date).days)

            unique_sorted = series.drop_duplicates()
            gap_count, modal_gap_days, largest_gap_days = _analyze_gaps(unique_sorted)
            granularity = _infer_granularity(modal_gap_days)

            freq = _FREQ_ALIAS[granularity]
            period_counts = pd.Series(1, index=pd.DatetimeIndex(series)).resample(freq).sum()
            records_per_period = {
                "mean": round(float(period_counts.mean()), 4),
                "median": round(float(period_counts.median()), 4),
                "min": int(period_counts.min()),
                "max": int(period_counts.max()),
            }

            trend_direction, first_mean, second_mean = _trend_direction(period_counts)

            # Mon=0 .. Sun=6, and Jan=1 .. Dec=12 — small fixed-size aggregate
            # arrays, not raw rows (ADR-0002).
            weekday_counts = (
                series.dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
                .astype(int).tolist()
            )
            month_counts = (
                series.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
                .astype(int).tolist()
            )

            min_date_str = min_date.date().isoformat()
            max_date_str = max_date.date().isoformat()

            narrative = _describe_temporal(
                col_name, n, min_date_str, max_date_str, span_days, granularity,
                gap_count, largest_gap_days, trend_direction, first_mean, second_mean,
            )

            results.append({
                "column": col_name,
                "sample_count": n,
                "min_date": min_date_str,
                "max_date": max_date_str,
                "span_days": span_days,
                "granularity": granularity,
                "modal_gap_days": round(modal_gap_days, 4),
                "gap_count": gap_count,
                "largest_gap_days": round(largest_gap_days, 2),
                "records_per_period": records_per_period,
                "weekday_counts": weekday_counts,
                "month_counts": month_counts,
                "trend_direction": trend_direction,
                "trend_first_half_avg": round(first_mean, 4),
                "trend_second_half_avg": round(second_mean, 4),
                "narrative": narrative,
            })

        return {"columns": results}
