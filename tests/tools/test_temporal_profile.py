"""Unit tests for TemporalProfileTool (issue #30)."""
import pandas as pd
import pytest

from ds_agent.tools.temporal_profile import (
    TemporalProfileTool,
    _analyze_gaps,
    _infer_granularity,
    _trend_direction,
)


def _df(**kwargs) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


class TestGranularityInference:
    def test_daily(self):
        assert _infer_granularity(1.0) == "daily"

    def test_weekly(self):
        assert _infer_granularity(7.0) == "weekly"

    def test_monthly(self):
        assert _infer_granularity(30.0) == "monthly"

    def test_quarterly(self):
        assert _infer_granularity(91.0) == "quarterly"

    def test_yearly(self):
        assert _infer_granularity(365.0) == "yearly"

    def test_irregular_when_huge_gap(self):
        assert _infer_granularity(900.0) == "irregular"

    def test_irregular_when_zero_or_negative(self):
        assert _infer_granularity(0.0) == "irregular"


class TestGapAnalysis:
    def test_no_gaps_in_perfectly_regular_daily_series(self):
        dates = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
        gap_count, modal_gap_days, largest_gap_days = _analyze_gaps(dates)
        assert gap_count == 0
        assert modal_gap_days == pytest.approx(1.0)
        assert largest_gap_days == pytest.approx(1.0)

    def test_single_large_gap_detected(self):
        first = pd.date_range("2024-01-01", periods=10, freq="D")
        second = pd.date_range("2024-02-15", periods=10, freq="D")  # ~35-day jump from Jan 10
        dates = pd.Series(first.tolist() + second.tolist())
        gap_count, modal_gap_days, largest_gap_days = _analyze_gaps(dates)
        assert modal_gap_days == pytest.approx(1.0)
        assert gap_count == 1
        assert largest_gap_days == pytest.approx(36.0)

    def test_fewer_than_two_dates_is_zero_everything(self):
        dates = pd.Series(pd.to_datetime(["2024-01-01"]))
        assert _analyze_gaps(dates) == (0, 0.0, 0.0)

    def test_weekly_cadence_modal_gap(self):
        dates = pd.Series(pd.date_range("2024-01-01", periods=12, freq="W"))
        gap_count, modal_gap_days, largest_gap_days = _analyze_gaps(dates)
        assert modal_gap_days == pytest.approx(7.0)
        assert gap_count == 0


class TestTrendDirection:
    def test_increasing_volume(self):
        counts = pd.Series([1, 1, 1, 5, 5, 5])
        direction, first_mean, second_mean = _trend_direction(counts)
        assert direction == "increasing"
        assert first_mean == pytest.approx(1.0)
        assert second_mean == pytest.approx(5.0)

    def test_decreasing_volume(self):
        counts = pd.Series([5, 5, 5, 1, 1, 1])
        direction, _, _ = _trend_direction(counts)
        assert direction == "decreasing"

    def test_flat_volume(self):
        counts = pd.Series([4, 5, 4, 5, 4, 5])
        direction, _, _ = _trend_direction(counts)
        assert direction == "flat"

    def test_small_relative_change_reads_flat(self):
        # 5% change: below the 10% threshold.
        counts = pd.Series([100, 100, 105, 105])
        direction, _, _ = _trend_direction(counts)
        assert direction == "flat"

    def test_zero_to_positive_is_increasing(self):
        counts = pd.Series([0, 0, 3, 3])
        direction, _, _ = _trend_direction(counts)
        assert direction == "increasing"

    def test_fewer_than_two_periods_is_flat(self):
        assert _trend_direction(pd.Series([5]))[0] == "flat"
        assert _trend_direction(pd.Series([], dtype=float))[0] == "flat"


class TestTemporalProfileToolOutput:
    def test_returns_dict_with_columns(self):
        df = _df(order_date=pd.date_range("2024-01-01", periods=40, freq="D"))
        result = TemporalProfileTool().run(df)
        assert "columns" in result
        assert result["columns"][0]["column"] == "order_date"

    def test_non_datetime_columns_excluded_by_dtype_fallback(self):
        df = _df(
            order_date=pd.date_range("2024-01-01", periods=10, freq="D"),
            amount=range(10),
        )
        result = TemporalProfileTool().run(df)
        assert {c["column"] for c in result["columns"]} == {"order_date"}

    def test_column_types_filters_to_datetime_only(self):
        df = _df(order_date=pd.date_range("2024-01-01", periods=10, freq="D"), region=["a"] * 10)
        column_types = {"order_date": "datetime", "region": "categorical"}
        result = TemporalProfileTool().run(df, column_types=column_types)
        assert {c["column"] for c in result["columns"]} == {"order_date"}

    def test_range_and_span(self):
        df = _df(d=pd.date_range("2024-01-01", periods=11, freq="D"))  # Jan 1 .. Jan 11
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["min_date"] == "2024-01-01"
        assert col["max_date"] == "2024-01-11"
        assert col["span_days"] == 10

    def test_daily_granularity_no_gaps(self):
        df = _df(d=pd.date_range("2024-01-01", periods=30, freq="D"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["granularity"] == "daily"
        assert col["gap_count"] == 0

    def test_weekly_granularity(self):
        df = _df(d=pd.date_range("2024-01-01", periods=20, freq="W"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["granularity"] == "weekly"

    def test_monthly_granularity(self):
        df = _df(d=pd.date_range("2024-01-01", periods=24, freq="MS"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["granularity"] == "monthly"

    def test_records_per_period_reflects_duplicates(self):
        # 3 rows on each of 10 distinct days -> per-day count is always 3.
        dates = [d for d in pd.date_range("2024-01-01", periods=10, freq="D") for _ in range(3)]
        df = _df(d=dates)
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["records_per_period"]["mean"] == pytest.approx(3.0)
        assert col["records_per_period"]["min"] == 3
        assert col["records_per_period"]["max"] == 3

    def test_weekday_counts_length_seven(self):
        df = _df(d=pd.date_range("2024-01-01", periods=30, freq="D"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert len(col["weekday_counts"]) == 7
        assert sum(col["weekday_counts"]) == 30

    def test_month_counts_length_twelve(self):
        df = _df(d=pd.date_range("2024-01-01", periods=400, freq="D"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert len(col["month_counts"]) == 12
        assert sum(col["month_counts"]) == 400

    def test_known_weekday_distribution(self):
        # Every Monday for 5 weeks -> all 5 records fall on weekday index 0.
        df = _df(d=pd.date_range("2024-01-01", periods=5, freq="W-MON"))  # 2024-01-01 is a Monday
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["weekday_counts"][0] == 5
        assert sum(col["weekday_counts"][1:]) == 0

    def test_fewer_than_two_rows_is_skipped(self):
        df = _df(d=pd.to_datetime(["2024-01-01"]))
        result = TemporalProfileTool().run(df)
        assert result["columns"] == []

    def test_nat_values_dropped(self):
        df = _df(d=pd.to_datetime(["2024-01-01", None, "2024-01-05", "2024-01-10"]))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert col["sample_count"] == 3

    def test_narrative_present(self):
        df = _df(d=pd.date_range("2024-01-01", periods=10, freq="D"))
        col = TemporalProfileTool().run(df)["columns"][0]
        assert isinstance(col["narrative"], str)
        assert "d" in col["narrative"]


class TestAggregateOnly:
    def test_no_row_level_data(self):
        df = _df(d=pd.date_range("2024-01-01", periods=10, freq="D"))
        result = TemporalProfileTool().run(df)
        assert "row_values" not in result
        for col in result["columns"]:
            assert "row_values" not in col
            assert "raw_data" not in col
