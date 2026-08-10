"""Unit tests for GroupComparisonTool (issue #31)."""
import numpy as np
import pandas as pd
import pytest

from ds_agent.tools.group_comparison import GroupComparisonTool, MAX_GROUP_LEVELS, MIN_GROUP_SIZE


def _df(**kwargs) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


class TestGroupComparisonToolOutput:
    def test_returns_dict_with_comparisons(self):
        df = _df(
            amount=[10, 12, 11, 100, 105, 98],
            segment=["consumer"] * 3 + ["enterprise"] * 3,
        )
        result = GroupComparisonTool().run(df)
        assert "comparisons" in result
        assert len(result["comparisons"]) == 1
        comp = result["comparisons"][0]
        assert comp["numeric"] == "amount"
        assert comp["group_by"] == "segment"

    def test_two_groups_use_cliffs_delta(self):
        df = _df(
            amount=[10, 12, 11, 100, 105, 98],
            segment=["consumer"] * 3 + ["enterprise"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert comp["effect_size_type"] == "cliffs_delta"
        assert comp["group_count"] == 2
        # Fully separated groups -> |delta| == 1
        assert abs(comp["effect_size"]) == pytest.approx(1.0)

    def test_three_groups_use_eta_squared(self):
        df = _df(
            amount=[1, 2, 3] * 3,
            tier=["low"] * 3 + ["mid"] * 3 + ["high"] * 3,
        )
        # Make means diverge clearly across tiers.
        df["amount"] = [1, 1, 2, 10, 11, 9, 20, 22, 19]
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert comp["effect_size_type"] == "eta_squared"
        assert comp["group_count"] == 3
        assert 0.0 <= comp["effect_size"] <= 1.0

    def test_per_group_stats_present(self):
        df = _df(
            amount=[1, 2, 3, 4, 10, 11, 12, 13],
            region=["a"] * 4 + ["b"] * 4,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        levels = {g["level"] for g in comp["groups"]}
        assert levels == {"a", "b"}
        for g in comp["groups"]:
            assert set(g) == {"level", "n", "mean", "median", "q1", "q3", "iqr"}

    def test_group_with_too_few_observations_is_dropped(self):
        df = _df(
            amount=[1, 2, 3, 4, 5, 6, 99],
            region=["a"] * 6 + ["b"],  # "b" has only 1 obs, below MIN_GROUP_SIZE
        )
        assert MIN_GROUP_SIZE == 2
        result = GroupComparisonTool().run(df)
        assert result["comparisons"] == []  # only one valid group remains -> no pair

    def test_column_with_too_many_levels_is_skipped(self):
        n = MAX_GROUP_LEVELS + 5
        df = _df(
            amount=list(range(n * 3)),
            id_like=[f"lvl_{i}" for i in range(n) for _ in range(3)],
        )
        result = GroupComparisonTool().run(df)
        assert result["comparisons"] == []

    def test_single_level_column_is_skipped(self):
        df = _df(amount=[1, 2, 3, 4], region=["only"] * 4)
        result = GroupComparisonTool().run(df)
        assert result["comparisons"] == []

    def test_boolean_columns_are_groupable(self):
        df = _df(
            amount=[1, 2, 3, 100, 101, 102],
            returned=[False, False, False, True, True, True],
        )
        column_types = {"amount": "numeric", "returned": "boolean"}
        result = GroupComparisonTool().run(df, column_types=column_types)
        assert len(result["comparisons"]) == 1
        assert result["comparisons"][0]["group_by"] == "returned"

    def test_max_pairs_caps_output_ranked_by_effect_size(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "n1": rng.normal(0, 1, 60),
            "n2": rng.normal(0, 1, 60),
            "n3": rng.normal(0, 1, 60),
            "g1": ["a"] * 30 + ["b"] * 30,
            "g2": (["x"] * 15 + ["y"] * 15) * 2,
        })
        result = GroupComparisonTool().run(df, max_pairs=2)
        assert len(result["comparisons"]) <= 2
        effect_sizes = [abs(c["effect_size"]) for c in result["comparisons"]]
        assert effect_sizes == sorted(effect_sizes, reverse=True)

    def test_column_types_filters_numeric_and_groupable(self):
        df = _df(
            order_id=range(1, 9),
            amount=[1, 2, 3, 4, 100, 101, 102, 103],
            segment=["a"] * 4 + ["b"] * 4,
        )
        column_types = {"order_id": "identifier", "amount": "numeric", "segment": "categorical"}
        result = GroupComparisonTool().run(df, column_types=column_types)
        assert len(result["comparisons"]) == 1
        assert result["comparisons"][0]["numeric"] == "amount"

    def test_narrative_present_for_two_groups(self):
        df = _df(
            amount=[10, 11, 12, 100, 101, 102],
            segment=["consumer"] * 3 + ["enterprise"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert "amount" in comp["narrative"]
        assert "enterprise" in comp["narrative"] or "consumer" in comp["narrative"]

    def test_two_group_ratio_phrasing_when_both_means_positive(self):
        df = _df(
            amount=[10, 11, 12, 100, 101, 102],
            segment=["consumer"] * 3 + ["enterprise"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert "x higher for" in comp["narrative"]
        assert "higher by" not in comp["narrative"]

    def test_two_group_signed_diff_when_lower_mean_negative(self):
        df = _df(
            score=[5, 6, 7, -2, -3, -4],
            group=["pos"] * 3 + ["neg"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert "x higher" not in comp["narrative"]
        assert "higher by" in comp["narrative"]
        assert "-" not in comp["narrative"].split("higher by")[1].split("(")[0]

    def test_two_group_signed_diff_when_both_means_negative(self):
        df = _df(
            score=[-2, -3, -1, -10, -11, -9],
            group=["mild"] * 3 + ["severe"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert "x higher" not in comp["narrative"]
        assert "higher by" in comp["narrative"]
        # "mild" (higher mean ~-2) named first, positive diff vs "severe" (~-10)
        assert "**mild**" in comp["narrative"]
        assert "0.2x" not in comp["narrative"]

    def test_narrative_present_for_three_groups(self):
        df = _df(
            amount=[1, 1, 2, 10, 11, 9, 20, 22, 19],
            tier=["low"] * 3 + ["mid"] * 3 + ["high"] * 3,
        )
        comp = GroupComparisonTool().run(df)["comparisons"][0]
        assert "tier" in comp["narrative"]
        assert "highest in" in comp["narrative"]

    def test_no_numeric_or_no_groupable_columns_returns_empty(self):
        df = _df(region=["a", "b", "c"])
        assert GroupComparisonTool().run(df)["comparisons"] == []
        df2 = _df(amount=[1, 2, 3])
        assert GroupComparisonTool().run(df2)["comparisons"] == []


class TestAggregateOnly:
    def test_no_row_level_data(self):
        df = _df(
            amount=[1, 2, 3, 4, 100, 101, 102, 103],
            segment=["a"] * 4 + ["b"] * 4,
        )
        result = GroupComparisonTool().run(df)
        assert "row_values" not in result
        for comp in result["comparisons"]:
            assert "row_values" not in comp
            assert "raw_data" not in comp
            for g in comp["groups"]:
                assert "values" not in g
                assert "row_values" not in g
