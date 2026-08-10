"""Unit tests for CategoricalProfileTool (issue #29)."""
import math

import pandas as pd
import pytest

from ds_agent.tools.categorical_profile import (
    CategoricalProfileTool,
    _normalized_entropy,
)


def _df(**kwargs) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


class TestCategoricalProfileToolOutput:
    def test_returns_dict_with_columns(self):
        df = _df(region=["North", "South", "North", "East"])
        result = CategoricalProfileTool().run(df)
        assert "columns" in result
        assert len(result["columns"]) == 1
        assert result["columns"][0]["column"] == "region"

    def test_numeric_columns_excluded_by_default_dtype_fallback(self):
        df = _df(region=["a", "b", "a"], amount=[1, 2, 3])
        result = CategoricalProfileTool().run(df)
        analysed = {c["column"] for c in result["columns"]}
        assert "amount" not in analysed
        assert "region" in analysed

    def test_column_types_filters_to_categorical_only(self):
        df = _df(region=["a", "b", "a"], flag=[True, False, True])
        column_types = {"region": "categorical", "flag": "boolean"}
        result = CategoricalProfileTool().run(df, column_types=column_types)
        assert {c["column"] for c in result["columns"]} == {"region"}

    def test_explicit_columns_still_type_filtered(self):
        df = _df(region=["a", "b", "a"], amount=[1, 2, 3])
        column_types = {"region": "categorical", "amount": "numeric"}
        result = CategoricalProfileTool().run(
            df, columns=["region", "amount"], column_types=column_types
        )
        assert {c["column"] for c in result["columns"]} == {"region"}

    def test_unique_count(self):
        df = _df(region=["North", "South", "East", "North"])
        result = CategoricalProfileTool().run(df)
        assert result["columns"][0]["unique_count"] == 3

    def test_value_counts_are_exact(self):
        df = _df(region=["North"] * 5 + ["South"] * 3 + ["East"] * 2)
        result = CategoricalProfileTool().run(df)
        vc = result["columns"][0]["value_counts"]
        assert vc == {"North": 5, "South": 3, "East": 2}

    def test_top_value_and_share(self):
        df = _df(region=["North"] * 8 + ["South"] * 2)
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["top_value"] == "North"
        assert col["top_share"] == pytest.approx(0.8)

    def test_imbalance_ratio_is_max_over_min(self):
        df = _df(region=["North"] * 9 + ["South"] * 1)
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["imbalance_ratio"] == pytest.approx(9.0)

    def test_single_level_imbalance_ratio_is_one(self):
        df = _df(region=["North"] * 5)
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["imbalance_ratio"] == pytest.approx(1.0)

    def test_rare_level_count(self):
        # 199 in one level, 1 in another out of 200 -> the singleton is <1% share.
        df = _df(region=["North"] * 199 + ["South"] * 1)
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["rare_level_count"] == 1

    def test_no_rare_levels_when_evenly_split(self):
        df = _df(region=["North"] * 50 + ["South"] * 50)
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["rare_level_count"] == 0

    def test_missing_count_and_rate(self):
        df = _df(region=["North", "South", None, None])
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert col["missing_count"] == 2
        assert col["missing_rate"] == pytest.approx(0.5)

    def test_empty_after_dropna_is_skipped(self):
        df = _df(region=pd.Series([None, None], dtype=object))
        result = CategoricalProfileTool().run(df)
        assert result["columns"] == []

    def test_narrative_present_and_nonempty(self):
        df = _df(region=["North", "South", "North"])
        col = CategoricalProfileTool().run(df)["columns"][0]
        assert isinstance(col["narrative"], str)
        assert "region" in col["narrative"]


class TestNormalizedEntropy:
    def test_uniform_distribution_is_one(self):
        assert _normalized_entropy([25, 25, 25, 25]) == pytest.approx(1.0)

    def test_single_level_is_zero(self):
        assert _normalized_entropy([40]) == pytest.approx(0.0)

    def test_dominant_level_is_low(self):
        entropy = _normalized_entropy([98, 1, 1])
        assert 0.0 < entropy < 0.3

    def test_two_way_even_split_is_one(self):
        assert _normalized_entropy([50, 50]) == pytest.approx(1.0)

    def test_empty_is_zero(self):
        assert _normalized_entropy([]) == pytest.approx(0.0)

    def test_known_hand_computed_value(self):
        # p = [0.5, 0.25, 0.25] -> H = -(0.5*log2(0.5) + 2*0.25*log2(0.25))
        #                             = -(0.5*-1 + 2*0.25*-2) = 0.5 + 1.0 = 1.5 bits
        # max entropy for 3 levels = log2(3) ~= 1.58496
        # normalized = 1.5 / 1.58496 ~= 0.94639
        entropy = _normalized_entropy([50, 25, 25])
        assert entropy == pytest.approx(1.5 / math.log2(3), abs=1e-6)


class TestAggregateOnly:
    def test_no_row_level_data(self):
        df = _df(region=["North", "South", "North"])
        result = CategoricalProfileTool().run(df)
        assert "row_values" not in result
        assert "raw_data" not in result
        for col in result["columns"]:
            assert "row_values" not in col


class TestLLMProjection:
    def test_truncates_value_counts_to_top_n(self):
        levels = [f"level_{i}" for i in range(15)]  # 15 distinct single-occurrence levels
        df = _df(region=levels)
        tool = CategoricalProfileTool()
        raw = tool.run(df)
        projected = tool.to_llm_dict(raw)
        assert len(projected["columns"][0]["value_counts"]) <= 10
        assert len(raw["columns"][0]["value_counts"]) == 15

    def test_projection_never_grows_payload(self):
        import json
        df = _df(region=["North", "South", "East", "West"] * 5)
        tool = CategoricalProfileTool()
        raw = tool.run(df)
        projected = tool.to_llm_dict(raw)
        assert len(json.dumps(projected, default=str)) <= len(json.dumps(raw, default=str))

    def test_other_fields_pass_through_unchanged(self):
        df = _df(region=["North", "South", "North"])
        tool = CategoricalProfileTool()
        raw = tool.run(df)
        projected = tool.to_llm_dict(raw)
        col = projected["columns"][0]
        assert col["narrative"] == raw["columns"][0]["narrative"]
        assert col["imbalance_ratio"] == raw["columns"][0]["imbalance_ratio"]
        assert col["normalized_entropy"] == raw["columns"][0]["normalized_entropy"]
