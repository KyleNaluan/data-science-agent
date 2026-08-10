"""
Tests for type-aware analysis routing (issue #17).

Numeric analyses route on the type schema_inference inferred, not on the
pandas dtype. Identifiers and 0/1 flags are stored as numbers but are not
measurements, and analysing them produced the defects these tests pin down:
histograms for primary keys, and "strongly right-skewed, consider a log1p
transform" for a boolean.
"""
import numpy as np
import pandas as pd
import pytest

from ds_agent.tools.base import select_categorical_columns, select_numeric_columns
from ds_agent.tools.categorical_profile import CategoricalProfileTool
from ds_agent.tools.correlation import CorrelationTool
from ds_agent.tools.distribution import DistributionTool
from ds_agent.tools.feature_suggestion import FeatureSuggestionTool
from ds_agent.tools.group_comparison import GroupComparisonTool
from ds_agent.tools.model_readiness import ModelReadinessTool
from ds_agent.tools.outlier import OutlierTool
from ds_agent.tools.schema_inference import infer_schema
from ds_agent.tools.temporal_profile import TemporalProfileTool


def _types(df: pd.DataFrame) -> dict[str, str]:
    return {c["name"]: c["inferred_type"] for c in infer_schema(df).to_dict()["columns"]}


@pytest.fixture
def flag_and_id_df() -> pd.DataFrame:
    """Mirrors the audited retail dataset: a primary key, a 0/1 flag, real measures."""
    rng = np.random.default_rng(7)
    n = 300
    return pd.DataFrame({
        "order_id": np.arange(100000, 100000 + n),
        "returned": rng.integers(0, 2, n),
        "order_value": np.round(rng.lognormal(3.6, 0.9, n), 2),
        "quantity": rng.poisson(3, n) + 1,
        "region": rng.choice(["North", "South", "East"], n),
    })


class TestBinaryFlagInference:
    def test_zero_one_integer_column_is_boolean(self, flag_and_id_df):
        assert _types(flag_and_id_df)["returned"] == "boolean"

    def test_zero_one_column_with_nulls_is_still_boolean(self):
        # NaNs coerce an int flag column to float64; it is still a flag.
        df = pd.DataFrame({"flag": [0.0, 1.0, np.nan, 1.0, 0.0, np.nan]})
        assert _types(df)["flag"] == "boolean"

    def test_two_valued_measurement_stays_numeric(self):
        df = pd.DataFrame({"dose_mg": [5, 10] * 20})
        assert _types(df)["dose_mg"] == "numeric"

    def test_all_zero_column_stays_numeric(self):
        # Degenerate rather than clearly an indicator — both values must appear.
        df = pd.DataFrame({"never_set": [0] * 30})
        assert _types(df)["never_set"] == "numeric"

    def test_real_measurement_is_unaffected(self, flag_and_id_df):
        types = _types(flag_and_id_df)
        assert types["order_value"] == "numeric"
        assert types["quantity"] == "numeric"

    def test_high_cardinality_key_still_reads_as_identifier(self, flag_and_id_df):
        assert _types(flag_and_id_df)["order_id"] == "identifier"


class TestSelectionHelpers:
    def test_types_filter_out_identifiers_and_flags(self, flag_and_id_df):
        selected = select_numeric_columns(
            flag_and_id_df, None, _types(flag_and_id_df)
        )
        assert selected == ["order_value", "quantity"]

    def test_without_types_falls_back_to_dtype(self, flag_and_id_df):
        selected = select_numeric_columns(flag_and_id_df, None, None)
        assert selected == ["order_id", "returned", "order_value", "quantity"]

    def test_fallback_matches_legacy_select_dtypes(self, flag_and_id_df):
        assert select_numeric_columns(flag_and_id_df, None, None) == (
            flag_and_id_df.select_dtypes(include="number").columns.tolist()
        )

    def test_explicit_request_is_still_type_filtered(self, flag_and_id_df):
        selected = select_numeric_columns(
            flag_and_id_df, ["order_id", "order_value"], _types(flag_and_id_df)
        )
        assert selected == ["order_value"]

    def test_unknown_requested_column_is_skipped(self, flag_and_id_df):
        assert select_numeric_columns(flag_and_id_df, ["nope"], None) == []

    def test_bool_dtype_is_never_numeric(self):
        df = pd.DataFrame({"ok": [True, False, True], "n": [1.0, 2.0, 3.0]})
        assert select_numeric_columns(df, None, None) == ["n"]

    def test_categorical_selection_uses_types(self):
        df = pd.DataFrame({
            "when": ["2024-01-15", "2024-02-20", "2024-03-25"] * 5,
            "label": ["a", "b", "c"] * 5,
        })
        types = _types(df)
        assert types["when"] == "datetime"
        assert select_categorical_columns(df, types) == ["label"]

    def test_categorical_selection_falls_back_to_dtype(self):
        df = pd.DataFrame({"label": ["a", "b"], "n": [1, 2]})
        assert select_categorical_columns(df, None) == ["label"]


class TestToolsHonourTypes:
    @pytest.fixture
    def types(self, flag_and_id_df):
        return _types(flag_and_id_df)

    def test_distribution_skips_identifiers_and_flags(self, flag_and_id_df, types):
        result = DistributionTool().run(flag_and_id_df, column_types=types)
        analysed = {c["column"] for c in result["columns"]}
        assert analysed == {"order_value", "quantity"}

    def test_outlier_skips_identifiers_and_flags(self, flag_and_id_df, types):
        result = OutlierTool().run(flag_and_id_df, column_types=types)
        analysed = {c["column"] for c in result["columns"]}
        assert "order_id" not in analysed
        assert "returned" not in analysed

    def test_correlation_skips_identifiers_and_flags(self, flag_and_id_df, types):
        result = CorrelationTool().run(flag_and_id_df, column_types=types)
        assert set(result["columns"]) == {"order_value", "quantity"}

    def test_no_transform_advice_for_a_flag(self, flag_and_id_df, types):
        result = FeatureSuggestionTool().run(flag_and_id_df, column_types=types)
        flagged = [
            s for s in result["suggestions"]
            if "returned" in s["columns"] or "order_id" in s["columns"]
        ]
        assert flagged == []

    def test_datetime_column_gets_no_encoding_advice(self):
        df = pd.DataFrame({
            "order_date": pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d"),
            "region": ["a", "b", "c"] * 20,
            "amount": np.linspace(1, 100, 60),
        })
        types = _types(df)
        assert types["order_date"] == "datetime"
        result = FeatureSuggestionTool().run(df, column_types=types)
        assert not any("order_date" in s["columns"] for s in result["suggestions"])

    def test_real_measurements_still_analysed(self, flag_and_id_df, types):
        result = DistributionTool().run(flag_and_id_df, column_types=types)
        assert {c["column"] for c in result["columns"]} == {"order_value", "quantity"}
        assert all(c["sample_count"] > 0 for c in result["columns"])

    def test_categorical_profile_skips_ids_flags_and_measurements(self, flag_and_id_df, types):
        result = CategoricalProfileTool().run(flag_and_id_df, column_types=types)
        assert {c["column"] for c in result["columns"]} == {"region"}

    def test_group_comparison_skips_identifier_as_numeric(self, flag_and_id_df, types):
        result = GroupComparisonTool().run(flag_and_id_df, column_types=types)
        numeric_used = {c["numeric"] for c in result["comparisons"]}
        assert "order_id" not in numeric_used

    def test_model_readiness_treats_identifier_as_neither_target_type(self, flag_and_id_df, types):
        result = ModelReadinessTool().run(flag_and_id_df, column_types=types)
        candidate_columns = {t["column"] for t in result["target_candidates"]}
        assert "order_id" not in candidate_columns

    def test_temporal_profile_only_analyses_datetime_columns(self):
        df = pd.DataFrame({
            "order_date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "amount": range(30),
            "region": ["a", "b"] * 15,
        })
        types = _types(df)
        assert types["order_date"] == "datetime"
        result = TemporalProfileTool().run(df, column_types=types)
        assert {c["column"] for c in result["columns"]} == {"order_date"}


class TestBackwardCompatibility:
    """A tool called with no column_types must behave exactly as it used to."""

    @pytest.mark.parametrize(
        "tool", [DistributionTool(), OutlierTool(), CorrelationTool(), FeatureSuggestionTool()]
    )
    def test_no_types_preserves_dtype_behaviour(self, tool, flag_and_id_df):
        result = tool.run(flag_and_id_df)
        if "columns" in result and isinstance(result["columns"], list):
            analysed = {
                c["column"] if isinstance(c, dict) else c for c in result["columns"]
            }
            # order_id and returned are numeric by dtype, so they come back.
            assert "order_id" in analysed
