"""
Tests for the LLM payload projection (issue #16).

`Tool.run()` returns everything the chart renderer and report need;
`Tool.to_llm_dict()` projects that down to what the model can reason about.
The bulk arrays that get dropped — histogram bins, outlier row indices, the
full correlation matrix — are what pushed a single request past Groq's
free-tier 12,000 tokens-per-minute ceiling.
"""
import json

import numpy as np
import pandas as pd
import pytest

from ds_agent.cli import _DEFAULT_TOOLS
from ds_agent.tools.correlation import CorrelationTool
from ds_agent.tools.distribution import DistributionTool
from ds_agent.tools.group_comparison import GroupComparisonTool
from ds_agent.tools.missing_value import MissingValueTool
from ds_agent.tools.outlier import OutlierTool
from ds_agent.tools.schema_inference import SchemaInferenceTool
from ds_agent.tools.temporal_profile import TemporalProfileTool

# Budgets the projection has to clear on the fixture below. Each is set above
# the value measured when the projection landed; the gap is regression headroom.
#
# The per-tool budgets are the meaningful guard: they cover exactly the three
# tools that carry bulk render-only arrays, which is what the projection is for.
#
# The aggregate budget is deliberately looser, because it is diluted by tools
# that have nothing to project — schema_inference, missing_value_analysis,
# feature_suggestion, and (Phase 2, issues #29-#31) categorical_profile,
# temporal_profile, and group_comparison are all aggregate-only by
# construction (no bin arrays, no row indices, no full matrix) and so pass
# through to_llm_dict's default identity projection whole. Six of nine
# registered tools have nothing to trim, so no projection can push the
# aggregate much below that floor. The aggregate also moves with dataset
# shape: it improves with more columns (the correlation matrix grows
# quadratically) and with more rows (more bins and more outlier indices), so
# it is a shape-dependent proxy rather than a contract. Measured here: 48.0%
# aggregate; 25.3% / 26.9% / 18.4% for distribution / outlier / correlation
# (unchanged by Phase 2 — those three tools are the only ones this guard is
# actually for).
MAX_PROJECTED_FRACTION = 0.55
MAX_PROJECTED_FRACTION_BY_TOOL = {
    "distribution_analysis": 0.35,
    "outlier_detection": 0.35,
    "correlation_analysis": 0.25,
}


def _payload_size(obj: dict) -> int:
    """Serialized size, the way tool output actually reaches the model."""
    return len(json.dumps(obj, default=str))


@pytest.fixture(scope="module")
def representative_df() -> pd.DataFrame:
    """A report-sized CSV: 5,000 rows x 15 columns, mixed types, real tails.

    This is the shape the payload problem was measured on — heavy-tailed
    money columns produce a realistic number of outlier indices, and 12
    numeric columns produce a realistic correlation matrix.
    """
    rng = np.random.default_rng(20260810)
    n = 5000

    order_value = np.round(rng.lognormal(3.6, 0.9, n), 2)
    order_value[rng.choice(n, 12, replace=False)] *= 40  # a few extreme orders
    quantity = rng.poisson(2.4, n) + 1

    frame = pd.DataFrame({
        "order_value": order_value,
        "quantity": quantity,
        "unit_price": np.round(order_value / quantity, 2),
        "discount_rate": np.clip(rng.beta(1.6, 8.0, n), 0, 0.6).round(3),
        "ship_days": np.clip(rng.normal(4.2, 1.9, n).round(), 1, None),
        "csat_score": np.clip(rng.normal(4.15, 0.75, n), 1, 5).round(1),
        "margin": np.round(order_value * rng.normal(0.31, 0.06, n), 2),
        "basket_size": rng.poisson(3.1, n) + 1,
        "tenure_days": rng.integers(1, 2000, n),
        "visits": rng.poisson(7.0, n) + 1,
        "refund_amount": np.round(rng.lognormal(1.0, 1.4, n), 2),
        "shipping_cost": np.round(rng.gamma(2.0, 3.0, n), 2),
        "region": rng.choice(["North", "South", "East", "West", "Central"], n),
        "channel": rng.choice(["web", "mobile", "store", "partner"], n),
        "segment": rng.choice(["consumer", "smb", "enterprise"], n),
    })
    return frame


class TestProjectionSize:
    def test_projected_payload_is_a_fraction_of_raw(self, representative_df):
        raw_total = 0
        projected_total = 0
        for tool in _DEFAULT_TOOLS:
            output = tool.run(representative_df)
            raw_total += _payload_size(output)
            projected_total += _payload_size(tool.to_llm_dict(output))

        fraction = projected_total / raw_total
        assert fraction < MAX_PROJECTED_FRACTION, (
            f"projection is {fraction:.1%} of raw payload "
            f"({projected_total} of {raw_total} chars); "
            f"budget is {MAX_PROJECTED_FRACTION:.0%}"
        )

    def test_bulk_array_tools_each_clear_their_budget(self, representative_df):
        """The guard that actually matters: the three tools the projection is for."""
        by_name = {tool.name: tool for tool in _DEFAULT_TOOLS}
        for name, budget in MAX_PROJECTED_FRACTION_BY_TOOL.items():
            tool = by_name[name]
            output = tool.run(representative_df)
            fraction = _payload_size(tool.to_llm_dict(output)) / _payload_size(output)
            assert fraction < budget, (
                f"{name} projection is {fraction:.1%} of its raw output; "
                f"budget is {budget:.0%}"
            )

    def test_projection_never_grows_a_payload(self, representative_df):
        for tool in _DEFAULT_TOOLS:
            output = tool.run(representative_df)
            assert _payload_size(tool.to_llm_dict(output)) <= _payload_size(output), (
                f"{tool.name} projection is larger than its raw output"
            )


class TestDistributionProjection:
    def test_drops_bin_arrays(self, representative_df):
        tool = DistributionTool()
        projected = tool.to_llm_dict(tool.run(representative_df))
        for col in projected["columns"]:
            assert "bin_counts" not in col
            assert "bin_edges" not in col

    def test_keeps_shape_information(self, representative_df):
        tool = DistributionTool()
        projected = tool.to_llm_dict(tool.run(representative_df))
        for col in projected["columns"]:
            assert set(col["five_number_summary"]) == {"min", "q1", "median", "q3", "max"}
            assert set(col["modal_bin"]) == {"lower", "upper", "count"}
            assert "skew" in col and "kurtosis" in col and "narrative" in col

    def test_run_still_carries_bins_for_charts(self, representative_df):
        result = DistributionTool().run(representative_df)
        for col in result["columns"]:
            assert len(col["bin_edges"]) == len(col["bin_counts"]) + 1

    def test_five_number_summary_is_ordered(self, representative_df):
        for col in DistributionTool().run(representative_df)["columns"]:
            s = col["five_number_summary"]
            assert s["min"] <= s["q1"] <= s["median"] <= s["q3"] <= s["max"]

    def test_modal_bin_is_the_tallest_bin(self):
        df = pd.DataFrame({"x": [1.0] * 50 + [9.0] * 5})
        col = DistributionTool().run(df)["columns"][0]
        assert col["modal_bin"]["count"] == max(col["bin_counts"])
        assert col["modal_bin"]["lower"] <= 1.0 <= col["modal_bin"]["upper"]


class TestOutlierProjection:
    def test_drops_row_indices(self, representative_df):
        tool = OutlierTool()
        projected = tool.to_llm_dict(tool.run(representative_df))
        for col in projected["columns"]:
            assert "outlier_indices" not in col["iqr_method"]
            assert "outlier_indices" not in col["zscore_method"]

    def test_keeps_counts_and_bounds(self, representative_df):
        tool = OutlierTool()
        projected = tool.to_llm_dict(tool.run(representative_df))
        for col in projected["columns"]:
            assert "outlier_count" in col["iqr_method"]
            assert "lower_bound" in col["iqr_method"]
            assert "upper_bound" in col["iqr_method"]
            assert "outlier_count" in col["zscore_method"]

    def test_run_still_carries_indices_for_charts(self, representative_df):
        result = OutlierTool().run(representative_df)
        assert any(
            col["iqr_method"]["outlier_indices"] for col in result["columns"]
        ), "fixture should produce outliers for the chart overlay to plot"


class TestCorrelationProjection:
    def test_drops_full_matrix(self, representative_df):
        tool = CorrelationTool()
        projected = tool.to_llm_dict(tool.run(representative_df))
        assert "matrix" not in projected

    def test_keeps_ranked_pairs(self, representative_df):
        tool = CorrelationTool()
        raw = tool.run(representative_df)
        projected = tool.to_llm_dict(raw)
        assert projected["ranked_pairs"] == raw["ranked_pairs"]
        assert projected["narrative_pairs"] == raw["narrative_pairs"]
        assert projected["columns"] == raw["columns"]

    def test_run_still_carries_matrix_for_heatmap(self, representative_df):
        result = CorrelationTool().run(representative_df)
        assert result["matrix"], "heatmap needs the full matrix"


class TestDefaultProjectionIsIdentity:
    @pytest.mark.parametrize(
        "tool",
        [SchemaInferenceTool(), MissingValueTool(), TemporalProfileTool(), GroupComparisonTool()],
    )
    def test_tools_without_bulk_arrays_pass_through(self, tool, representative_df):
        output = tool.run(representative_df)
        assert tool.to_llm_dict(output) == output
