"""Unit tests for ModelReadinessTool (issue #32)."""
import numpy as np
import pandas as pd
import pytest

from ds_agent.tools.model_readiness import ModelReadinessTool


def _df(**kwargs) -> pd.DataFrame:
    return pd.DataFrame(kwargs)


class TestTargetCandidates:
    def test_low_cardinality_categorical_is_classification_candidate(self):
        df = _df(
            segment=["a", "b", "a", "b", "c"] * 10,
            amount=np.linspace(1, 100, 50),
        )
        result = ModelReadinessTool().run(df)
        classification = [
            t for t in result["target_candidates"] if t["task_type"] == "classification"
        ]
        assert any(t["column"] == "segment" for t in classification)

    def test_boolean_column_is_classification_candidate(self):
        df = _df(
            returned=[True, False] * 25,
            amount=np.linspace(1, 100, 50),
        )
        column_types = {"returned": "boolean", "amount": "numeric"}
        result = ModelReadinessTool().run(df, column_types=column_types)
        classification = [
            t for t in result["target_candidates"] if t["task_type"] == "classification"
        ]
        assert any(t["column"] == "returned" for t in classification)

    def test_high_variance_numeric_is_regression_candidate(self):
        rng = np.random.default_rng(1)
        df = _df(
            order_value=rng.lognormal(3, 1.5, 200),  # high CV
            flag=rng.integers(0, 2, 200),
        )
        column_types = {"order_value": "numeric", "flag": "boolean"}
        result = ModelReadinessTool().run(df, column_types=column_types)
        regression = [t for t in result["target_candidates"] if t["task_type"] == "regression"]
        assert any(t["column"] == "order_value" for t in regression)

    def test_regression_candidates_ranked_by_coefficient_of_variation(self):
        df = _df(
            low_cv=[100, 101, 99, 100, 102, 98] * 10,
            high_cv=[1, 50, 2, 80, 5, 120] * 10,
        )
        result = ModelReadinessTool().run(df)
        regression = [t for t in result["target_candidates"] if t["task_type"] == "regression"]
        columns_in_order = [t["column"] for t in regression]
        assert columns_in_order.index("high_cv") < columns_in_order.index("low_cv")

    def test_high_cardinality_categorical_excluded(self):
        df = _df(
            free_text=[f"val_{i}" for i in range(100)],  # 100 unique -> not a target candidate
            amount=range(100),
        )
        result = ModelReadinessTool().run(df)
        classification = [
            t for t in result["target_candidates"] if t["task_type"] == "classification"
        ]
        assert not any(t["column"] == "free_text" for t in classification)

    def test_single_level_column_excluded(self):
        df = _df(constant=["only"] * 20, amount=range(20))
        result = ModelReadinessTool().run(df)
        classification = [
            t for t in result["target_candidates"] if t["task_type"] == "classification"
        ]
        assert not any(t["column"] == "constant" for t in classification)

    def test_near_unique_column_excluded_even_under_absolute_level_cap(self):
        # 20 unique names in 20 rows: clears the absolute <=20-level cap but
        # is a row identifier, not a class label (unique_rate == 1.0).
        df = _df(name=[f"person_{i}" for i in range(20)], amount=range(20))
        result = ModelReadinessTool().run(df)
        classification = [
            t for t in result["target_candidates"] if t["task_type"] == "classification"
        ]
        assert not any(t["column"] == "name" for t in classification)


class TestLeakageSuspects:
    def test_near_duplicate_numeric_column_flagged(self):
        rng = np.random.default_rng(2)
        base = rng.normal(0, 1, 300)
        df = _df(
            target=base,
            leaky_copy=base + rng.normal(0, 0.001, 300),  # r ~= 1
            unrelated=rng.normal(0, 1, 300),
        )
        result = ModelReadinessTool().run(df)
        suspects = result["leakage_suspects"]
        pairs = {(s["target"], s["other"]) for s in suspects}
        assert ("target", "leaky_copy") in pairs or ("leaky_copy", "target") in pairs

    def test_no_leakage_among_independent_columns(self):
        rng = np.random.default_rng(3)
        df = _df(
            a=rng.normal(0, 1, 300),
            b=rng.normal(0, 1, 300),
        )
        result = ModelReadinessTool().run(df)
        assert result["leakage_suspects"] == []

    def test_singleton_groups_do_not_produce_trivial_leakage(self):
        # If a near-unique categorical column somehow reached the leakage
        # check, one-row-per-level groups would give eta^2 = 1.0 for any
        # numeric column trivially (zero within-group variance). Regression
        # guard for that degenerate case, independent of the target-
        # candidate filter that normally keeps such columns out entirely.
        from ds_agent.tools.model_readiness import _leakage_suspects

        df = _df(
            name=[f"person_{i}" for i in range(20)],
            amount=range(20),
        )
        fake_candidates = [{"column": "name", "task_type": "classification"}]
        suspects = _leakage_suspects(df, fake_candidates, ["amount"], 0.95, 0.80)
        assert suspects == []

    def test_categorical_target_leakage_via_eta_squared(self):
        rng = np.random.default_rng(4)
        # numeric column almost perfectly separates the two classes.
        cls_a = rng.normal(0, 0.1, 100)
        cls_b = rng.normal(100, 0.1, 100)
        df = _df(
            label=["a"] * 100 + ["b"] * 100,
            score=np.concatenate([cls_a, cls_b]),
        )
        column_types = {"label": "categorical", "score": "numeric"}
        result = ModelReadinessTool().run(df, column_types=column_types)
        pairs = {(s["target"], s["other"]) for s in result["leakage_suspects"]}
        assert ("label", "score") in pairs


class TestMulticollinearity:
    def test_correlated_pair_clustered(self):
        rng = np.random.default_rng(5)
        base = rng.normal(0, 1, 200)
        df = _df(
            a=base,
            b=base * 2 + rng.normal(0, 0.01, 200),  # r ~= 1
            c=rng.normal(0, 1, 200),  # unrelated
        )
        result = ModelReadinessTool().run(df)
        clusters = result["multicollinearity_clusters"]
        assert len(clusters) == 1
        assert set(clusters[0]["columns"]) == {"a", "b"}

    def test_no_clusters_when_uncorrelated(self):
        rng = np.random.default_rng(6)
        df = _df(a=rng.normal(0, 1, 100), b=rng.normal(0, 1, 100))
        assert ModelReadinessTool().run(df)["multicollinearity_clusters"] == []

    def test_three_way_cluster_grouped_together(self):
        rng = np.random.default_rng(7)
        base = rng.normal(0, 1, 200)
        df = _df(
            a=base,
            b=base + rng.normal(0, 0.01, 200),
            c=base + rng.normal(0, 0.01, 200),
        )
        clusters = ModelReadinessTool().run(df)["multicollinearity_clusters"]
        assert len(clusters) == 1
        assert set(clusters[0]["columns"]) == {"a", "b", "c"}


class TestCardinalityRisk:
    def test_high_cardinality_categorical_flagged(self):
        df = _df(
            free_text=[f"val_{i}" for i in range(100)],
            amount=range(100),
        )
        result = ModelReadinessTool().run(df)
        flagged = {r["column"] for r in result["cardinality_risks"]}
        assert "free_text" in flagged

    def test_low_cardinality_not_flagged(self):
        df = _df(region=["a", "b", "c"] * 20, amount=range(60))
        result = ModelReadinessTool().run(df)
        assert result["cardinality_risks"] == []


class TestClassBalance:
    def test_imbalanced_candidate_flagged(self):
        df = _df(
            label=["majority"] * 95 + ["minority"] * 5,
            amount=range(100),
        )
        result = ModelReadinessTool().run(df)
        flagged = {f["column"] for f in result["class_balance_flags"]}
        assert "label" in flagged

    def test_balanced_candidate_not_flagged(self):
        df = _df(
            label=["a"] * 50 + ["b"] * 50,
            amount=range(100),
        )
        result = ModelReadinessTool().run(df)
        assert result["class_balance_flags"] == []


class TestEffectiveSampleSize:
    def test_no_missing_values_full_retention(self):
        df = _df(a=range(50), b=range(50))
        result = ModelReadinessTool().run(df)
        ess = result["effective_sample_size"]
        assert ess["total_rows"] == 50
        assert ess["complete_case_rows"] == 50
        assert ess["retention_rate"] == pytest.approx(1.0)

    def test_missing_values_reduce_complete_case_count(self):
        a = [1, 2, None, 4, 5, None, 7, 8, 9, 10]
        df = _df(a=a, b=range(10))
        result = ModelReadinessTool().run(df)
        ess = result["effective_sample_size"]
        assert ess["total_rows"] == 10
        assert ess["complete_case_rows"] == 8
        assert ess["retention_rate"] == pytest.approx(0.8)


class TestSummary:
    def test_summary_mentions_retention_rate(self):
        df = _df(a=range(50), b=range(50))
        result = ModelReadinessTool().run(df)
        assert "100.0%" in result["summary"]

    def test_summary_is_a_string(self):
        df = _df(a=range(10), region=["x", "y"] * 5)
        result = ModelReadinessTool().run(df)
        assert isinstance(result["summary"], str)
        assert len(result["summary"]) > 0


class TestAggregateOnly:
    def test_no_row_level_data(self):
        rng = np.random.default_rng(9)
        df = _df(
            a=rng.normal(0, 1, 100),
            b=rng.normal(0, 1, 100),
            region=["x", "y"] * 50,
        )
        result = ModelReadinessTool().run(df)
        assert "row_values" not in result
        assert "raw_data" not in result
