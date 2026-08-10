"""Unit tests for effect_size.py (issue #31).

Every effect-size value here is either hand-computed from the definition
(shown in comments) or a known boundary case — not just "does the code
agree with itself".
"""
import numpy as np
import pytest

from ds_agent.tools.effect_size import (
    cliffs_delta,
    cliffs_delta_magnitude,
    eta_squared,
    eta_squared_magnitude,
    overlap_verdict,
)


class TestCliffsDeltaKnownValues:
    def test_fully_separated_x_below_y_is_minus_one(self):
        assert cliffs_delta([1, 2, 3], [4, 5, 6]) == pytest.approx(-1.0)

    def test_fully_separated_x_above_y_is_plus_one(self):
        assert cliffs_delta([4, 5, 6], [1, 2, 3]) == pytest.approx(1.0)

    def test_identical_distributions_is_zero(self):
        assert cliffs_delta([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(0.0)

    def test_hand_computed_partial_overlap(self):
        # x=[1,2,3,4], y=[3,4,5,6]. Pairwise (x_i, y_j) outcomes, x>y counted
        # favorable, x<y unfavorable, x==y a tie:
        #   x=1: 0 fav, 4 unfav (vs 3,4,5,6)
        #   x=2: 0 fav, 4 unfav
        #   x=3: 0 fav, 3 unfav, 1 tie (vs y=3)
        #   x=4: 1 fav (vs y=3), 2 unfav (vs 5,6), 1 tie (vs y=4)
        # favorable=1, unfavorable=13, ties=2, total=16
        # delta = (1 - 13) / 16 = -0.75
        assert cliffs_delta([1, 2, 3, 4], [3, 4, 5, 6]) == pytest.approx(-0.75)

    def test_single_element_groups(self):
        # x=5 > y=3 -> delta = 1
        assert cliffs_delta([5], [3]) == pytest.approx(1.0)

    def test_empty_group_returns_zero(self):
        assert cliffs_delta([], [1, 2, 3]) == 0.0
        assert cliffs_delta([1, 2, 3], []) == 0.0


class TestCliffsDeltaProperties:
    def test_bounded_between_minus_one_and_one(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            x = rng.normal(0, 1, rng.integers(2, 50))
            y = rng.normal(rng.uniform(-2, 2), 1, rng.integers(2, 50))
            delta = cliffs_delta(x, y)
            assert -1.0 <= delta <= 1.0

    def test_antisymmetric_under_swap(self):
        rng = np.random.default_rng(4)
        x = rng.normal(0, 1, 30)
        y = rng.normal(1.5, 1, 25)
        assert cliffs_delta(x, y) == pytest.approx(-cliffs_delta(y, x))

    def test_larger_separation_gives_larger_magnitude(self):
        rng = np.random.default_rng(5)
        x = rng.normal(0, 1, 200)
        y_close = rng.normal(0.2, 1, 200)
        y_far = rng.normal(3.0, 1, 200)
        assert abs(cliffs_delta(x, y_close)) < abs(cliffs_delta(x, y_far))


class TestCliffsDeltaMagnitude:
    def test_negligible_below_0_147(self):
        assert cliffs_delta_magnitude(0.10) == "negligible"

    def test_small_below_0_33(self):
        assert cliffs_delta_magnitude(0.20) == "small"

    def test_medium_below_0_474(self):
        assert cliffs_delta_magnitude(0.40) == "medium"

    def test_large_at_or_above_0_474(self):
        assert cliffs_delta_magnitude(0.50) == "large"
        assert cliffs_delta_magnitude(1.0) == "large"

    def test_magnitude_ignores_sign(self):
        assert cliffs_delta_magnitude(-0.50) == cliffs_delta_magnitude(0.50)

    def test_boundary_values(self):
        assert cliffs_delta_magnitude(0.147) == "small"
        assert cliffs_delta_magnitude(0.33) == "medium"
        assert cliffs_delta_magnitude(0.474) == "large"


class TestEtaSquaredKnownValues:
    def test_hand_computed_three_groups(self):
        # groups [1,2,3], [4,5,6], [7,8,9]; grand_mean=5
        # SS_between = 3*(2-5)^2 + 3*(5-5)^2 + 3*(8-5)^2 = 27 + 0 + 27 = 54
        # SS_total = sum((x-5)^2 for x in 1..9) = 16+9+4+1+0+1+4+9+16 = 60
        # eta^2 = 54/60 = 0.9
        assert eta_squared([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == pytest.approx(0.9)

    def test_identical_group_means_is_zero(self):
        assert eta_squared([[1, 2, 3], [1, 2, 3], [1, 2, 3]]) == pytest.approx(0.0)

    def test_two_groups_matches_direct_computation(self):
        # groups [0,0,0,0], [10,10,10,10]; grand_mean=5
        # SS_between = 4*(0-5)^2 + 4*(10-5)^2 = 100+100=200
        # SS_total = 4*25 + 4*25 = 200 -> eta^2 = 1.0 (zero within-group variance)
        assert eta_squared([[0, 0, 0, 0], [10, 10, 10, 10]]) == pytest.approx(1.0)

    def test_zero_total_variance_is_zero_not_nan(self):
        assert eta_squared([[5, 5], [5, 5]]) == 0.0

    def test_fewer_than_two_nonempty_groups_is_zero(self):
        assert eta_squared([[1, 2, 3]]) == 0.0
        assert eta_squared([[1, 2, 3], []]) == 0.0


class TestEtaSquaredProperties:
    def test_bounded_between_zero_and_one(self):
        rng = np.random.default_rng(6)
        for _ in range(20):
            groups = [rng.normal(rng.uniform(-3, 3), 1, rng.integers(2, 30)) for _ in range(4)]
            e = eta_squared(groups)
            assert 0.0 <= e <= 1.0

    def test_more_separated_groups_have_larger_eta(self):
        rng = np.random.default_rng(8)
        close_groups = [rng.normal(0, 1, 100), rng.normal(0.3, 1, 100)]
        far_groups = [rng.normal(0, 1, 100), rng.normal(5.0, 1, 100)]
        assert eta_squared(close_groups) < eta_squared(far_groups)


class TestEtaSquaredMagnitude:
    def test_negligible_below_0_01(self):
        assert eta_squared_magnitude(0.005) == "negligible"

    def test_small_below_0_06(self):
        assert eta_squared_magnitude(0.03) == "small"

    def test_medium_below_0_14(self):
        assert eta_squared_magnitude(0.10) == "medium"

    def test_large_at_or_above_0_14(self):
        assert eta_squared_magnitude(0.20) == "large"

    def test_boundary_values(self):
        assert eta_squared_magnitude(0.01) == "small"
        assert eta_squared_magnitude(0.06) == "medium"
        assert eta_squared_magnitude(0.14) == "large"


class TestOverlapVerdict:
    def test_known_bands_map_to_text(self):
        assert overlap_verdict("negligible") == "the groups largely overlap"
        assert overlap_verdict("large") == "the groups are clearly separated"

    def test_unknown_band_has_a_fallback(self):
        assert "unclassified" in overlap_verdict("nonsense")
