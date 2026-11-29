from itertools import combinations

import numpy as np
import pytest

from parksight.optimize.coverage import covered_fraction, greedy_indices


@pytest.mark.parametrize("seed", range(12))
def test_greedy_approximation(seed):
    rng = np.random.default_rng(seed)
    coords = rng.random((8, 2))
    weights = rng.integers(1, 20, size=8).astype(float)
    reach = 0.35
    teams = 3
    chosen, gains, shares = greedy_indices(coords, weights, teams, reach)
    actual = covered_fraction(coords, coords[chosen], weights, reach)
    optimum = max(
        covered_fraction(coords, coords[list(group)], weights, reach)
        for group in combinations(range(len(coords)), teams)
    )
    assert len(chosen) == len(set(chosen)) <= teams
    assert all(g > 0 for g in gains)
    assert np.all(np.diff(shares) >= 0)
    assert actual == pytest.approx(shares[-1])
    assert actual <= optimum + 1e-10
    assert actual >= (1 - (1 - 1 / teams) ** teams) * optimum - 1e-10


def test_overlapping_neighborhoods_count_once():
    coords = np.array([[0., 0.], [0., 0.1], [0., 0.2]])
    weights = np.array([2., 4., 8.])
    chosen, gains, shares = greedy_indices(coords, weights, 3, 0.11)
    assert chosen == [1]
    assert gains == [14.]
    assert shares == [1.]


def test_empty_and_zero_weight():
    coords = np.empty((0, 2))
    assert greedy_indices(coords, np.empty(0), 2) == ([], [], [])
    assert covered_fraction(coords, np.zeros((1, 2)), np.empty(0)) == 0
    assert greedy_indices(np.zeros((2, 2)), np.zeros(2), 2) == ([], [], [])


@pytest.mark.parametrize("weights,reach", [
    (np.array([-1., 1.]), .1),
    (np.array([np.nan, 1.]), .1),
    (np.array([1., 1.]), -1.),
    (np.array([1., 1.]), np.inf),
    (np.array([1.]), .1),
])
def test_invalid_coverage_inputs(weights, reach):
    with pytest.raises(ValueError):
        greedy_indices(np.zeros((2, 2)), weights, 2, reach)
