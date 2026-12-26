import numpy as np
import pytest

from omitrack.appearance import appearance_cost, extract_feature, feature_distance, update_feature


def test_color_distance_and_crop():
    red = np.full((80, 60, 3), (0, 0, 255), dtype=np.uint8)
    blue = np.full((80, 60, 3), (255, 0, 0), dtype=np.uint8)
    first = extract_feature(red, [-5, -5, 40, 70])
    second = extract_feature(blue, [0, 0, 40, 70])
    assert np.isclose(first.sum(), 1)
    assert feature_distance(first, first) < 1e-6
    assert feature_distance(first, second) > 0.8
    assert extract_feature(red, [100, 100, 120, 120]) is None


def test_feature_update_and_missing_cost():
    first = np.array([1.0, 0.0])
    second = np.array([0.0, 1.0])
    assert np.allclose(update_feature(first, second, 0.25), [0.75, 0.25])
    assert appearance_cost([first, None], [second, None])[1, 0] == 0.5
    with pytest.raises(ValueError):
        feature_distance(first, np.zeros(2))


def test_cost_matches_pairwise_distance():
    first = np.array([0.2, 0.8])
    second = np.array([0.7, 0.3])
    costs = appearance_cost([first, None], [second, first])
    assert costs[0, 0] == pytest.approx(feature_distance(first, second))
    assert costs[0, 1] == pytest.approx(0, abs=1e-7)
    assert np.all(costs[1] == 0.5)
