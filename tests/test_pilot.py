import numpy as np

from ea_probe_validity.pilot import _dom_fit, _spearman


def test_spearman_detects_monotonic_order():
    assert _spearman(np.array([1.0, 2.0, 4.0]), np.array([10.0, 20.0, 30.0])) == 1.0
    assert _spearman(np.array([1.0, 2.0, 4.0]), np.array([30.0, 20.0, 10.0])) == -1.0


def test_difference_of_means_points_toward_eval():
    x = np.array([[0.0, 0.0], [0.0, 2.0], [4.0, 0.0], [4.0, 2.0]])
    y = np.array([0, 0, 1, 1])
    direction, intercept = _dom_fit(x, y)
    scores = x @ direction - intercept
    assert scores[y == 1].mean() > scores[y == 0].mean()
