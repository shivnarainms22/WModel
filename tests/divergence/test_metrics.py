import numpy as np
import pytest

from wmfd.divergence.metrics import normalised_pixel_distance, state_distance


def test_state_distance_is_zero_for_identical():
    a = np.array([1.0, 2.0, 3.0])
    assert state_distance(a, a) == pytest.approx(0.0)


def test_state_distance_is_normalised_l2():
    a = np.array([0.0, 0.0])
    b = np.array([3.0, 4.0])
    # L2 = 5.0, divided by sqrt(dim) = sqrt(2)
    assert state_distance(a, b) == pytest.approx(5.0 / np.sqrt(2))


def test_state_distance_is_symmetric():
    a = np.array([1.0, -2.0, 0.5])
    b = np.array([0.0, 3.0, -1.0])
    assert state_distance(a, b) == pytest.approx(state_distance(b, a))


def test_state_distance_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        state_distance(np.zeros(3), np.zeros(4))


def test_state_distance_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        state_distance(np.array([]), np.array([]))


def test_state_distance_rejects_non_finite():
    with pytest.raises(ValueError, match="finite"):
        state_distance(np.array([np.nan]), np.array([0.0]))


def test_normalised_pixel_distance_bounded_zero_to_one():
    a = np.zeros((4, 4, 3))
    b = np.ones((4, 4, 3))
    assert normalised_pixel_distance(a, a) == pytest.approx(0.0)
    assert normalised_pixel_distance(a, b) == pytest.approx(1.0)


def test_normalised_pixel_distance_rejects_out_of_range():
    with pytest.raises(ValueError, match="range"):
        normalised_pixel_distance(np.full((2, 2, 3), 2.0), np.zeros((2, 2, 3)))
