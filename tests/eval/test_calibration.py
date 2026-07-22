import numpy as np
import pytest

from wmfd.eval.calibration import expected_calibration_error


def test_perfectly_calibrated_gives_zero_ece():
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([0, 0, 1, 1])
    assert expected_calibration_error(probs, labels, n_bins=2) == pytest.approx(0.0)


def test_maximally_miscalibrated_gives_one():
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([1, 1, 0, 0])
    assert expected_calibration_error(probs, labels, n_bins=2) == pytest.approx(1.0)


def test_empty_bins_are_skipped_not_counted_as_zero_error():
    probs = np.array([0.95, 0.95])
    labels = np.array([1, 1])
    assert expected_calibration_error(probs, labels, n_bins=10) == pytest.approx(0.05)


def test_rejects_probabilities_out_of_range():
    with pytest.raises(ValueError, match="range"):
        expected_calibration_error(np.array([1.5]), np.array([1]), n_bins=2)


def test_rejects_length_mismatch():
    with pytest.raises(ValueError, match="length"):
        expected_calibration_error(np.array([0.5, 0.5]), np.array([1]), n_bins=2)


def test_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        expected_calibration_error(np.array([]), np.array([]), n_bins=2)


def test_rejects_non_positive_bins():
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(np.array([0.5]), np.array([1]), n_bins=0)


def test_ece_is_bounded_in_unit_interval():
    rng = np.random.default_rng(0)
    probs = rng.random(200)
    labels = rng.integers(0, 2, size=200)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0
