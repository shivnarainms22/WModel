import numpy as np
import pytest

from wmfd.divergence.metrics import (
    normalised_pixel_distance,
    ssim_distance,
    state_distance,
)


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


# --- ssim_distance: the divergence label for pixel environments ---------------
#
# Raw per-pixel difference is explicitly not acceptable as a label. These tests
# pin the property that motivates SSIM rather than merely checking bounds.

SIDE = 64
FRAME = SIDE * SIDE * 3


def _frame(rng, *, scale=1.0):
    return (rng.random(FRAME) * scale).clip(0, 1)


def test_ssim_distance_is_zero_for_identical_frames():
    rng = np.random.default_rng(0)
    frame = _frame(rng)
    assert ssim_distance(frame, frame) == pytest.approx(0.0, abs=1e-9)


def test_ssim_distance_grows_with_structural_corruption():
    rng = np.random.default_rng(0)
    frame = _frame(rng)
    mildly = frame.copy()
    mildly[: FRAME // 10] = 0.0
    badly = frame.copy()
    badly[: FRAME // 2] = 0.0
    assert ssim_distance(frame, mildly) < ssim_distance(frame, badly)


def test_ssim_ignores_a_global_brightness_shift_more_than_pixel_difference_does():
    """The reason a per-pixel label was rejected.

    A uniform brightness offset leaves every structure intact. Mean absolute
    difference calls that a large divergence; SSIM, which compares local means
    and covariances, largely does not.
    """
    rng = np.random.default_rng(0)
    frame = (rng.random(FRAME) * 0.5 + 0.25).clip(0, 1)
    shifted = (frame + 0.1).clip(0, 1)

    scrambled = frame.copy()
    rng.shuffle(scrambled)  # same histogram, no structure preserved

    pixel_ratio = normalised_pixel_distance(frame, shifted) / normalised_pixel_distance(
        frame, scrambled
    )
    ssim_ratio = ssim_distance(frame, shifted) / ssim_distance(frame, scrambled)
    assert ssim_ratio < pixel_ratio


def test_ssim_distance_accepts_uint8_frames():
    rng = np.random.default_rng(0)
    frame = (rng.random(FRAME) * 255).astype(np.uint8)
    assert ssim_distance(frame, frame) == pytest.approx(0.0, abs=1e-9)


def test_ssim_distance_is_symmetric():
    rng = np.random.default_rng(0)
    a, b = _frame(rng), _frame(rng)
    assert ssim_distance(a, b) == pytest.approx(ssim_distance(b, a))


def test_ssim_distance_rejects_a_wrong_frame_size():
    with pytest.raises(ValueError, match="12288"):
        ssim_distance(np.zeros(100), np.zeros(100))


def test_ssim_distance_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        ssim_distance(np.zeros(FRAME), np.zeros(FRAME - 1))
