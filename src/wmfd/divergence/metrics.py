"""Distance functions defining how far an imagined state has drifted from reality."""

import numpy as np


def _validate_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("empty arrays have no defined distance")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("inputs must be finite")


def state_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Dimension-normalised L2 between privileged simulator states.

    Normalising by sqrt(dim) keeps thresholds comparable across environments
    with different state dimensionalities.
    """
    _validate_pair(a, b)
    return float(np.linalg.norm(a - b) / np.sqrt(a.size))


def normalised_pixel_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute pixel difference, bounded to [0, 1].

    A placeholder for perceptual metrics, NOT a divergence label on its own.
    Pixel environments must use LPIPS/SSIM per the design doc; this exists for
    smoke tests and for the reconstruction-error trivial baseline.
    """
    _validate_pair(a, b)
    if a.min() < 0.0 or a.max() > 1.0 or b.min() < 0.0 or b.max() > 1.0:
        raise ValueError("pixel values must be in range [0, 1]")
    return float(np.abs(a - b).mean())


def ssim_distance(a: np.ndarray, b: np.ndarray, *, side: int = 64, window: int = 7) -> float:
    """`1 - SSIM` between two flattened RGB frames, in [0, 2].

    The divergence label for pixel environments. Raw per-pixel difference is not
    acceptable here and never was: a one-pixel global brightness shift and a
    scene that has structurally diverged can produce the same mean absolute
    error, so a per-pixel label would rank a cosmetically-off-but-correct
    imagination as worse than a plausible-looking wrong one.

    SSIM rather than LPIPS because LPIPS needs pretrained VGG weights -- a
    download on a cluster node and a torch dependency inside the label itself.
    SSIM is structural rather than learned, so the label stays a property of the
    two frames and of nothing else. The design doc names both as acceptable.

    Computed per channel over a sliding `window`, then averaged, which is the
    standard formulation; a single global SSIM would miss local structure
    entirely.
    """
    _validate_pair(a, b)
    from scipy.ndimage import uniform_filter

    expected = side * side * 3
    if a.size != expected:
        raise ValueError(f"expected {expected} values for a {side}x{side} RGB frame, got {a.size}")

    # Frames arrive as uint8 or as unit-interval floats; SSIM's stabilising
    # constants are defined relative to the dynamic range, so normalise first.
    def as_unit(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64)
        return x / 255.0 if x.max() > 1.0 else x

    left = as_unit(a).reshape(side, side, 3)
    right = as_unit(b).reshape(side, side, 3)

    c1, c2 = 0.01**2, 0.03**2
    scores = []
    for channel in range(3):
        x, y = left[..., channel], right[..., channel]
        mu_x = uniform_filter(x, window)
        mu_y = uniform_filter(y, window)
        xx = uniform_filter(x * x, window) - mu_x * mu_x
        yy = uniform_filter(y * y, window) - mu_y * mu_y
        xy = uniform_filter(x * y, window) - mu_x * mu_y
        numerator = (2 * mu_x * mu_y + c1) * (2 * xy + c2)
        denominator = (mu_x**2 + mu_y**2 + c1) * (xx + yy + c2)
        scores.append(np.mean(numerator / denominator))
    return float(1.0 - np.mean(scores))
