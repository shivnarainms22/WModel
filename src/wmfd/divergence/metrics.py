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
