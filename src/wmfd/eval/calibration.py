"""Calibration of detector scores interpreted as probabilities."""

import numpy as np


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10
) -> float:
    """Sample-weighted mean gap between confidence and accuracy across bins.

    Empty bins are skipped rather than contributing zero error, which would
    otherwise bias ECE downward whenever scores concentrate in a few bins.
    """
    if probs.size == 0:
        raise ValueError("cannot compute ECE on empty input")
    if probs.shape != labels.shape:
        raise ValueError(f"length mismatch: {probs.shape} vs {labels.shape}")
    if probs.min() < 0.0 or probs.max() > 1.0:
        raise ValueError("probabilities must be in range [0, 1]")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        gap = abs(float(probs[in_bin].mean()) - float(labels[in_bin].mean()))
        total += gap * count / probs.size
    return total
