"""Labelling the timestep at which an imagined rollout became invalid.

`tau` is never defaulted. The design doc identifies threshold choice as the
principal methodological risk, so every caller must state the threshold it used
and results must be reported across a sweep.
"""

from collections.abc import Sequence

import numpy as np


def find_onset(divergence: np.ndarray, *, tau: float, persistence: int = 1) -> int | None:
    """First timestep where divergence exceeds `tau` for `persistence` steps.

    The comparison is strictly greater-than, so a value sitting exactly at the
    threshold does not trigger onset.

    Args:
        divergence: per-timestep divergence, shape (T,).
        tau: threshold above which the rollout counts as diverged.
        persistence: consecutive steps required, to reject transient spikes.

    Returns:
        Index of onset, or None if the rollout never sustainably diverged.
    """
    if divergence.size == 0:
        raise ValueError("cannot find onset in an empty series")
    if persistence < 1:
        raise ValueError(f"persistence must be >= 1, got {persistence}")
    if not np.all(np.isfinite(divergence)):
        raise ValueError("divergence series must be finite")

    exceeded = divergence > tau
    n = int(exceeded.size)
    for t in range(n - persistence + 1):
        if bool(np.all(exceeded[t : t + persistence])):
            return t
    return None


def onset_sweep(
    divergence: np.ndarray, *, taus: Sequence[float], persistence: int = 1
) -> dict[float, int | None]:
    """Onset for each threshold. The reporting primitive for sensitivity analysis."""
    return {tau: find_onset(divergence, tau=tau, persistence=persistence) for tau in taus}
