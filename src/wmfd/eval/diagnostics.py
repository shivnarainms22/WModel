"""Statistics for explaining *why* a detector succeeds or fails on a task.

Separate from the sweep: these do not score detectors, they interrogate the
relationship between a signal and the divergence label directly.

Everything here is computed **within step index and then averaged**. Pooling
across steps confounds every correlation with time, since both divergence and
most detector signals grow with the step -- the same confound that made
`step_index` read 0.3901 through an entire production sweep.
"""

import numpy as np


def _average_tie_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks of `x`, ties averaged, so Spearman is Pearson on these."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(x.size, dtype=float)
    ranks[order] = np.arange(x.size, dtype=float)

    # Average the ranks within each group of equal values; without this, ties
    # take arbitrary order-dependent ranks and the correlation stops being
    # reproducible under permutation of the input.
    unique, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if unique.size != x.size:
        sums = np.zeros(unique.size, dtype=float)
        np.add.at(sums, inverse, ranks)
        ranks = (sums / counts)[inverse]
    return ranks


def step_controlled_spearman(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mean across steps of the across-rollout rank correlation at that step.

    Both arrays are `(n_rollouts, horizon)`. Holding the step fixed removes time,
    so what remains is whether the signal orders *rollouts* the way divergence
    does. A signal that is purely a function of the step is constant within every
    step and therefore contributes nothing — it returns NaN rather than a
    spurious correlation.
    """
    if scores.shape != labels.shape:
        raise ValueError(f"shape mismatch: {scores.shape} vs {labels.shape}")
    if scores.ndim != 2:
        raise ValueError(f"expected (n_rollouts, horizon), got {scores.shape}")
    if scores.shape[0] < 2:
        raise ValueError("need at least 2 rollouts to correlate across them")

    per_step: list[float] = []
    for t in range(scores.shape[1]):
        a, b = scores[:, t], labels[:, t]
        # A constant column has no ordering, so it is skipped rather than counted
        # as zero — counting it would dilute the average toward zero by exactly
        # the fraction of degenerate steps.
        if np.std(a) == 0.0 or np.std(b) == 0.0:
            continue
        per_step.append(float(np.corrcoef(_average_tie_ranks(a), _average_tie_ranks(b))[0, 1]))
    return float(np.mean(per_step)) if per_step else float("nan")
