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


def across_rollout_spread(trajectories: np.ndarray) -> float:
    """Mean per-step, per-dimension standard deviation across rollouts.

    `trajectories` is `(n_rollouts, horizon, dim)`. Computed per step and then
    averaged: pooling across steps lets late-rollout blowup dominate the number,
    and on a diverging world model late steps are exactly where the variance is.
    """
    if trajectories.ndim != 3:
        raise ValueError(f"expected (n_rollouts, horizon, dim), got {trajectories.shape}")
    if trajectories.shape[0] < 2:
        raise ValueError("need at least 2 rollouts to measure spread across them")
    return float(trajectories.std(axis=0).mean())


def spread_ratio(imagined: np.ndarray, real: np.ndarray) -> float:
    """How much more dispersed the model's imagination is than the real system.

    The pixel arm's primary outcome measure. On the four DMC tasks this ordered
    `reconstruction_error`'s performance exactly -- 13.047, 4.521, 1.033, 0.913
    against AUROC 0.7782, 0.6905, 0.5599, 0.4728.

    The account: `reconstruction_error` and `conformal_latent` both ask *how
    unusual is this rollout*, which can only track divergence when an unusual
    imagination is a diverged one. Once the model's spread matches the world's,
    being unusual is just being a different valid rollout, and both detectors fall
    to chance. It needs no labels and no detector, so it is a prediction rather
    than a description.
    """
    denominator = across_rollout_spread(real)
    if denominator == 0.0:
        raise ValueError(
            "real states have zero spread across rollouts, so the ratio is undefined; "
            "this usually means every rollout started from an identical state"
        )
    return across_rollout_spread(imagined) / denominator


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation between two 1-D arrays, ties averaged.

    Shared rather than reimplemented per caller: the mechanism test and the
    step-controlled correlation must agree on what a rank is, and two copies of
    tie handling drift silently.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim != 1:
        raise ValueError(f"expected 1-D arrays, got {x.shape}")
    if x.size < 2:
        raise ValueError("need at least 2 points to correlate")
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(_average_tie_ranks(x), _average_tie_ranks(y))[0, 1])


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
        per_step.append(rank_correlation(a, b))
    return float(np.mean(per_step)) if per_step else float("nan")
