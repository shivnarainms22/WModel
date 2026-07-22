"""Does the detector fire *before* the rollout visibly breaks?

Steps at or after onset are excluded from evaluation throughout. A detector that
fires once frames are already broken has no operational value, and scoring it on
those steps inflates every number.
"""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def label_at_lead_time(*, onset: int | None, n_steps: int, k: int) -> np.ndarray:
    """Binary labels for "will diverge within k steps", over evaluable steps only.

    Returns an array of length `min(onset, n_steps)`, or `n_steps` when the
    rollout never diverged.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")

    if onset is None:
        return np.zeros(n_steps, dtype=int)
    if onset <= 0:
        return np.zeros(0, dtype=int)

    horizon = min(onset, n_steps)
    t = np.arange(horizon)
    return ((onset - t) <= k).astype(int)


def leadtime_auroc(
    scores: Sequence[np.ndarray], onsets: Sequence[int | None], *, k: int
) -> float:
    """Pooled AUROC across rollouts at lead time `k`.

    Returns NaN when labels are single-class — the metric is genuinely undefined
    and must be reported as such rather than defaulted to chance.
    """
    if len(scores) != len(onsets):
        raise ValueError(f"length mismatch: {len(scores)} scores vs {len(onsets)} onsets")

    pooled_scores: list[np.ndarray] = []
    pooled_labels: list[np.ndarray] = []

    for s, o in zip(scores, onsets, strict=True):
        y = label_at_lead_time(onset=o, n_steps=int(s.size), k=k)
        if y.size == 0:
            continue
        pooled_scores.append(s[: y.size])
        pooled_labels.append(y)

    if not pooled_labels:
        return float("nan")

    all_y = np.concatenate(pooled_labels)
    all_s = np.concatenate(pooled_scores)
    if all_y.min() == all_y.max():
        return float("nan")

    return float(roc_auc_score(all_y, all_s))
