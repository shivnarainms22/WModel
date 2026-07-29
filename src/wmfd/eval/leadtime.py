"""Does the detector fire *before* the rollout visibly breaks?

Steps at or after onset are excluded from evaluation throughout. A detector that
fires once frames are already broken has no operational value, and scoring it on
those steps inflates every number.

**Time is controlled for by stratification, and this is not optional.** The
evaluable window is built by truncating each diverging rollout at its onset
while surviving rollouts contribute their full length. That makes the negative
pool skew later in time than the positive pool, so a naive pooled AUROC scores
any time-increasing signal below chance regardless of its merit. Measured on
cartpole/swingup, the pure-clock `step_index` baseline came back at 0.3901 where
it must be 0.5, and it dragged every other time-increasing detector with it.

Scores are therefore only ever compared against other scores *at the same
timestep*, and the per-stratum comparisons are pooled by their pair counts. A
detector reading nothing but the clock is constant within a stratum, so every
comparison ties and the result is exactly 0.5 by construction.

The consequence is that a single rollout has no AUROC: one sample per timestep
leaves nothing to compare it against. That is a true statement about the data,
not a limitation of the estimator.
"""

from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class StratifiedAUROC:
    """A time-controlled AUROC together with the sample size behind it.

    `n_pairs` is the cell's real statistical weight: the number of
    positive-negative comparisons that were actually made. It is far smaller
    than the raw step count, and a sweep that reports only AUROC hides how few
    comparisons the extreme thresholds rest on.
    """

    auroc: float
    n_pairs: int
    n_positive: int
    n_negative: int
    n_strata: int


def stratified_leadtime_auroc(
    scores: Sequence[np.ndarray], onsets: Sequence[int | None], *, k: int
) -> StratifiedAUROC:
    """Time-stratified AUROC at lead time `k`, pooled across rollouts.

    Within each timestep the positives are ranked against the negatives present
    at that same timestep; the per-stratum statistics are then combined weighted
    by how many comparisons each contributed. Ties count half, so a score that
    is constant within a stratum contributes exactly chance.

    Returns NaN when no timestep holds both a positive and a negative — the
    metric is genuinely undefined and must be reported as such rather than
    defaulted to chance.
    """
    if len(scores) != len(onsets):
        raise ValueError(f"length mismatch: {len(scores)} scores vs {len(onsets)} onsets")

    steps: list[np.ndarray] = []
    pooled_scores: list[np.ndarray] = []
    pooled_labels: list[np.ndarray] = []

    for s, o in zip(scores, onsets, strict=True):
        y = label_at_lead_time(onset=o, n_steps=int(s.size), k=k)
        if y.size == 0:
            continue
        steps.append(np.arange(y.size))
        pooled_scores.append(s[: y.size])
        pooled_labels.append(y)

    if not pooled_labels:
        return StratifiedAUROC(float("nan"), 0, 0, 0, 0)

    all_t = np.concatenate(steps)
    all_s = np.concatenate(pooled_scores)
    all_y = np.concatenate(pooled_labels)

    weighted_sum = 0.0
    total_pairs = 0
    n_positive = 0
    n_negative = 0
    n_strata = 0

    for t in np.unique(all_t):
        in_stratum = all_t == t
        y_t = all_y[in_stratum]
        n_pos = int(y_t.sum())
        n_neg = int(y_t.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue  # nothing to compare against at this timestep

        # roc_auc_score is the Mann-Whitney statistic normalised by the pair
        # count, and it already credits ties at one half.
        auroc_t = float(roc_auc_score(y_t, all_s[in_stratum]))
        pairs = n_pos * n_neg

        weighted_sum += auroc_t * pairs
        total_pairs += pairs
        n_positive += n_pos
        n_negative += n_neg
        n_strata += 1

    if total_pairs == 0:
        return StratifiedAUROC(float("nan"), 0, 0, 0, 0)

    return StratifiedAUROC(
        auroc=weighted_sum / total_pairs,
        n_pairs=total_pairs,
        n_positive=n_positive,
        n_negative=n_negative,
        n_strata=n_strata,
    )


def leadtime_auroc(scores: Sequence[np.ndarray], onsets: Sequence[int | None], *, k: int) -> float:
    """Time-controlled AUROC at lead time `k`. See `stratified_leadtime_auroc`."""
    return stratified_leadtime_auroc(scores, onsets, k=k).auroc


def auroc_ci_low(auroc: float, *, n_positive: int, n_negative: int, z: float = 1.96) -> float:
    """Lower confidence bound on an AUROC, by the Hanley-McNeil variance.

    The sweep reports roughly forty cells per task and the gate takes the best
    of them, so the headline number is a maximum over noisy estimates and lands
    preferentially on whichever cell has the fewest positives. On cartpole/balance
    the reported 0.6171 came from a cell holding 75 positives out of 49493 steps.
    Gating on this bound instead of the point estimate makes a small cell pay for
    its own uncertainty.

    Hanley-McNeil assumes an unstratified sample, which understates the
    precision of a stratified estimate. That makes the bound conservative, which
    is the direction a screening criterion should err. It is not offered as an
    inferential interval, and it carries no multiplicity correction for the
    number of cells searched.
    """
    if n_positive <= 0 or n_negative <= 0 or not np.isfinite(auroc):
        return float("nan")

    q1 = auroc / (2.0 - auroc)
    q2 = 2.0 * auroc**2 / (1.0 + auroc)
    variance = (
        auroc * (1.0 - auroc)
        + (n_positive - 1) * (q1 - auroc**2)
        + (n_negative - 1) * (q2 - auroc**2)
    ) / (n_positive * n_negative)
    # Clamped because an AUROC lives in [0, 1]; the normal approximation does
    # not know that and runs off the end on the thinnest cells.
    return float(np.clip(auroc - z * np.sqrt(max(variance, 0.0)), 0.0, 1.0))
