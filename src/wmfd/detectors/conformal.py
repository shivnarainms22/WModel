"""Conformal calibration over imagined latents — a second sophisticated detector.

Motivation, from the spec: eight world-model failure-detection methods appeared
in roughly six months and none was compared against another. Phase 1's negative
result — that trivial baselines match sophisticated detectors at matched cost —
so far rests on ensemble disagreement alone. Generalising over "sophisticated
detectors" from a sample of one overclaims, so this is a genuine second attempt,
from a different family: the conformal / calibrated-latent line (Foresight,
arXiv 2606.23085).

**How it differs from `latent_drift`.** That baseline measures how far the latent
has moved from where this rollout started — a within-rollout quantity, with no
notion of whether that much movement is normal. This asks a distributional
question: at this step, how extreme is this latent *relative to other rollouts at
the same step*, expressed as a conformal p-value. Calibrating per step is also
what keeps the clock out of it; an uncalibrated version would rediscover
`step_index`.

**It is cheap.** It reads latents already on disk and rolls no models, so its
inference cost sits in the same tier as the trivial baselines. That makes it the
fairest available test of the Phase 1 claim: unlike the ensemble, it does not have
to overcome a cost handicap to win. Its price is operational instead — it needs a
calibration set of rollouts, which the trivial detectors do not.

**Leave-one-out.** A calibration rollout is never compared against itself. With
self-inclusion every p-value drifts toward the middle and the most extreme
rollout of n reads 2/(n+1) rather than 1/n.
"""

from collections.abc import Sequence

import numpy as np

from wmfd.protocols import Trace


class ConformalLatentDetector:
    """Conformal p-value of a latent against other rollouts at the same step."""

    name = "conformal_latent"
    #: Reads stored latents; no extra model rollouts, hence the baseline tier.
    relative_cost = 0.01

    def __init__(self, calibration: Sequence[Trace]) -> None:
        if len(calibration) < 2:
            raise ValueError(
                f"conformal calibration needs at least 2 rollouts, got {len(calibration)}"
            )

        horizons = {len(trace) for trace in calibration}
        if len(horizons) != 1:
            raise ValueError(
                f"all calibration rollouts must share the same horizon, got {horizons}"
            )

        dims = {np.asarray(trace.latents).shape[-1] for trace in calibration}
        if len(dims) != 1:
            raise ValueError(f"all calibration rollouts must share a latent dimension, got {dims}")

        # Held deliberately, as in PrecomputedDetector: identity keys stay valid
        # only while the traces they refer to are alive.
        self._calibration = tuple(calibration)

        latents = np.stack([np.asarray(t.latents, dtype=float) for t in calibration])  # (n,T,D)
        n = latents.shape[0]

        # Leave-one-out mean and standard deviation per step, per dimension,
        # computed from running totals so each rollout is excluded from its own
        # reference distribution.
        total = latents.sum(axis=0)
        total_sq = np.square(latents).sum(axis=0)
        loo_mean = (total - latents) / (n - 1)
        loo_var = (total_sq - np.square(latents)) / (n - 1) - np.square(loo_mean)
        loo_std = np.sqrt(np.maximum(loo_var, 0.0))

        self._nonconformity = _standardised_deviation(latents, loo_mean, loo_std)  # (n,T)

        # Full-sample reference, for traces that were not part of calibration.
        self._mean = latents.mean(axis=0)
        self._std = latents.std(axis=0)

        self._by_identity = {
            id(trace): self._conformal_score(index) for index, trace in enumerate(calibration)
        }

    def _conformal_score(self, index: int) -> np.ndarray:
        """1 - p for calibration member `index`, excluding itself from the count."""
        others = np.delete(self._nonconformity, index, axis=0)  # (n-1, T)
        mine = self._nonconformity[index]  # (T,)
        at_least_as_extreme = (others >= mine).sum(axis=0)
        n = self._nonconformity.shape[0]
        p_value = (1.0 + at_least_as_extreme) / n
        return np.asarray(1.0 - p_value, dtype=float)

    def score(self, trace: Trace) -> np.ndarray:
        cached = self._by_identity.get(id(trace))
        if cached is not None:
            return cached

        # An unseen rollout is a genuinely new point: the whole calibration set
        # is available to it, and it enters the rank count as one more sample.
        latents = np.asarray(trace.latents, dtype=float)
        if latents.shape != self._mean.shape:
            raise ValueError(
                f"trace latents {latents.shape} do not match calibration {self._mean.shape}"
            )
        mine = _standardised_deviation(latents[None], self._mean[None], self._std[None])[0]
        at_least_as_extreme = (self._nonconformity >= mine).sum(axis=0)
        n = self._nonconformity.shape[0]
        p_value = (1.0 + at_least_as_extreme) / (n + 1)
        return np.asarray(1.0 - p_value, dtype=float)


def _standardised_deviation(latents: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Mean absolute z-score across latent dimensions, per rollout per step.

    Dimensions that never vary carry no information, so they contribute zero
    rather than a divide-by-zero. Averaging over dimensions rather than summing
    keeps the measure comparable across latent sizes.
    """
    varies = std > 0.0
    deviation = np.zeros_like(latents)
    np.divide(np.abs(latents - mean), std, out=deviation, where=varies)
    return np.asarray(deviation.mean(axis=-1), dtype=float)
