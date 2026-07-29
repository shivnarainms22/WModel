"""Disagreement detectors, and the cost-matched control that keeps them honest.

Cost scales linearly with member count, which is precisely why an ensemble must
be compared against the same budget spent another way rather than against one
sample of something cheap. The hallucination-detection literature repeatedly
found elaborate detectors matching simple ones once the comparison was run at
matched cost, and `EnsembleDisagreementDetector` is exactly the kind of method
that invites the error.

The matched control for a five-member ensemble is not five samples of a
deterministic baseline -- sampling a deterministic score five times gains
nothing. It is *one* model rolled five times under different sampling noise:
identical cost, identical architecture, identical training budget per forward
pass, differing only in whether the five rollouts come from five independently
trained models or from one. If the two score alike, ensembling bought nothing
that sampling did not.

Neither detector can work from a finished trace: both need models rolled
forward again, so they own their rollout loops and are driven by seed rather
than by a `Trace`.
"""

from collections.abc import Callable, Sequence

import numpy as np

from wmfd.protocols import EnvAdapter, WorldModel
from wmfd.rollout.paired import PairedTrace, paired_rollout


def _spread(traces: Sequence[PairedTrace]) -> np.ndarray:
    """Per-step standard deviation of imagined states across rollouts."""
    stacked = np.stack([t.imagined_states for t in traces])  # (N, T, D)
    return np.asarray(stacked.std(axis=0).mean(axis=-1), dtype=float)


class EnsembleDisagreementDetector:
    """Per-step standard deviation of imagined states across ensemble members."""

    name = "ensemble_disagreement"

    def __init__(self, members: list[WorldModel], *, env_factory: Callable[[], EnvAdapter]) -> None:
        if len(members) < 2:
            raise ValueError(f"ensemble needs at least 2 members, got {len(members)}")
        self.members = members
        self.env_factory = env_factory

    @property
    def relative_cost(self) -> float:
        return float(len(self.members))

    def score_from_seed(self, *, seed: int, horizon: int) -> np.ndarray:
        """Disagreement across members on an identical action sequence and noise.

        Every member gets a fresh environment seeded identically, so the actions
        are shared, and the same `model_seed`, so the sampling noise is shared
        too. Both are required for the spread to be attributable to the models:
        with the noise left free, five copies of one identical model scored
        0.0897 where the truth is zero.
        """
        traces = [
            paired_rollout(self.env_factory(), m, horizon=horizon, seed=seed, model_seed=seed)
            for m in self.members
        ]
        return _spread(traces)


class SampledDisagreementDetector:
    """Spread across repeated stochastic rollouts of a *single* model.

    The cost-matched control for an ensemble of the same size. Same actions,
    same model, different sampling noise -- so this measures what the ensemble
    would report if its members were indistinguishable, and the gap between the
    two is whatever ensembling actually contributes.
    """

    name = "sampled_disagreement"

    def __init__(
        self,
        model: WorldModel,
        *,
        n_samples: int,
        env_factory: Callable[[], EnvAdapter],
    ) -> None:
        if n_samples < 2:
            raise ValueError(f"sampling needs at least 2 rollouts, got {n_samples}")
        self.model = model
        self.n_samples = n_samples
        self.env_factory = env_factory

    @property
    def relative_cost(self) -> float:
        return float(self.n_samples)

    def score_from_seed(self, *, seed: int, horizon: int) -> np.ndarray:
        """Spread across `n_samples` rollouts differing only in sampling noise.

        Offsetting the model seed by the sample index keeps every rollout of
        every evaluation seed on its own noise stream, so no two cells of the
        sweep accidentally share one.
        """
        traces = [
            paired_rollout(
                self.env_factory(),
                self.model,
                horizon=horizon,
                seed=seed,
                model_seed=seed * self.n_samples + i,
            )
            for i in range(self.n_samples)
        ]
        return _spread(traces)
