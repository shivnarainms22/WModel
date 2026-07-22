"""Ensemble disagreement — the standard epistemic-uncertainty detector.

Cost scales linearly with member count, which is precisely why it must be
compared against N samples of a cheap baseline rather than one.

Unlike the trivial detectors this cannot work from a single finished trace: it
needs to roll every member forward on the same action sequence, so it owns its
own rollout loop and is driven by seed rather than by a `Trace`.
"""

from collections.abc import Callable

import numpy as np

from wmfd.protocols import EnvAdapter, WorldModel
from wmfd.rollout.paired import paired_rollout


class EnsembleDisagreementDetector:
    """Per-step standard deviation of imagined states across ensemble members."""

    name = "ensemble_disagreement"

    def __init__(
        self, members: list[WorldModel], *, env_factory: Callable[[], EnvAdapter]
    ) -> None:
        if len(members) < 2:
            raise ValueError(f"ensemble needs at least 2 members, got {len(members)}")
        self.members = members
        self.env_factory = env_factory

    @property
    def relative_cost(self) -> float:
        return float(len(self.members))

    def score_from_seed(self, *, seed: int, horizon: int) -> np.ndarray:
        """Disagreement across members rolled on an identical seeded action sequence.

        Each member gets a fresh environment seeded identically, so the action
        sequence is shared and any spread across members is attributable to the
        models rather than to differing inputs.
        """
        traces = [
            paired_rollout(self.env_factory(), m, horizon=horizon, seed=seed)
            for m in self.members
        ]
        stacked = np.stack([t.imagined_states for t in traces])  # (M, T, D)
        return np.asarray(stacked.std(axis=0).mean(axis=-1), dtype=float)
