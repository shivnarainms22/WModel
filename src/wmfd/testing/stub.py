"""Deterministic stubs whose divergence behaviour is known in advance.

These are the primary test instrument. A stub that tracks reality exactly and
then drifts at a chosen step lets every downstream metric be checked against a
ground truth we chose ourselves.

Two independent error sources are modelled, because real world models have both:
  - `drift_rate` from `drift_start`: dynamics error that compounds over time.
  - `recon_scale`: decoder lossiness that grows with latent magnitude.
"""

import numpy as np


class StubEnv:
    """A trivially predictable environment: state advances by the action."""

    def __init__(self, dim: int = 3) -> None:
        self.dim = dim
        self._state = np.zeros(dim)
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> np.ndarray:
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(self.dim)
        return self._state.copy()

    def step(self, action: np.ndarray) -> np.ndarray:
        self._state = self._state + action
        return self._state.copy()

    def privileged_state(self) -> np.ndarray:
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(size=self.dim)


class StubWorldModel:
    """Tracks the environment exactly, then drifts from `drift_start` onward.

    Args:
        dim: state and latent dimensionality.
        drift_start: step at which dynamics drift begins; None means never.
        drift_rate: constant added per dimension per step once drifting.
        recon_scale: decoder lossiness; 0.0 means decoding is exact.
    """

    def __init__(
        self,
        dim: int = 3,
        drift_start: int | None = None,
        drift_rate: float = 0.0,
        recon_scale: float = 0.0,
    ) -> None:
        self.dim = dim
        self.latent_dim = dim
        self.drift_start = drift_start
        self.drift_rate = drift_rate
        self.recon_scale = recon_scale
        self._t = 0

    def reset(self, seed: int | None = None) -> None:
        """`seed` is accepted and ignored: this model samples nothing."""
        self._t = 0

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return obs.copy()

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        nxt = latent + action
        if self.drift_start is not None and self._t >= self.drift_start:
            elapsed = self._t - self.drift_start + 1
            nxt = nxt + self.drift_rate * elapsed
        self._t += 1
        return np.asarray(nxt, dtype=float)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        """Deterministically lossy when `recon_scale > 0`.

        Distortion grows with latent magnitude, mimicking a real decoder whose
        reconstruction degrades as latents drift out of the training
        distribution. This is what makes the reconstruction-error baseline a
        non-trivial signal; at `recon_scale == 0` decoding is exact.
        """
        if self.recon_scale == 0.0:
            return latent.copy()
        magnitude = float(np.linalg.norm(latent))
        distorted = latent + self.recon_scale * magnitude / np.sqrt(latent.size)
        return np.asarray(distorted, dtype=float)


class LinearStubWorldModel:
    """Stub for environments where action and state dimensionality differ.

    `StubWorldModel` assumes `action_dim == state_dim`, which holds for the
    synthetic `StubEnv` but not for real environments — DMC walker has an
    18-dimensional state and a 6-dimensional action. This variant projects the
    action through a fixed, seed-derived matrix so it composes with any
    environment while staying fully deterministic.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        drift_start: int | None = None,
        drift_rate: float = 0.0,
        seed: int = 0,
    ) -> None:
        if state_dim < 1 or action_dim < 1:
            raise ValueError(
                f"dimensions must be >= 1, got state_dim={state_dim}, action_dim={action_dim}"
            )
        self.latent_dim = state_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.drift_start = drift_start
        self.drift_rate = drift_rate
        self._projection = np.random.default_rng(seed).normal(
            scale=1.0 / np.sqrt(action_dim), size=(state_dim, action_dim)
        )
        self._t = 0

    def reset(self, seed: int | None = None) -> None:
        """`seed` is accepted and ignored: this model samples nothing."""
        self._t = 0

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return obs.copy()

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray:
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action shape mismatch: expected {(self.action_dim,)}, got {action.shape}"
            )
        nxt = latent + self._projection @ action
        if self.drift_start is not None and self._t >= self.drift_start:
            elapsed = self._t - self.drift_start + 1
            nxt = nxt + self.drift_rate * elapsed
        self._t += 1
        return np.asarray(nxt, dtype=float)

    def decode(self, latent: np.ndarray) -> np.ndarray:
        return latent.copy()
