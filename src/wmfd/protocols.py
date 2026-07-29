"""Boundaries between the harness and the things it measures.

`Trace` deliberately omits the `divergence` field that `PairedTrace` carries.
Detectors are typed against `Trace`, so reading the label they are supposed to
predict becomes a type error rather than a convention someone has to remember.
"""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class WorldModel(Protocol):
    """A model that can be rolled forward in latent space and decoded to pixels."""

    latent_dim: int

    def reset(self, seed: int | None = None) -> None:
        """Return to a fresh rollout state, pinning any sampling to `seed`.

        Required rather than optional. A stochastic model that draws from the
        global RNG makes divergence labels irreproducible and makes ensemble
        spread measure sampling noise instead of model disagreement -- and the
        deterministic stubs cannot catch either, because they sample nothing.
        Declaring it here makes the omission a type error.
        """
        ...

    def encode(self, obs: np.ndarray) -> np.ndarray: ...

    def step(self, latent: np.ndarray, action: np.ndarray) -> np.ndarray: ...

    def decode(self, latent: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class EnvAdapter(Protocol):
    """A deterministic, resettable environment exposing privileged state."""

    def reset(self, seed: int) -> np.ndarray: ...

    def step(self, action: np.ndarray) -> np.ndarray: ...

    def privileged_state(self) -> np.ndarray: ...

    def sample_action(self, rng: np.random.Generator) -> np.ndarray: ...


@runtime_checkable
class Trace(Protocol):
    """The subset of a rollout a detector is permitted to see.

    Everything here is derivable from the model's own imagination. The real
    environment's states and the divergence label are absent by construction.
    """

    imagined_states: np.ndarray  # (T, state_dim)
    latents: np.ndarray  # (T, latent_dim)
    actions: np.ndarray  # (T, action_dim)
    recon_error: np.ndarray  # (T,)

    def __len__(self) -> int: ...


@runtime_checkable
class Detector(Protocol):
    """Produces a per-timestep score; higher means more likely to diverge soon."""

    name: str
    relative_cost: float  # multiples of one world-model forward pass

    def score(self, trace: Trace) -> np.ndarray: ...
