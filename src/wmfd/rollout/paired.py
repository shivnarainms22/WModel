"""Step reality and imagination side by side on identical actions.

This is what makes objective divergence labels possible: the same action
sequence is applied to both the real environment and the world model, so any
difference in resulting state is attributable to the model alone.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from wmfd.divergence.metrics import state_distance
from wmfd.protocols import EnvAdapter, WorldModel


@dataclass(frozen=True)
class PairedTrace:
    """One paired rollout.

    Satisfies the `Trace` protocol, which exposes every field except
    `divergence` and `real_states`. Detectors are typed against `Trace` so they
    cannot read the label they are meant to predict.
    """

    real_states: np.ndarray  # (T, state_dim) — ground truth, not for detectors
    imagined_states: np.ndarray  # (T, state_dim)
    latents: np.ndarray  # (T, latent_dim)
    actions: np.ndarray  # (T, action_dim)
    divergence: np.ndarray  # (T,) — the label, not for detectors
    recon_error: np.ndarray  # (T,) — encode/decode round-trip error

    def __len__(self) -> int:
        return int(self.divergence.size)


def paired_rollout(
    env: EnvAdapter,
    model: WorldModel,
    *,
    horizon: int,
    seed: int,
    model_seed: int | None = None,
    divergence_fn: Callable[[np.ndarray, np.ndarray], float] = state_distance,
) -> PairedTrace:
    """Roll env and model forward together under a shared seeded action sequence.

    The model is reset with the same `seed` as the environment, so a stochastic
    model's sampling is reproducible too. Without that, `divergence` -- and
    therefore every onset and every label derived from it -- changes between
    runs of identical inputs.

    `model_seed` separates the sampling stream from the action stream, which is
    what lets the two disagreement detectors mean different things. Holding it
    equal across an ensemble makes spread attributable to the models; varying it
    on a single model makes spread attributable to sampling, at the same cost.

    `divergence_fn` decides what "drifted" means, and it is not a free choice.
    State-vector environments use the default dimension-normalised L2. Pixel
    environments must NOT: a per-pixel difference cannot tell a globally
    brightness-shifted but structurally correct frame from a plausible-looking
    wrong one, so `ssim_distance` is passed instead. Defaulting rather than
    requiring it keeps every existing caller unchanged, but a pixel caller that
    forgets gets a label the design doc rules out.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    rng = np.random.default_rng(seed)
    obs = env.reset(seed)
    model.reset(seed if model_seed is None else model_seed)
    latent = model.encode(obs)

    real: list[np.ndarray] = []
    imagined: list[np.ndarray] = []
    latents: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    divergence: list[float] = []
    recon: list[float] = []

    for _ in range(horizon):
        action = env.sample_action(rng)
        real_state = env.step(action)
        latent = model.step(latent, action)
        imagined_state = model.decode(latent)

        # Round-trip error uses only imagined quantities, so the reconstruction
        # baseline never sees the real state it is meant to predict against.
        round_trip = float(np.linalg.norm(model.encode(imagined_state) - latent))

        real.append(real_state)
        imagined.append(imagined_state)
        latents.append(latent.copy())
        actions.append(action)
        divergence.append(divergence_fn(real_state, imagined_state))
        recon.append(round_trip)

    return PairedTrace(
        real_states=np.stack(real),
        imagined_states=np.stack(imagined),
        latents=np.stack(latents),
        actions=np.stack(actions),
        divergence=np.array(divergence),
        recon_error=np.array(recon),
    )
