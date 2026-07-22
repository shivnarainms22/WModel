"""Trajectory collection under a random policy.

Phase 1 trains world models on random-policy data. That is deliberate: the
question is whether detectors can spot a diverging rollout, not whether an agent
performs well, and random data covers the state space more evenly than a policy
converging onto a narrow band of it.
"""

from collections.abc import Callable

import numpy as np

from wmfd.data.replay import ReplayBuffer, Trajectory
from wmfd.protocols import EnvAdapter


def collect_trajectories(
    env_factory: Callable[[], EnvAdapter],
    *,
    n_trajectories: int,
    horizon: int,
    seed: int,
) -> ReplayBuffer:
    """Roll a random policy and store the resulting transitions.

    A fresh environment is built per trajectory and each gets its own derived
    seed, so trajectories differ from one another while the whole collection
    stays reproducible from `seed` alone.
    """
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be >= 1, got {n_trajectories}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    buffer = ReplayBuffer(capacity=n_trajectories)

    for index in range(n_trajectories):
        trajectory_seed = seed + index
        env = env_factory()
        state = env.reset(trajectory_seed)
        rng = np.random.default_rng(trajectory_seed)

        observations, actions, next_observations = [], [], []
        for _ in range(horizon):
            action = env.sample_action(rng)
            next_state = env.step(action)

            observations.append(state)
            actions.append(action)
            next_observations.append(next_state)
            state = next_state

        buffer.add(
            Trajectory(
                observations=np.stack(observations),
                actions=np.stack(actions),
                next_observations=np.stack(next_observations),
            )
        )

    return buffer
