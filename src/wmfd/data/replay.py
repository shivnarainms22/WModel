"""Trajectory storage and subsequence sampling for world-model training.

The load-bearing guarantee here is that a sampled subsequence never straddles
two trajectories. A sequence spanning an episode boundary teaches the model a
transition that never happened, which corrupts dynamics learning in a way that
shows up only as mysteriously poor rollouts much later.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """One episode of `(obs, action, next_obs)` transitions."""

    observations: np.ndarray  # (T, state_dim)
    actions: np.ndarray  # (T, action_dim)
    next_observations: np.ndarray  # (T, state_dim)

    def __post_init__(self) -> None:
        lengths = {
            self.observations.shape[0],
            self.actions.shape[0],
            self.next_observations.shape[0],
        }
        if len(lengths) != 1:
            raise ValueError(f"component length mismatch: {sorted(lengths)}")
        if self.observations.shape[0] == 0:
            raise ValueError("cannot store an empty trajectory")

    def __len__(self) -> int:
        return int(self.observations.shape[0])


@dataclass(frozen=True)
class Batch:
    """A batch of fixed-length subsequences, shaped (B, L, dim)."""

    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray


class ReplayBuffer:
    """FIFO trajectory buffer with seeded subsequence sampling."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self._trajectories: deque[Trajectory] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._trajectories)

    @property
    def trajectories(self) -> tuple[Trajectory, ...]:
        return tuple(self._trajectories)

    @property
    def total_transitions(self) -> int:
        return sum(len(t) for t in self._trajectories)

    def add(self, trajectory: Trajectory) -> None:
        """Append a trajectory, evicting the oldest once at capacity."""
        self._trajectories.append(trajectory)

    def sample(self, *, batch_size: int, seq_len: int, seed: int) -> Batch:
        """Draw `batch_size` subsequences of length `seq_len`.

        Trajectories shorter than `seq_len` are skipped rather than padded or
        truncated — a short sequence is not a valid training example, and
        silently producing one hides the real problem.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if not self._trajectories:
            raise ValueError("cannot sample from an empty buffer")

        eligible = [t for t in self._trajectories if len(t) >= seq_len]
        if not eligible:
            longest = max(len(t) for t in self._trajectories)
            raise ValueError(
                f"seq_len {seq_len} exceeds every stored trajectory "
                f"(longest is {longest})"
            )

        rng = np.random.default_rng(seed)
        obs, acts, next_obs = [], [], []
        for _ in range(batch_size):
            traj = eligible[int(rng.integers(len(eligible)))]
            start = int(rng.integers(len(traj) - seq_len + 1))
            stop = start + seq_len
            obs.append(traj.observations[start:stop])
            acts.append(traj.actions[start:stop])
            next_obs.append(traj.next_observations[start:stop])

        return Batch(
            observations=np.stack(obs),
            actions=np.stack(acts),
            next_observations=np.stack(next_obs),
        )
