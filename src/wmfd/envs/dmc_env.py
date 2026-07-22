"""DeepMind Control Suite adapter. Cluster-only.

`dm_control` cannot be installed on the Windows dev laptop, so this module is
imported lazily and its tests carry `@pytest.mark.dmc`. It exists because
comparability with Hansen & Wang requires the real DMC tasks; `mujoco_env.py`
covers the same contract locally.

Privileged state is `concat(qpos, qvel)` from the underlying physics, matching
`MujocoEnvAdapter` exactly so the two are interchangeable above the protocol.
"""

from typing import Any

import numpy as np


class DMCEnvAdapter:
    """Deterministic DMC environment exposing full physics state.

    Args:
        domain: DMC domain, e.g. "cartpole".
        task: DMC task, e.g. "swingup".
        n_substeps: retained for interface symmetry with `MujocoEnvAdapter`.
            DMC already applies its own control/physics rate split internally,
            so values above 1 repeat the control step.
    """

    def __init__(self, domain: str, task: str, n_substeps: int = 1) -> None:
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")

        from dm_control import suite

        if (domain, task) not in suite.ALL_TASKS:
            raise ValueError(f"unknown DMC task: {domain}/{task}")

        self.domain = domain
        self.task = task
        self._n_substeps = n_substeps
        self._suite = suite
        self._env: Any | None = None

        # Load once up front so action/state dimensions are known before reset.
        probe = suite.load(domain, task, task_kwargs={"random": 0})
        spec = probe.action_spec()
        self.action_dim = int(np.prod(spec.shape))
        self.action_low = np.broadcast_to(spec.minimum, (self.action_dim,)).astype(float)
        self.action_high = np.broadcast_to(spec.maximum, (self.action_dim,)).astype(float)
        self.state_dim = int(probe.physics.data.qpos.size + probe.physics.data.qvel.size)

    @property
    def physics(self) -> Any:
        """Underlying dm_control physics. Raises if the env has not been reset."""
        return self._require_env().physics

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("environment must be reset before use")
        return self._env

    def reset(self, seed: int) -> np.ndarray:
        """Rebuild the environment under `seed` and return its initial state.

        A fresh `suite.load` per reset is what makes replay reproducible: DMC
        seeds its task-level randomness at construction, so reusing an instance
        would carry state across episodes.
        """
        self._env = self._suite.load(
            self.domain, self.task, task_kwargs={"random": seed}
        )
        self._env.reset()
        return self.privileged_state()

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply `action`, clipped to the action spec, and return the new state."""
        env = self._require_env()
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action shape mismatch: expected {(self.action_dim,)}, got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("action must be finite")

        clipped = np.clip(action, self.action_low, self.action_high)
        for _ in range(self._n_substeps):
            env.step(clipped)
        return self.privileged_state()

    def privileged_state(self) -> np.ndarray:
        """Full physics state as `concat(qpos, qvel)`. Always a fresh copy."""
        data = self._require_env().physics.data
        state = np.concatenate([data.qpos, data.qvel])
        return np.asarray(state, dtype=float)

    def sample_action(self, rng: np.random.Generator) -> np.ndarray:
        """Uniform over the action spec, drawn only from the supplied `rng`."""
        drawn = rng.uniform(self.action_low, self.action_high)
        return np.asarray(drawn, dtype=float)
