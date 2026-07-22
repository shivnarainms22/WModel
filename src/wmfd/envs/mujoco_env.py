"""Raw-MuJoCo environment adapter.

This exists because `dm_control` cannot be installed on the Windows dev laptop
(its `labmaze` dependency needs a C toolchain), while `mujoco` itself installs
and replays deterministically. Everything above the `EnvAdapter` protocol can
therefore be developed and tested locally, with the real DMC tasks exercised on
the cluster through `dmc_env.py`.

Privileged state is the full physics state, `concat(qpos, qvel)` — precisely the
clean divergence label the design doc calls for.
"""

import mujoco
import numpy as np

PENDULUM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body>
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.05 0.3"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class MujocoEnvAdapter:
    """Deterministic MuJoCo environment exposing full physics state.

    Args:
        xml: MuJoCo model XML. Actuators must declare an explicit `ctrlrange`;
            without one the control range is degenerate and action sampling
            would collapse to zero.
        n_substeps: physics steps per control step, mirroring DMC's split
            between control rate and integration rate.
    """

    def __init__(self, xml: str, n_substeps: int = 2) -> None:
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
        self._model = mujoco.MjModel.from_xml_string(xml)
        self._n_substeps = n_substeps
        self._data: mujoco.MjData | None = None

        ctrlrange = self._model.actuator_ctrlrange.copy()
        self.action_low = ctrlrange[:, 0].astype(float)
        self.action_high = ctrlrange[:, 1].astype(float)
        self.action_dim = int(self._model.nu)
        self.state_dim = int(self._model.nq + self._model.nv)

    def _require_data(self) -> mujoco.MjData:
        if self._data is None:
            raise RuntimeError("environment must be reset before use")
        return self._data

    def reset(self, seed: int) -> np.ndarray:
        """Return the environment to its initial physics state.

        `seed` is accepted for protocol conformance and reproducibility
        bookkeeping. This model has deterministic initial conditions, so the
        seed does not perturb the starting state; action sampling is seeded
        separately through the caller's generator.
        """
        self._data = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, self._data)
        return self.privileged_state()

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply `action` for `n_substeps` physics steps, return the new state."""
        data = self._require_data()
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action shape mismatch: expected {(self.action_dim,)}, got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("action must be finite")

        data.ctrl[:] = np.clip(action, self.action_low, self.action_high)
        for _ in range(self._n_substeps):
            mujoco.mj_step(self._model, data)
        return self.privileged_state()

    def privileged_state(self) -> np.ndarray:
        """Full physics state as `concat(qpos, qvel)`. Always a fresh copy."""
        data = self._require_data()
        state = np.concatenate([data.qpos, data.qvel])
        return np.asarray(state, dtype=float)

    def sample_action(self, rng: np.random.Generator) -> np.ndarray:
        """Uniform over the actuator range, drawn only from the supplied `rng`."""
        drawn = rng.uniform(self.action_low, self.action_high)
        return np.asarray(drawn, dtype=float)
