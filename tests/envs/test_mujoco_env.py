import numpy as np
import pytest

from wmfd.envs.mujoco_env import PENDULUM_XML, MujocoEnvAdapter
from wmfd.protocols import EnvAdapter


def test_satisfies_env_adapter_protocol():
    assert isinstance(MujocoEnvAdapter(PENDULUM_XML), EnvAdapter)


def test_reset_returns_zero_state():
    env = MujocoEnvAdapter(PENDULUM_XML)
    obs = env.reset(seed=0)
    assert np.allclose(obs, 0.0)


def test_privileged_state_is_qpos_and_qvel():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    assert env.privileged_state().size == env.state_dim


def test_stepping_changes_state():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    before = env.privileged_state()
    env.step(np.array([0.5]))
    assert not np.allclose(before, env.privileged_state())


def test_step_returns_the_new_state():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    returned = env.step(np.array([0.5]))
    assert np.allclose(returned, env.privileged_state())


def test_same_seed_and_actions_reproduce_trajectory():
    """Determinism is a correctness requirement — divergence labels depend on it."""

    def run():
        env = MujocoEnvAdapter(PENDULUM_XML)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        return np.stack([env.step(env.sample_action(rng)) for _ in range(20)])

    assert np.allclose(run(), run())


def test_different_seeds_give_different_action_sequences():
    env = MujocoEnvAdapter(PENDULUM_XML)
    a = env.sample_action(np.random.default_rng(1))
    b = env.sample_action(np.random.default_rng(2))
    assert not np.allclose(a, b)


def test_sample_action_lies_within_the_actuator_range():
    env = MujocoEnvAdapter(PENDULUM_XML)
    rng = np.random.default_rng(0)
    actions = np.stack([env.sample_action(rng) for _ in range(50)])
    assert np.all(actions >= env.action_low)
    assert np.all(actions <= env.action_high)


def test_reset_clears_prior_state():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([1.0]))
    drifted = env.privileged_state()
    env.reset(seed=0)
    assert not np.allclose(drifted, env.privileged_state())


def test_action_is_clipped_to_actuator_range():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    env.step(np.array([1e6]))
    assert np.all(np.isfinite(env.privileged_state()))


def test_clipped_action_matches_the_range_endpoint():
    """A wildly out-of-range action behaves exactly like the clipped one."""
    a = MujocoEnvAdapter(PENDULUM_XML)
    a.reset(seed=0)
    far = a.step(np.array([1e6]))

    b = MujocoEnvAdapter(PENDULUM_XML)
    b.reset(seed=0)
    at_limit = b.step(np.array([b.action_high[0]]))

    assert np.allclose(far, at_limit)


def test_rejects_wrong_action_shape():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(5))


def test_rejects_non_finite_action():
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="finite"):
        env.step(np.array([np.nan]))


def test_step_before_reset_raises():
    env = MujocoEnvAdapter(PENDULUM_XML)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.array([0.1]))


def test_privileged_state_before_reset_raises():
    env = MujocoEnvAdapter(PENDULUM_XML)
    with pytest.raises(RuntimeError, match="reset"):
        env.privileged_state()


def test_substeps_advance_physics_further():
    """More substeps per control step means more simulated time."""
    one = MujocoEnvAdapter(PENDULUM_XML, n_substeps=1)
    one.reset(seed=0)
    many = MujocoEnvAdapter(PENDULUM_XML, n_substeps=8)
    many.reset(seed=0)
    action = np.array([1.0])
    assert abs(many.step(action)[1]) > abs(one.step(action)[1])


def test_rejects_non_positive_substeps():
    with pytest.raises(ValueError, match="n_substeps"):
        MujocoEnvAdapter(PENDULUM_XML, n_substeps=0)


def test_privileged_state_returns_a_copy():
    """Callers must not be able to mutate the environment's internals."""
    env = MujocoEnvAdapter(PENDULUM_XML)
    env.reset(seed=0)
    snapshot = env.privileged_state()
    snapshot[:] = 999.0
    assert not np.allclose(env.privileged_state(), 999.0)
