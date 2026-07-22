"""DMC adapter tests. Cluster-only — dm_control does not build on Windows.

These mirror the MuJoCo adapter's contract exactly. That is deliberate: both
satisfy one `EnvAdapter` protocol, so a divergence in behaviour between them is
a bug in one of them.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.dmc

dm_control = pytest.importorskip("dm_control", reason="dm_control not installed")

from wmfd.envs.dmc_env import DMCEnvAdapter  # noqa: E402
from wmfd.protocols import EnvAdapter  # noqa: E402

TASKS = [("cartpole", "swingup"), ("walker", "walk")]


@pytest.fixture(params=TASKS, ids=lambda t: f"{t[0]}-{t[1]}")
def task(request):
    return request.param


def test_satisfies_env_adapter_protocol(task):
    assert isinstance(DMCEnvAdapter(*task), EnvAdapter)


def test_reset_returns_privileged_state_of_declared_size(task):
    env = DMCEnvAdapter(*task)
    obs = env.reset(seed=0)
    assert obs.size == env.state_dim


def test_privileged_state_is_qpos_and_qvel(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    physics = env.physics
    expected = physics.data.qpos.size + physics.data.qvel.size
    assert env.privileged_state().size == expected


def test_stepping_changes_state(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    before = env.privileged_state()
    env.step(np.full(env.action_dim, 0.5))
    assert not np.allclose(before, env.privileged_state())


def test_step_returns_the_new_state(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    returned = env.step(np.full(env.action_dim, 0.5))
    assert np.allclose(returned, env.privileged_state())


def test_same_seed_and_actions_reproduce_trajectory(task):
    """Determinism is a correctness requirement — divergence labels depend on it."""

    def run():
        env = DMCEnvAdapter(*task)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        return np.stack([env.step(env.sample_action(rng)) for _ in range(20)])

    assert np.allclose(run(), run())


def test_sample_action_lies_within_the_action_spec(task):
    env = DMCEnvAdapter(*task)
    rng = np.random.default_rng(0)
    actions = np.stack([env.sample_action(rng) for _ in range(50)])
    assert np.all(actions >= env.action_low)
    assert np.all(actions <= env.action_high)


def test_action_is_clipped_to_the_action_spec(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    env.step(np.full(env.action_dim, 1e6))
    assert np.all(np.isfinite(env.privileged_state()))


def test_rejects_wrong_action_shape(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(env.action_dim + 3))


def test_rejects_non_finite_action(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="finite"):
        env.step(np.full(env.action_dim, np.nan))


def test_step_before_reset_raises(task):
    env = DMCEnvAdapter(*task)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.zeros(env.action_dim))


def test_privileged_state_before_reset_raises(task):
    env = DMCEnvAdapter(*task)
    with pytest.raises(RuntimeError, match="reset"):
        env.privileged_state()


def test_privileged_state_returns_a_copy(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    snapshot = env.privileged_state()
    snapshot[:] = 999.0
    assert not np.allclose(env.privileged_state(), 999.0)


def test_reset_clears_prior_state(task):
    env = DMCEnvAdapter(*task)
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.full(env.action_dim, 1.0))
    drifted = env.privileged_state()
    env.reset(seed=0)
    assert not np.allclose(drifted, env.privileged_state())


def test_rejects_unknown_task():
    with pytest.raises(ValueError, match="unknown"):
        DMCEnvAdapter("not_a_domain", "not_a_task")


def test_integrates_with_the_paired_rollout_harness(task):
    """The spine must accept a real environment unchanged."""
    from wmfd.rollout.paired import paired_rollout
    from wmfd.testing.stub import LinearStubWorldModel

    env = DMCEnvAdapter(*task)
    model = LinearStubWorldModel(state_dim=env.state_dim, action_dim=env.action_dim)
    trace = paired_rollout(env, model, horizon=5, seed=0)
    assert trace.divergence.size == 5
    assert np.all(np.isfinite(trace.divergence))
