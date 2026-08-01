import numpy as np
import pytest

from wmfd.data.collect import collect_trajectories
from wmfd.envs.mujoco_env import PENDULUM_XML, MujocoEnvAdapter


def _env():
    return MujocoEnvAdapter(PENDULUM_XML)


def test_collects_the_requested_number_of_trajectories():
    buf = collect_trajectories(_env, n_trajectories=3, horizon=10, seed=0)
    assert len(buf) == 3


def test_each_trajectory_has_the_requested_horizon():
    buf = collect_trajectories(_env, n_trajectories=2, horizon=7, seed=0)
    assert all(len(t) == 7 for t in buf.trajectories)


def test_transition_shapes_match_the_environment():
    env = _env()
    buf = collect_trajectories(_env, n_trajectories=1, horizon=5, seed=0)
    traj = buf.trajectories[0]
    assert traj.observations.shape == (5, env.state_dim)
    assert traj.actions.shape == (5, env.action_dim)
    assert traj.next_observations.shape == (5, env.state_dim)


def test_next_observation_is_the_successor_of_the_observation():
    """obs[t+1] must equal next_obs[t] — an off-by-one here silently ruins training."""
    buf = collect_trajectories(_env, n_trajectories=1, horizon=8, seed=0)
    traj = buf.trajectories[0]
    assert np.allclose(traj.observations[1:], traj.next_observations[:-1])


def test_collection_is_reproducible_under_the_same_seed():
    a = collect_trajectories(_env, n_trajectories=2, horizon=6, seed=11)
    b = collect_trajectories(_env, n_trajectories=2, horizon=6, seed=11)
    for ta, tb in zip(a.trajectories, b.trajectories, strict=True):
        assert np.allclose(ta.observations, tb.observations)
        assert np.allclose(ta.actions, tb.actions)


def test_different_seeds_give_different_data():
    a = collect_trajectories(_env, n_trajectories=2, horizon=6, seed=1)
    b = collect_trajectories(_env, n_trajectories=2, horizon=6, seed=2)
    assert not np.allclose(a.trajectories[0].actions, b.trajectories[0].actions)


def test_trajectories_within_a_run_differ_from_each_other():
    """Each trajectory must get its own seed, or the buffer holds N copies."""
    buf = collect_trajectories(_env, n_trajectories=3, horizon=6, seed=0)
    first, second = buf.trajectories[0], buf.trajectories[1]
    assert not np.allclose(first.actions, second.actions)


def test_buffer_capacity_holds_everything_collected():
    buf = collect_trajectories(_env, n_trajectories=5, horizon=4, seed=0)
    assert len(buf) == 5


def test_all_values_are_finite():
    buf = collect_trajectories(_env, n_trajectories=2, horizon=20, seed=0)
    for traj in buf.trajectories:
        assert np.all(np.isfinite(traj.observations))
        assert np.all(np.isfinite(traj.actions))


def test_rejects_non_positive_counts():
    with pytest.raises(ValueError, match="n_trajectories"):
        collect_trajectories(_env, n_trajectories=0, horizon=5, seed=0)


def test_rejects_non_positive_horizon():
    with pytest.raises(ValueError, match="horizon"):
        collect_trajectories(_env, n_trajectories=1, horizon=0, seed=0)


def test_observations_and_next_observations_share_one_buffer():
    """Storing both as independent stacks duplicates every frame.

    Invisible on state vectors. At 64x64x3 it doubles a 9.8 GB replay buffer to
    19.7 GB, which is the difference between fitting a cluster node and OOMing an
    hour into the run, after collection.
    """
    buffer = collect_trajectories(_env, n_trajectories=1, horizon=5, seed=0)
    trajectory = buffer.trajectories[0]
    assert np.shares_memory(trajectory.observations, trajectory.next_observations)


def test_next_observation_is_the_following_observation():
    """The overlap must be a genuine shift, not an off-by-one."""
    buffer = collect_trajectories(_env, n_trajectories=1, horizon=5, seed=0)
    trajectory = buffer.trajectories[0]
    assert np.array_equal(trajectory.observations[1:], trajectory.next_observations[:-1])
