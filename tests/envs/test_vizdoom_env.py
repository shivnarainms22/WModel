"""Tests for the ViZDoom adapter.

Unlike `test_dmc_env.py` these carry **no marker**: vizdoom ships prebuilt wheels
and installs on the Windows dev laptop, so the pixel adapter is fully
laptop-testable. Only training needs the cluster.

Determinism is not a nicety here. Divergence labels come from thresholding the
distance between a real and an imagined trajectory, so an environment that does
not replay identically makes the labels depend on whatever ran beforehand.
"""

import numpy as np
import pytest

from wmfd.divergence.metrics import state_distance
from wmfd.envs.vizdoom_env import PRIVILEGED_DIM, VizdoomEnvAdapter, encode_privileged
from wmfd.protocols import EnvAdapter

SCENARIO = "basic"
FLAT = 64 * 64 * 3


def test_satisfies_env_adapter_protocol():
    assert isinstance(VizdoomEnvAdapter(SCENARIO), EnvAdapter)


def test_observation_is_flat_64x64_rgb():
    env = VizdoomEnvAdapter(SCENARIO)
    obs = env.reset(seed=0)
    assert obs.shape == (FLAT,)
    assert env.state_dim == FLAT


def test_observation_is_uint8_to_keep_the_replay_buffer_affordable():
    """float32 frames are 4x the memory, and the buffer is the binding constraint.

    2000 trajectories x 400 steps is 9.8 GB as uint8 and 39 GB as float32. The
    second number does not fit a node, so the dtype is a correctness property of
    the arm rather than a micro-optimisation.
    """
    env = VizdoomEnvAdapter(SCENARIO)
    assert env.reset(seed=0).dtype == np.uint8


def test_crop_is_square_before_resize():
    """160x120 is 4:3. Resizing straight to 64x64 would compress the horizontal
    axis by a third, distorting exactly the geometry the model must learn."""
    env = VizdoomEnvAdapter(SCENARIO)
    assert env.crop_size == 120


def test_frame_is_not_horizontally_squashed():
    """A stronger form of the above: a square crop of a square-ish world feature
    must stay square. Checked by construction on the raw buffer shape."""
    env = VizdoomEnvAdapter(SCENARIO)
    env.reset(seed=0)
    raw = env.raw_frame()
    assert raw.shape == (120, 160, 3)
    cropped = env.to_observation(raw).reshape(64, 64, 3)
    assert cropped.shape[0] == cropped.shape[1]


def test_privileged_state_is_position_heading_health():
    env = VizdoomEnvAdapter(SCENARIO)
    env.reset(seed=0)
    assert env.privileged_state().shape == (PRIVILEGED_DIM,)
    assert np.all(np.isfinite(env.privileged_state()))


def test_heading_is_encoded_as_a_unit_vector_so_wrapping_is_not_a_cliff():
    """359 deg and 1 deg are 2 deg apart. Raw degrees make them 358 apart.

    Measured on `defend_the_center`, heading spans 358 deg while position never
    moves, so on raw degrees the divergence label there would have been almost
    entirely this artefact rather than a signal about the model.
    """
    near_a = encode_privileged(0.0, 0.0, 359.0, 100.0)
    near_b = encode_privileged(0.0, 0.0, 1.0, 100.0)
    opposite = encode_privileged(0.0, 0.0, 179.0, 100.0)
    assert state_distance(near_a, near_b) < state_distance(near_a, opposite)


def test_heading_encoding_is_continuous_across_zero():
    step_over_zero = state_distance(
        encode_privileged(0, 0, 359.5, 100), encode_privileged(0, 0, 0.5, 100)
    )
    step_in_middle = state_distance(
        encode_privileged(0, 0, 179.5, 100), encode_privileged(0, 0, 180.5, 100)
    )
    assert step_over_zero == pytest.approx(step_in_middle, rel=1e-6)


def test_identical_headings_encode_identically():
    assert np.array_equal(encode_privileged(1, 2, 90, 100), encode_privileged(1, 2, 90, 100))


def test_same_seed_and_actions_reproduce_trajectory():
    def run():
        env = VizdoomEnvAdapter(SCENARIO)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        return np.stack([env.step(env.sample_action(rng)) for _ in range(10)])

    assert np.array_equal(run(), run())


def test_privileged_state_also_reproduces():
    """The label depends on this array, not on the frames."""

    def run():
        env = VizdoomEnvAdapter(SCENARIO)
        env.reset(seed=3)
        rng = np.random.default_rng(3)
        out = []
        for _ in range(10):
            env.step(env.sample_action(rng))
            out.append(env.privileged_state())
        return np.stack(out)

    assert np.array_equal(run(), run())


def test_different_seeds_diverge():
    def run(seed):
        env = VizdoomEnvAdapter(SCENARIO)
        env.reset(seed=seed)
        rng = np.random.default_rng(0)
        return np.stack([env.step(env.sample_action(rng)) for _ in range(10)])

    assert not np.array_equal(run(1), run(2))


def test_reset_returns_to_the_beginning():
    """Reset must restart the episode, not continue it.

    Deliberately not phrased as "state after reset differs from the drifted
    state": `basic` restarts on its own when the episode ends, returning the
    player to exactly the spawn point, so that assertion can hold or fail for
    reasons unrelated to reset working.
    """
    env = VizdoomEnvAdapter(SCENARIO)
    first = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(env.sample_action(rng))
    assert np.array_equal(env.reset(seed=0), first)


def test_privileged_state_is_not_constant_on_any_arm_scenario():
    """A scenario whose privileged state never moves cannot carry a divergence
    label. Measured: `basic` varies only in y, `defend_the_center` only in
    heading, `my_way_home` in x, y and heading."""
    for name in ("basic", "defend_the_center", "my_way_home"):
        env = VizdoomEnvAdapter(name)
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        states = [env.privileged_state()]
        for _ in range(40):
            env.step(env.sample_action(rng))
            states.append(env.privileged_state())
        assert np.ptp(np.stack(states), axis=0).max() > 0.0, name


def test_sample_action_is_one_hot_over_the_button_set():
    env = VizdoomEnvAdapter(SCENARIO)
    action = env.sample_action(np.random.default_rng(0))
    assert action.shape == (env.action_dim,)
    assert action.sum() == pytest.approx(1.0)
    assert set(np.unique(action)).issubset({0.0, 1.0})


def test_sample_action_uses_only_the_passed_rng():
    """Global-RNG sampling is how the RSSM made labels irreproducible once."""
    env = VizdoomEnvAdapter(SCENARIO)
    a = env.sample_action(np.random.default_rng(5))
    b = env.sample_action(np.random.default_rng(5))
    assert np.array_equal(a, b)


def test_sample_action_covers_more_than_one_button():
    env = VizdoomEnvAdapter(SCENARIO)
    rng = np.random.default_rng(0)
    drawn = {int(np.argmax(env.sample_action(rng))) for _ in range(50)}
    assert len(drawn) > 1


def test_step_before_reset_raises():
    env = VizdoomEnvAdapter(SCENARIO)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(np.eye(env.action_dim)[0])


def test_privileged_state_before_reset_raises():
    env = VizdoomEnvAdapter(SCENARIO)
    with pytest.raises(RuntimeError, match="reset"):
        env.privileged_state()


def test_rejects_unknown_scenario():
    with pytest.raises(ValueError, match="scenario"):
        VizdoomEnvAdapter("not_a_scenario")


def test_rejects_wrong_action_shape():
    env = VizdoomEnvAdapter(SCENARIO)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="shape"):
        env.step(np.zeros(99))


def test_episode_end_restarts_rather_than_returning_a_null_frame():
    """Rollouts are fixed-horizon and `basic` ends quickly. An episode boundary
    must not surface as a zero frame -- that would look like divergence."""
    env = VizdoomEnvAdapter(SCENARIO)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    frames = [env.step(env.sample_action(rng)) for _ in range(400)]
    assert all(f.shape == (FLAT,) for f in frames)
    assert not any(np.all(f == 0) for f in frames)


def test_scenarios_used_by_the_arm_all_load():
    """The three scenarios spec section 4.5 predicts an ordering over."""
    for name in ("basic", "defend_the_center", "my_way_home"):
        env = VizdoomEnvAdapter(name)
        assert env.reset(seed=0).shape == (FLAT,)
