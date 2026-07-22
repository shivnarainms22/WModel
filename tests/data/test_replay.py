import numpy as np
import pytest

from wmfd.data.replay import ReplayBuffer, Trajectory


def _traj(length: int, state_dim: int = 4, action_dim: int = 2, fill: float = 0.0):
    return Trajectory(
        observations=np.full((length, state_dim), fill),
        actions=np.full((length, action_dim), fill),
        next_observations=np.full((length, state_dim), fill + 1.0),
    )


def test_empty_buffer_reports_zero_length():
    assert len(ReplayBuffer(capacity=10)) == 0


def test_adding_a_trajectory_increases_length():
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(20))
    assert len(buf) == 1


def test_capacity_evicts_oldest_first():
    buf = ReplayBuffer(capacity=2)
    buf.add(_traj(10, fill=1.0))
    buf.add(_traj(10, fill=2.0))
    buf.add(_traj(10, fill=3.0))
    assert len(buf) == 2
    remaining = {float(t.observations[0, 0]) for t in buf.trajectories}
    assert remaining == {2.0, 3.0}


def test_sample_returns_requested_shapes():
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(20))
    batch = buf.sample(batch_size=3, seq_len=5, seed=0)
    assert batch.observations.shape == (3, 5, 4)
    assert batch.actions.shape == (3, 5, 2)
    assert batch.next_observations.shape == (3, 5, 4)


def test_sampling_is_reproducible_under_the_same_seed():
    buf = ReplayBuffer(capacity=10)
    for i in range(4):
        buf.add(_traj(20, fill=float(i)))
    a = buf.sample(batch_size=3, seq_len=5, seed=42)
    b = buf.sample(batch_size=3, seq_len=5, seed=42)
    assert np.allclose(a.observations, b.observations)
    assert np.allclose(a.actions, b.actions)


def test_different_seeds_give_different_samples():
    buf = ReplayBuffer(capacity=10)
    for i in range(8):
        buf.add(_traj(20, fill=float(i)))
    a = buf.sample(batch_size=4, seq_len=5, seed=1)
    b = buf.sample(batch_size=4, seq_len=5, seed=2)
    assert not np.allclose(a.observations, b.observations)


def test_sequences_never_straddle_two_trajectories():
    """A subsequence spanning an episode boundary silently corrupts dynamics.

    Each trajectory is filled with its own constant, so any sampled sequence
    that crossed a boundary would contain two distinct values.
    """
    buf = ReplayBuffer(capacity=10)
    for i in range(5):
        buf.add(_traj(12, fill=float(i)))
    batch = buf.sample(batch_size=32, seq_len=6, seed=0)
    for seq in batch.observations:
        assert len(np.unique(seq)) == 1


def test_sampling_an_empty_buffer_raises():
    buf = ReplayBuffer(capacity=10)
    with pytest.raises(ValueError, match="empty"):
        buf.sample(batch_size=1, seq_len=2, seed=0)


def test_sequence_longer_than_every_trajectory_raises():
    """Silently truncating would produce short sequences the model cannot use."""
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(5))
    with pytest.raises(ValueError, match="seq_len"):
        buf.sample(batch_size=1, seq_len=50, seed=0)


def test_only_trajectories_long_enough_are_sampled():
    """Short trajectories must be skipped, not truncated or padded."""
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(4, fill=0.0))  # too short for seq_len=6
    buf.add(_traj(20, fill=9.0))
    batch = buf.sample(batch_size=8, seq_len=6, seed=0)
    assert np.allclose(batch.observations, 9.0)


def test_rejects_non_positive_capacity():
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=0)


def test_rejects_non_positive_batch_size():
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(20))
    with pytest.raises(ValueError, match="batch_size"):
        buf.sample(batch_size=0, seq_len=5, seed=0)


def test_rejects_non_positive_seq_len():
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(20))
    with pytest.raises(ValueError, match="seq_len"):
        buf.sample(batch_size=1, seq_len=0, seed=0)


def test_trajectory_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        Trajectory(
            observations=np.zeros((10, 4)),
            actions=np.zeros((9, 2)),
            next_observations=np.zeros((10, 4)),
        )


def test_trajectory_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        Trajectory(
            observations=np.zeros((0, 4)),
            actions=np.zeros((0, 2)),
            next_observations=np.zeros((0, 4)),
        )


def test_total_transitions_counts_across_trajectories():
    buf = ReplayBuffer(capacity=10)
    buf.add(_traj(7))
    buf.add(_traj(13))
    assert buf.total_transitions == 20
