import numpy as np
import pytest

from wmfd.divergence.onset import find_onset, onset_sweep


def test_onset_is_none_when_never_exceeds():
    d = np.array([0.1, 0.1, 0.2, 0.1])
    assert find_onset(d, tau=0.5, persistence=1) is None


def test_onset_at_first_crossing():
    d = np.array([0.1, 0.2, 0.9, 0.9])
    assert find_onset(d, tau=0.5, persistence=1) == 2


def test_persistence_rejects_transient_spike():
    d = np.array([0.1, 0.9, 0.1, 0.1])
    assert find_onset(d, tau=0.5, persistence=2) is None


def test_persistence_accepts_sustained_crossing():
    d = np.array([0.1, 0.9, 0.9, 0.1])
    assert find_onset(d, tau=0.5, persistence=2) == 1


def test_persistence_window_must_fit_before_end():
    # Crossing at index 3 with persistence 2 needs indices 3 and 4; only 4 steps exist.
    d = np.array([0.1, 0.1, 0.1, 0.9])
    assert find_onset(d, tau=0.5, persistence=2) is None


def test_onset_at_index_zero_is_detected():
    d = np.array([0.9, 0.9])
    assert find_onset(d, tau=0.5, persistence=1) == 0


def test_threshold_is_strict_greater_than():
    """A value exactly at tau does not count as exceeding it."""
    d = np.array([0.5, 0.5, 0.5])
    assert find_onset(d, tau=0.5, persistence=1) is None


def test_rejects_empty_series():
    with pytest.raises(ValueError, match="empty"):
        find_onset(np.array([]), tau=0.5, persistence=1)


def test_rejects_non_positive_persistence():
    with pytest.raises(ValueError, match="persistence"):
        find_onset(np.array([0.1]), tau=0.5, persistence=0)


def test_rejects_non_finite_series():
    with pytest.raises(ValueError, match="finite"):
        find_onset(np.array([0.1, np.nan]), tau=0.5, persistence=1)


def test_sweep_returns_onset_per_threshold():
    d = np.array([0.1, 0.4, 0.9, 0.9])
    result = onset_sweep(d, taus=[0.05, 0.5, 2.0], persistence=1)
    assert result == {0.05: 0, 0.5: 2, 2.0: None}


def test_sweep_is_monotonic_in_tau():
    """Higher tau can only ever delay or remove onset. Guards against sign errors."""
    rng = np.random.default_rng(0)
    d = rng.random(50)
    taus = [0.2, 0.4, 0.6, 0.8]
    onsets = [onset_sweep(d, taus=[t], persistence=1)[t] for t in taus]
    seen = [o if o is not None else np.inf for o in onsets]
    assert seen == sorted(seen)
