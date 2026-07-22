import numpy as np
import pytest

from wmfd.eval.leadtime import label_at_lead_time, leadtime_auroc


def test_labels_only_cover_steps_before_onset():
    y = label_at_lead_time(onset=5, n_steps=10, k=2)
    assert y.size == 5  # steps 0..4 only


def test_labels_mark_the_k_steps_before_onset():
    y = label_at_lead_time(onset=5, n_steps=10, k=2)
    # onset - t <= 2  ->  t in {3, 4}
    assert y.tolist() == [0, 0, 0, 1, 1]


def test_no_onset_gives_all_negative_over_full_rollout():
    y = label_at_lead_time(onset=None, n_steps=4, k=2)
    assert y.tolist() == [0, 0, 0, 0]


def test_onset_at_zero_yields_no_evaluable_steps():
    y = label_at_lead_time(onset=0, n_steps=10, k=2)
    assert y.size == 0


def test_large_k_marks_all_preceding_steps():
    y = label_at_lead_time(onset=3, n_steps=10, k=99)
    assert y.tolist() == [1, 1, 1]


def test_k_of_zero_marks_nothing():
    """Lead time 0 would mean detecting at the onset step itself, which is excluded."""
    y = label_at_lead_time(onset=5, n_steps=10, k=0)
    assert y.tolist() == [0, 0, 0, 0, 0]


def test_onset_beyond_rollout_truncates_to_available_steps():
    y = label_at_lead_time(onset=20, n_steps=3, k=2)
    assert y.size == 3


def test_rejects_negative_k():
    with pytest.raises(ValueError, match="k must be"):
        label_at_lead_time(onset=5, n_steps=10, k=-1)


def test_auroc_perfect_detector_scores_one():
    # scores rise monotonically toward onset
    scores = [np.array([0.1, 0.2, 0.3, 0.8, 0.9])]
    onsets: list[int | None] = [5]
    assert leadtime_auroc(scores, onsets, k=2) == pytest.approx(1.0)


def test_auroc_inverted_detector_scores_zero():
    scores = [np.array([0.9, 0.8, 0.7, 0.2, 0.1])]
    onsets: list[int | None] = [5]
    assert leadtime_auroc(scores, onsets, k=2) == pytest.approx(0.0)


def test_auroc_is_nan_when_single_class():
    """No positives anywhere -> AUROC undefined. Must not silently return 0.5."""
    scores = [np.array([0.1, 0.2, 0.3])]
    onsets: list[int | None] = [None]
    assert np.isnan(leadtime_auroc(scores, onsets, k=2))


def test_auroc_pools_across_rollouts():
    scores = [np.array([0.1, 0.9]), np.array([0.2, 0.8])]
    onsets: list[int | None] = [2, 2]
    assert leadtime_auroc(scores, onsets, k=1) == pytest.approx(1.0)


def test_auroc_excludes_zero_onset_rollouts():
    """A rollout with onset 0 contributes nothing and must not crash the pool."""
    scores = [np.array([]), np.array([0.1, 0.9])]
    onsets: list[int | None] = [0, 2]
    assert leadtime_auroc(scores, onsets, k=1) == pytest.approx(1.0)


def test_auroc_is_nan_when_every_rollout_is_excluded():
    scores = [np.array([]), np.array([])]
    onsets: list[int | None] = [0, 0]
    assert np.isnan(leadtime_auroc(scores, onsets, k=1))


def test_auroc_rejects_length_mismatch():
    """One score array but two onsets is a caller bug, not a silent zip truncation."""
    with pytest.raises(ValueError, match="length"):
        leadtime_auroc([np.array([0.1, 0.2])], [5, 3], k=1)
