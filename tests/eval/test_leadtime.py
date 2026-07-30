import numpy as np
import pytest

from wmfd.eval.leadtime import (
    label_at_lead_time,
    leadtime_auroc,
    stratified_leadtime_auprc,
    stratified_leadtime_auroc,
)


def _staggered(onsets, score_fn, *, horizon):
    """Score arrays of length `horizon`, one per rollout in `onsets`.

    Staggered onsets are what give a timestep stratum both classes at once,
    which is the only configuration in which a time-controlled AUROC is defined.
    """
    return [np.array([score_fn(t, onset) for t in range(horizon)], dtype=float) for onset in onsets]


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


ONSETS: list[int | None] = [2, 3, 4, 5, None, None]
HORIZON = 6


def test_pure_time_detector_scores_exactly_chance():
    """The null baseline. A detector reading only the clock knows nothing.

    This is the regression test for the confound that invalidated the first
    production sweep: pooling every step of every rollout into one AUROC made
    the negative pool skew later in time than the positive pool, because
    diverging rollouts are truncated at onset while surviving ones contribute
    their full length. Any score rising with t was pushed below chance --
    `step_index` measured 0.3901 on cartpole/swingup where it must measure 0.5.
    """
    scores = _staggered(ONSETS, lambda t, _: float(t), horizon=HORIZON)
    assert leadtime_auroc(scores, ONSETS, k=1) == pytest.approx(0.5)


def test_pure_time_detector_scores_chance_on_a_realistic_sweep():
    """The same null at production scale, with onsets drawn independently."""
    rng = np.random.default_rng(0)
    horizon = 50
    onsets = [
        min(int(rng.gamma(shape=1.6, scale=10.0)), horizon - 1) if rng.random() < 0.7 else None
        for _ in range(500)
    ]
    scores = [np.arange(1, horizon + 1, dtype=float) for _ in onsets]
    for k in (1, 5, 10, 25):
        assert leadtime_auroc(scores, onsets, k=k) == pytest.approx(0.5)


def test_constant_detector_scores_chance():
    """All ties must resolve to 0.5, not to an arbitrary tie-break."""
    scores = _staggered(ONSETS, lambda _t, _o: 1.0, horizon=HORIZON)
    assert leadtime_auroc(scores, ONSETS, k=1) == pytest.approx(0.5)


def _spike(t, onset):
    """High only on the step immediately preceding onset -- a perfect detector."""
    return 10.0 if onset is not None and t == onset - 1 else 0.0


def test_auroc_perfect_detector_scores_one():
    scores = _staggered(ONSETS, _spike, horizon=HORIZON)
    assert leadtime_auroc(scores, ONSETS, k=1) == pytest.approx(1.0)


def test_auroc_inverted_detector_scores_zero():
    scores = _staggered(ONSETS, lambda t, o: -_spike(t, o), horizon=HORIZON)
    assert leadtime_auroc(scores, ONSETS, k=1) == pytest.approx(0.0)


def test_auroc_is_nan_when_single_class():
    """No positives anywhere -> AUROC undefined. Must not silently return 0.5."""
    scores = [np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6])]
    onsets: list[int | None] = [None, None]
    assert np.isnan(leadtime_auroc(scores, onsets, k=2))


def test_auroc_is_nan_for_a_single_rollout():
    """One rollout has one sample per timestep, so no stratum can be compared.

    Time cannot be controlled for within a single trajectory. Returning a number
    here is what the old pooled implementation did, and it was meaningless.
    """
    scores = [np.array([0.1, 0.2, 0.3, 0.8, 0.9])]
    assert np.isnan(leadtime_auroc(scores, [5], k=2))


def test_auroc_excludes_zero_onset_rollouts():
    """A rollout with onset 0 contributes nothing and must not crash the pool."""
    onsets: list[int | None] = [0, 2, 3, None]
    scores = [np.array([]), *_staggered([2, 3, None], _spike, horizon=4)]
    assert leadtime_auroc(scores, onsets, k=1) == pytest.approx(1.0)


def test_auroc_is_nan_when_every_rollout_is_excluded():
    scores = [np.array([]), np.array([])]
    onsets: list[int | None] = [0, 0]
    assert np.isnan(leadtime_auroc(scores, onsets, k=1))


def test_detail_reports_the_comparable_pair_count():
    """The pair count is the cell's real sample size -- the CI depends on it."""
    detail = stratified_leadtime_auroc(_staggered(ONSETS, _spike, horizon=HORIZON), ONSETS, k=1)
    # strata t=1..4 each pit one positive against the rollouts still surviving
    assert detail.n_pairs == 5 + 4 + 3 + 2
    assert detail.n_positive == 4
    assert detail.auroc == pytest.approx(1.0)


def test_detail_reports_zero_pairs_when_undefined():
    detail = stratified_leadtime_auroc([np.array([0.1, 0.2])], [2], k=1)
    assert detail.n_pairs == 0
    assert np.isnan(detail.auroc)


def test_auroc_rejects_length_mismatch():
    """One score array but two onsets is a caller bug, not a silent zip truncation."""
    with pytest.raises(ValueError, match="length"):
        leadtime_auroc([np.array([0.1, 0.2])], [5, 3], k=1)


def test_confidence_bound_stays_inside_the_unit_interval():
    """A thin cell drives the normal approximation past 0; AUROC cannot go there."""
    from wmfd.eval.leadtime import auroc_ci_low

    assert auroc_ci_low(0.28, n_positive=1, n_negative=39) == 0.0
    assert 0.0 <= auroc_ci_low(0.99, n_positive=2, n_negative=50) <= 1.0


def test_confidence_bound_is_nan_without_both_classes():
    from wmfd.eval.leadtime import auroc_ci_low

    assert np.isnan(auroc_ci_low(0.8, n_positive=0, n_negative=10))
    assert np.isnan(auroc_ci_low(float("nan"), n_positive=10, n_negative=10))


def test_pure_time_detector_scores_exactly_the_base_rate():
    """The AUPRC null. Chance for average precision is the positive rate.

    Under stratification a clock-only detector ties within every stratum, and a
    tied score yields precision equal to that stratum's base rate at recall 1 --
    so the pooled figure lands exactly on the pooled baseline.
    """
    scores = _staggered(ONSETS, lambda t, _: float(t), horizon=HORIZON)
    detail = stratified_leadtime_auprc(scores, ONSETS, k=1)
    assert detail.auprc == pytest.approx(detail.baseline)


def test_auprc_baseline_exposes_how_rare_the_positives_are():
    """0.86 AUROC at a 0.1% base rate can still be operationally useless.

    Reporting AUPRC without its baseline hides exactly that, so the two travel
    together.
    """
    detail = stratified_leadtime_auprc(_staggered(ONSETS, _spike, horizon=HORIZON), ONSETS, k=1)
    assert 0.0 < detail.baseline < 1.0
    assert detail.auprc > detail.baseline


def test_auprc_perfect_detector_scores_one():
    detail = stratified_leadtime_auprc(_staggered(ONSETS, _spike, horizon=HORIZON), ONSETS, k=1)
    assert detail.auprc == pytest.approx(1.0)


def test_auprc_is_nan_when_no_stratum_is_comparable():
    detail = stratified_leadtime_auprc([np.array([0.1, 0.2])], [2], k=1)
    assert np.isnan(detail.auprc)
    assert np.isnan(detail.baseline)


def test_auprc_uses_the_same_strata_as_the_auroc():
    """Both metrics must describe the same evaluated population."""
    scores = _staggered(ONSETS, _spike, horizon=HORIZON)
    assert (
        stratified_leadtime_auprc(scores, ONSETS, k=1).n_positive
        == stratified_leadtime_auroc(scores, ONSETS, k=1).n_positive
    )
