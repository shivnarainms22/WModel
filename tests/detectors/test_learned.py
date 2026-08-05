"""Tests for the learned-classifier ceiling.

This is not a proposed detector. It is an **upper bound**: a model fitted directly
on the divergence labels, using only the signals a real detector may see. If the
cheap baselines land near it, they have nearly saturated the information available
and there is no headroom for a cleverer method. If it beats them decisively, that
gap is the characterised opening the spec says would justify proposing one.

The whole result turns on one property: **no rollout may be scored by a model that
saw its labels.** A leak makes the ceiling read near 1.0, and the conclusion
inverts into "a perfect detector is possible". The cross-fitting tests and the null
below are the load-bearing ones; the shape tests would pass on a leaking
implementation.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from wmfd.detectors.learned import LearnedCeilingDetector
from wmfd.protocols import Detector
from wmfd.rollout.paired import PairedTrace

#: Small on purpose. A leaking model fits its own labels at any capacity, so
#: the guards do not need production depth; 200 iterations x 5 folds x every
#: test put this file at five minutes on its own.
TEST_ITERS = 40


def make_trace(*, horizon=8, latent_dim=4, signal=0.0, seed=0):
    """A trace whose features carry `signal` times the divergence, plus noise."""
    rng = np.random.default_rng(seed)
    divergence = rng.random(horizon) * 2.0
    latents = rng.normal(size=(horizon, latent_dim))
    latents[:, 0] += signal * divergence
    return PairedTrace(
        real_states=np.zeros((horizon, 2)),
        imagined_states=rng.normal(size=(horizon, 2)),
        latents=latents,
        actions=np.zeros((horizon, 1)),
        divergence=divergence,
        recon_error=np.abs(rng.normal(size=horizon)) + signal * divergence,
    )


def _traces(n=40, **kwargs):
    return [make_trace(seed=i, **kwargs) for i in range(n)]


def _auroc(detector, traces, tau=1.0):
    scores = np.concatenate([detector.score(t) for t in traces])
    labels = np.concatenate([(t.divergence > tau).astype(int) for t in traces])
    return roc_auc_score(labels, scores)


# --- protocol and shapes ------------------------------------------------------


def test_satisfies_detector_protocol():
    assert isinstance(LearnedCeilingDetector(_traces(), max_iter=TEST_ITERS), Detector)


def test_score_length_matches_the_trace():
    traces = _traces()
    assert LearnedCeilingDetector(traces, max_iter=TEST_ITERS).score(traces[0]).shape == (8,)


def test_scores_are_finite():
    traces = _traces(signal=1.0)
    detector = LearnedCeilingDetector(traces, max_iter=TEST_ITERS)
    assert all(np.all(np.isfinite(detector.score(t))) for t in traces)


# --- the null. A leak passes every test above and fails this one --------------


def test_uninformative_features_score_at_chance():
    """The load-bearing test.

    Labels independent of every feature. A correctly cross-fitted ceiling reads
    chance; one that trains and scores on the same rollouts reads near-perfect,
    and the entire conclusion inverts.
    """
    traces = _traces(n=60, signal=0.0)
    assert _auroc(LearnedCeilingDetector(traces, max_iter=TEST_ITERS), traces) == pytest.approx(
        0.5, abs=0.08
    )


def test_a_real_signal_is_recovered():
    """The complement: when the features do carry the label, it must find it."""
    traces = _traces(n=60, signal=3.0)
    assert _auroc(LearnedCeilingDetector(traces, max_iter=TEST_ITERS), traces) > 0.8


def test_the_clock_alone_does_not_win():
    """Step index is among the features, so the ceiling must not simply rediscover
    it. With labels independent of time, it stays at chance."""
    traces = []
    for i in range(60):
        rng = np.random.default_rng(i)
        traces.append(
            PairedTrace(
                real_states=np.zeros((8, 2)),
                imagined_states=np.zeros((8, 2)),
                latents=np.zeros((8, 4)),
                actions=np.zeros((8, 1)),
                divergence=rng.random(8) * 2.0,  # no trend with t
                recon_error=np.zeros(8),
            )
        )
    assert _auroc(LearnedCeilingDetector(traces, max_iter=TEST_ITERS), traces) == pytest.approx(
        0.5, abs=0.08
    )


# --- cross-fitting ------------------------------------------------------------


def test_no_rollout_is_scored_by_a_model_that_saw_it():
    traces = _traces(n=20)
    detector = LearnedCeilingDetector(traces, max_iter=TEST_ITERS, n_folds=4)
    for index, trace in enumerate(traces):
        assert index not in detector.training_indices_for(trace)


def test_folds_partition_every_rollout_exactly_once():
    traces = _traces(n=20)
    detector = LearnedCeilingDetector(traces, max_iter=TEST_ITERS, n_folds=4)
    assigned = [detector.fold_of(t) for t in traces]
    assert sorted(set(assigned)) == [0, 1, 2, 3]
    assert len(assigned) == 20


def test_splitting_is_by_rollout_not_by_step():
    """Steps within a rollout are highly correlated. Splitting on steps leaks a
    rollout's own neighbouring frames into its training set, which inflates the
    ceiling without any test noticing."""
    traces = _traces(n=12, horizon=8)
    detector = LearnedCeilingDetector(traces, max_iter=TEST_ITERS, n_folds=3)
    per_fold: dict[int, int] = {}
    for trace in traces:
        fold = detector.fold_of(trace)
        per_fold[fold] = per_fold.get(fold, 0) + 1
    assert sorted(per_fold.values()) == [4, 4, 4]


def test_an_unregistered_trace_is_refused():
    """A trace the detector never partitioned has no honest fold to be scored
    against, so it raises rather than quietly being scored in-sample."""
    detector = LearnedCeilingDetector(_traces(n=12), max_iter=TEST_ITERS)
    with pytest.raises(KeyError, match="not registered"):
        detector.score(make_trace(seed=999))


def test_rejects_too_few_rollouts_to_cross_fit():
    with pytest.raises(ValueError, match="at least"):
        LearnedCeilingDetector(_traces(n=2), n_folds=4)


def test_is_deterministic():
    traces = _traces(n=24, signal=1.0)
    first = np.stack([LearnedCeilingDetector(traces, max_iter=TEST_ITERS).score(t) for t in traces])
    second = np.stack(
        [LearnedCeilingDetector(traces, max_iter=TEST_ITERS).score(t) for t in traces]
    )
    assert np.array_equal(first, second)


# --- discipline ---------------------------------------------------------------


def test_it_is_flagged_as_an_oracle():
    """Fitted on the labels it predicts, so it has no honest deployment price and
    must never be ranked alongside real detectors as though it were one."""
    assert LearnedCeilingDetector(_traces(), max_iter=TEST_ITERS).is_oracle is True


def test_features_exclude_the_label():
    """It may read the label as a training *target* and never as a feature."""
    detector = LearnedCeilingDetector(_traces(n=20, signal=2.0))
    assert "divergence" not in detector.feature_names
    assert "real_states" not in detector.feature_names
