"""Tests for the deployable supervised detector.

`learned_ceiling` measures how much signal exists; this is a *method*. The two
differ in exactly the ways that matter: the target is divergence at **t+k** rather
than at t, and it is not flagged an oracle, because it needs labels to train and
none to run.

The distinguishing test is `test_it_learns_a_future_only_signal`: a fixture where
the future label is predictable from present features but the *present* label is
not. A detector trained on contemporaneous divergence cannot do well there; one
trained on the lead-time target can. Without that test, the two classes could
silently be the same thing.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from wmfd.detectors.learned import LearnedCeilingDetector, SupervisedLeadDetector
from wmfd.protocols import Detector
from wmfd.rollout.paired import PairedTrace

#: Small on purpose. A leaking model fits its own labels at any capacity, so
#: the guards do not need production depth; 200 iterations x 5 folds x every
#: test put this file at five minutes on its own.
TEST_ITERS = 40

LEAD = 5


def make_trace(*, horizon=20, latent_dim=3, signal=0.0, seed=0, future_only=False):
    """A trace whose features predict divergence, now or `LEAD` steps ahead."""
    rng = np.random.default_rng(seed)
    divergence = rng.random(horizon) * 2.0
    latents = rng.normal(size=(horizon, latent_dim))

    if future_only:
        # Feature at t encodes the label at t+LEAD and nothing about the label at t.
        for t in range(horizon - LEAD):
            latents[t, 0] = 5.0 * divergence[t + LEAD]
        latents[horizon - LEAD :, 0] = 0.0
    else:
        latents[:, 0] += signal * divergence

    return PairedTrace(
        real_states=np.zeros((horizon, 2)),
        imagined_states=rng.normal(size=(horizon, 2)),
        latents=latents,
        actions=np.zeros((horizon, 1)),
        divergence=divergence,
        recon_error=np.abs(rng.normal(size=horizon)),
    )


def _traces(n=40, **kwargs):
    return [make_trace(seed=i, **kwargs) for i in range(n)]


def _auroc_at_lead(detector, traces, *, lead=LEAD, tau=1.0):
    """AUROC of the score at t against divergence exceeding tau at t+lead."""
    scores, labels = [], []
    for t in traces:
        s = detector.score(t)
        div = t.divergence
        for i in range(len(div) - lead):
            scores.append(s[i])
            labels.append(int(div[i + lead] > tau))
    return roc_auc_score(labels, scores)


# --- it is a method, not a measurement ----------------------------------------


def test_satisfies_detector_protocol():
    assert isinstance(SupervisedLeadDetector(_traces(), max_iter=TEST_ITERS), Detector)


def test_is_not_flagged_as_an_oracle():
    """It needs labels to train and none to run, so it is deployable."""
    assert SupervisedLeadDetector(_traces(), max_iter=TEST_ITERS).is_oracle is False
    assert LearnedCeilingDetector(_traces()).is_oracle is True


def test_costs_the_cheap_tier():
    """A gradient-boosted tree beside a world-model forward pass is free."""
    assert SupervisedLeadDetector.relative_cost == 0.01


def test_score_length_matches_the_trace():
    traces = _traces()
    assert SupervisedLeadDetector(traces, max_iter=TEST_ITERS).score(traces[0]).shape == (20,)


# --- the test that distinguishes it from the ceiling --------------------------


def test_it_learns_a_future_only_signal():
    """The whole reason this class exists.

    The fixture puts the label at t+LEAD into the feature at t, and puts nothing
    about the label at t anywhere. A detector trained on contemporaneous divergence
    has no target it can fit; one trained on the lead-time target does.
    """
    traces = _traces(n=60, future_only=True)
    lead = _auroc_at_lead(
        SupervisedLeadDetector(traces, max_iter=TEST_ITERS, lead_time=LEAD), traces
    )
    contemporaneous = _auroc_at_lead(LearnedCeilingDetector(traces), traces)
    assert lead > 0.75, lead
    assert lead > contemporaneous + 0.10, (lead, contemporaneous)


# --- nulls --------------------------------------------------------------------


def test_uninformative_features_score_at_chance():
    """A leak would read near 1.0 and invert the conclusion."""
    traces = _traces(n=60, signal=0.0)
    assert _auroc_at_lead(
        SupervisedLeadDetector(traces, max_iter=TEST_ITERS), traces
    ) == pytest.approx(0.5, abs=0.08)


def test_the_clock_alone_does_not_win():
    """step_index is a feature, so with labels independent of time it must not help."""
    traces = []
    for i in range(60):
        rng = np.random.default_rng(i)
        traces.append(
            PairedTrace(
                real_states=np.zeros((20, 2)),
                imagined_states=np.zeros((20, 2)),
                latents=np.zeros((20, 3)),
                actions=np.zeros((20, 1)),
                divergence=rng.random(20) * 2.0,
                recon_error=np.zeros(20),
            )
        )
    assert _auroc_at_lead(
        SupervisedLeadDetector(traces, max_iter=TEST_ITERS), traces
    ) == pytest.approx(0.5, abs=0.08)


# --- cross-fitting ------------------------------------------------------------


def test_no_rollout_is_scored_by_a_model_that_saw_it():
    traces = _traces(n=20)
    detector = SupervisedLeadDetector(traces, max_iter=TEST_ITERS, n_folds=4)
    for index, trace in enumerate(traces):
        assert index not in detector.training_indices_for(trace)


def test_an_unregistered_trace_is_refused():
    detector = SupervisedLeadDetector(_traces(n=12), max_iter=TEST_ITERS)
    with pytest.raises(KeyError, match="not registered"):
        detector.score(make_trace(seed=999))


def test_is_deterministic():
    traces = _traces(n=24, signal=1.0)
    first = np.stack([SupervisedLeadDetector(traces, max_iter=TEST_ITERS).score(t) for t in traces])
    second = np.stack(
        [SupervisedLeadDetector(traces, max_iter=TEST_ITERS).score(t) for t in traces]
    )
    assert np.array_equal(first, second)


# --- the tail of each rollout has no future label -----------------------------


def test_the_final_steps_are_still_scored():
    """The last `lead_time` steps have no t+k label to train on, but a deployed
    detector must still emit a score for them -- silently returning a short array
    would misalign every downstream index."""
    traces = _traces(n=20)
    detector = SupervisedLeadDetector(traces, max_iter=TEST_ITERS, lead_time=LEAD)
    scores = detector.score(traces[0])
    assert scores.shape == (20,)
    assert np.all(np.isfinite(scores))


def test_rejects_a_lead_time_longer_than_the_rollout():
    with pytest.raises(ValueError, match="lead_time"):
        SupervisedLeadDetector(_traces(n=8, horizon=4), lead_time=10)


def test_rejects_a_negative_lead_time():
    with pytest.raises(ValueError, match="lead_time"):
        SupervisedLeadDetector(_traces(n=8), lead_time=-1)
