"""Tests for the conformal latent detector.

The point of this detector is to be a *second* sophisticated method. The Phase 1
claim -- that trivial baselines match sophisticated detectors at matched cost --
currently rests on ensemble disagreement alone, which is one of the eight methods
the spec tabulates. A negative result generalising over "sophisticated detectors"
from n=1 overclaims, so this exists to be a genuine second try at beating the
cheap baselines.

Pre-registered before looking at any result: it is reported whatever it shows,
including if it beats `reconstruction_error`.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from wmfd.detectors.conformal import ConformalLatentDetector
from wmfd.protocols import Detector
from wmfd.rollout.paired import PairedTrace


def make_trace(latents: np.ndarray, *, divergence: np.ndarray | None = None) -> PairedTrace:
    """A trace carrying the given latents; other fields are unused filler."""
    horizon = latents.shape[0]
    return PairedTrace(
        real_states=np.zeros((horizon, 2)),
        imagined_states=np.zeros((horizon, 2)),
        latents=np.asarray(latents, dtype=float),
        actions=np.zeros((horizon, 1)),
        divergence=np.zeros(horizon) if divergence is None else divergence,
        recon_error=np.zeros(horizon),
    )


def test_satisfies_detector_protocol():
    traces = [make_trace(np.random.default_rng(s).normal(size=(6, 3))) for s in range(4)]
    assert isinstance(ConformalLatentDetector(traces), Detector)


def test_score_length_matches_trace_length():
    traces = [make_trace(np.random.default_rng(s).normal(size=(6, 3))) for s in range(4)]
    detector = ConformalLatentDetector(traces)
    assert detector.score(traces[0]).shape == (6,)


def test_scores_are_probabilities():
    traces = [make_trace(np.random.default_rng(s).normal(size=(8, 3))) for s in range(10)]
    detector = ConformalLatentDetector(traces)
    for trace in traces:
        scores = detector.score(trace)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_rejects_a_single_calibration_trace():
    """Conformal calibration needs something to compare against."""
    with pytest.raises(ValueError, match="at least 2"):
        ConformalLatentDetector([make_trace(np.zeros((4, 2)))])


def test_rejects_mismatched_horizons():
    with pytest.raises(ValueError, match="same horizon"):
        ConformalLatentDetector([make_trace(np.zeros((4, 2))), make_trace(np.zeros((5, 2)))])


def test_rejects_mismatched_latent_dimensions():
    with pytest.raises(ValueError, match="latent"):
        ConformalLatentDetector([make_trace(np.zeros((4, 2))), make_trace(np.zeros((4, 3)))])


# --- null tests --------------------------------------------------------------
#
# CLAUDE.md: every metric needs a null test -- feed it something known to carry
# no information and assert it measures exactly chance. Shape and NaN tests will
# not catch a confounded statistic.


def test_latents_encoding_only_the_step_index_carry_no_information():
    """The designed null.

    If every rollout's latent is the same function of t, then nothing
    distinguishes rollouts, and a per-step-calibrated detector must say so. This
    is the confound that made `step_index` read 0.3901 through a whole sweep.
    """
    clock = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    traces = [make_trace(clock.copy()) for _ in range(6)]
    detector = ConformalLatentDetector(traces)

    scored = np.stack([detector.score(t) for t in traces])
    assert np.allclose(scored, scored[0]), "identical rollouts must score identically"


def test_uninformative_latents_score_at_chance():
    """Latents independent of the label must not predict the label."""
    rng = np.random.default_rng(0)
    horizon, n = 12, 400
    traces = [make_trace(rng.normal(size=(horizon, 4))) for _ in range(n)]
    detector = ConformalLatentDetector(traces)

    scores = np.concatenate([detector.score(t) for t in traces])
    labels = rng.integers(0, 2, size=scores.size)
    assert roc_auc_score(labels, scores) == pytest.approx(0.5, abs=0.03)


# --- does it actually detect anything ----------------------------------------


def test_an_outlying_rollout_scores_above_the_pack():
    rng = np.random.default_rng(1)
    normal = [make_trace(rng.normal(scale=0.01, size=(5, 2))) for _ in range(9)]
    outlier = make_trace(np.full((5, 2), 50.0))
    detector = ConformalLatentDetector([*normal, outlier])

    assert detector.score(outlier).mean() > max(detector.score(t).mean() for t in normal)


def test_detects_latents_that_diverge_partway_through():
    """A rollout that departs from the pack should score higher after it departs."""
    rng = np.random.default_rng(2)
    normal = [make_trace(rng.normal(scale=0.01, size=(10, 2))) for _ in range(15)]
    drifting = np.zeros((10, 2))
    drifting[5:] = 20.0
    detector = ConformalLatentDetector([*normal, make_trace(drifting)])

    scores = detector.score(make_trace(drifting))
    assert scores[5:].mean() > scores[:5].mean()


# --- leave-one-out honesty ----------------------------------------------------


def test_a_calibration_trace_is_not_compared_against_itself():
    """Self-inclusion would inflate every p-value toward the middle.

    The single most extreme rollout of n must land at p = 1/n exactly. Counting
    itself would give 2/(n+1) instead.
    """
    rng = np.random.default_rng(3)
    normal = [make_trace(rng.normal(scale=0.01, size=(4, 2))) for _ in range(3)]
    outlier = make_trace(np.full((4, 2), 99.0))
    traces = [*normal, outlier]
    detector = ConformalLatentDetector(traces)

    n = len(traces)
    assert np.allclose(detector.score(outlier), 1.0 - 1.0 / n)


def test_an_unregistered_trace_is_scored_against_the_whole_calibration_set():
    """Unlike PrecomputedDetector, a fresh trace is scored rather than rejected."""
    rng = np.random.default_rng(4)
    traces = [make_trace(rng.normal(size=(5, 2))) for _ in range(8)]
    detector = ConformalLatentDetector(traces)

    fresh = make_trace(np.full((5, 2), 30.0))
    scores = detector.score(fresh)
    assert scores.shape == (5,)
    assert scores.mean() > 0.5


def test_zero_variance_dimensions_do_not_produce_nan():
    """A latent dimension that never varies carries no signal, not a divide error."""
    latents = np.zeros((6, 3))
    latents[:, 0] = np.arange(6)  # only one dim varies, and identically per trace
    traces = [make_trace(latents.copy()) for _ in range(5)]
    scores = ConformalLatentDetector(traces).score(traces[0])
    assert np.all(np.isfinite(scores))


# --- discipline ---------------------------------------------------------------


def test_never_reads_the_divergence_label():
    """The label it predicts must not reach it, even though PairedTrace has it."""
    rng = np.random.default_rng(5)
    latents = [rng.normal(size=(6, 2)) for _ in range(5)]
    quiet = [make_trace(x, divergence=np.zeros(6)) for x in latents]
    loud = [make_trace(x, divergence=np.ones(6) * 999) for x in latents]

    a = np.stack([ConformalLatentDetector(quiet).score(t) for t in quiet])
    b = np.stack([ConformalLatentDetector(loud).score(t) for t in loud])
    assert np.array_equal(a, b)


def test_is_deterministic():
    rng = np.random.default_rng(6)
    traces = [make_trace(rng.normal(size=(7, 3))) for _ in range(6)]
    first = np.stack([ConformalLatentDetector(traces).score(t) for t in traces])
    second = np.stack([ConformalLatentDetector(traces).score(t) for t in traces])
    assert np.array_equal(first, second)


def test_cost_reflects_that_sophistication_here_is_statistical_not_computational():
    """It reads stored latents. No extra model rollouts, so no ensemble premium.

    That makes it the fairest possible test of the Phase 1 claim: a sophisticated
    method competing with the cheap baselines at genuinely matched cost.
    """
    assert ConformalLatentDetector.relative_cost == 0.01
