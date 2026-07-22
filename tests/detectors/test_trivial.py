import numpy as np
import pytest

from wmfd.detectors.trivial import (
    LatentDriftDetector,
    MotionEnergyDetector,
    ReconstructionErrorDetector,
    StepIndexDetector,
)
from wmfd.rollout.paired import paired_rollout
from wmfd.testing.stub import StubEnv, StubWorldModel

ALL_DETECTORS = [
    StepIndexDetector(),
    MotionEnergyDetector(),
    LatentDriftDetector(),
    ReconstructionErrorDetector(),
]


@pytest.fixture
def trace():
    # recon_scale > 0 makes decoding lossy, so reconstruction error is a live signal.
    return paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=5, drift_rate=0.3, recon_scale=0.05),
        horizon=12,
        seed=0,
    )


def test_step_index_scores_increase_monotonically(trace):
    scores = StepIndexDetector().score(trace)
    assert scores.size == len(trace)
    assert np.all(np.diff(scores) > 0)


def test_step_index_is_effectively_free(trace):
    assert StepIndexDetector().relative_cost < 0.01


def test_motion_energy_is_zero_at_first_step(trace):
    scores = MotionEnergyDetector().score(trace)
    assert scores.size == len(trace)
    assert scores[0] == pytest.approx(0.0)


def test_latent_drift_is_zero_at_first_step(trace):
    scores = LatentDriftDetector().score(trace)
    assert scores[0] == pytest.approx(0.0)


def test_latent_drift_grows_as_latents_leave_the_origin(trace):
    scores = LatentDriftDetector().score(trace)
    assert scores[-1] > scores[1]


def test_reconstruction_error_rises_after_drift(trace):
    """Drift pushes latents to larger magnitude, so round-trip error grows."""
    scores = ReconstructionErrorDetector().score(trace)
    assert scores[:5].mean() < scores[6:].mean()


def test_reconstruction_error_is_zero_for_a_lossless_model():
    lossless = paired_rollout(
        StubEnv(dim=3), StubWorldModel(dim=3, recon_scale=0.0), horizon=6, seed=0
    )
    assert np.allclose(ReconstructionErrorDetector().score(lossless), 0.0)


def test_all_detectors_return_finite_scores_of_correct_length(trace):
    for det in ALL_DETECTORS:
        s = det.score(trace)
        assert s.size == len(trace), det.name
        assert np.all(np.isfinite(s)), det.name


def test_all_detectors_handle_single_step_trace():
    t = paired_rollout(StubEnv(dim=3), StubWorldModel(dim=3), horizon=1, seed=0)
    for det in ALL_DETECTORS:
        assert det.score(t).size == 1, det.name


def test_all_detectors_declare_positive_cost():
    for det in ALL_DETECTORS:
        assert det.relative_cost > 0, det.name


def test_detector_names_are_unique():
    names = [d.name for d in ALL_DETECTORS]
    assert len(names) == len(set(names))


def test_no_detector_reads_the_divergence_label():
    """Guards the leak that would make every result meaningless.

    Handing detectors an object that genuinely lacks `divergence` and
    `real_states` proves they never touch them. A source grep would be fooled by
    the words appearing in a docstring, and would miss dynamic access.
    """

    class LabelFreeTrace:
        """Exactly the Trace protocol surface — nothing more."""

        def __init__(self, source):
            self.imagined_states = source.imagined_states
            self.latents = source.latents
            self.actions = source.actions
            self.recon_error = source.recon_error

        def __len__(self):
            return self.imagined_states.shape[0]

    full = paired_rollout(
        StubEnv(dim=3),
        StubWorldModel(dim=3, drift_start=5, drift_rate=0.3, recon_scale=0.05),
        horizon=12,
        seed=0,
    )
    stripped = LabelFreeTrace(full)
    assert not hasattr(stripped, "divergence")
    assert not hasattr(stripped, "real_states")

    for det in ALL_DETECTORS:
        scores = det.score(stripped)
        assert scores.size == len(stripped), det.name
        assert np.allclose(scores, det.score(full)), det.name
