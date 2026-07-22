"""The spine, exercised end to end against known-answer stubs.

If the harness cannot recover a divergence onset that was injected on purpose,
it will not recover a real one.
"""

import numpy as np
import pytest

from wmfd.detectors.trivial import ReconstructionErrorDetector, StepIndexDetector
from wmfd.divergence.onset import find_onset
from wmfd.eval.cost import CostBudget, matched_sample_count
from wmfd.eval.leadtime import leadtime_auroc
from wmfd.rollout.paired import paired_rollout
from wmfd.testing.stub import StubEnv, StubWorldModel


def _make_traces(
    n: int, drift_start: int | None, drift_rate: float, recon_scale: float = 0.0
):
    """`recon_scale` defaults to 0 so that a non-drifting model diverges nowhere.

    A lossy decoder produces divergence on its own, which would defeat the
    never-diverges tests below. Only opt in where reconstruction error is the
    signal under test.
    """
    return [
        paired_rollout(
            StubEnv(dim=3),
            StubWorldModel(
                dim=3,
                drift_start=drift_start,
                drift_rate=drift_rate,
                recon_scale=recon_scale,
            ),
            horizon=20,
            seed=s,
        )
        for s in range(n)
    ]


def test_detector_beats_chance_on_injected_drift():
    traces = _make_traces(20, drift_start=10, drift_rate=0.4, recon_scale=0.05)
    onsets = [find_onset(t.divergence, tau=0.2, persistence=2) for t in traces]
    scores = [ReconstructionErrorDetector().score(t) for t in traces]
    auroc = leadtime_auroc(scores, onsets, k=5)
    assert auroc > 0.5


def test_auroc_is_nan_when_nothing_ever_diverges():
    traces = _make_traces(10, drift_start=None, drift_rate=0.0)
    onsets = [find_onset(t.divergence, tau=0.2, persistence=2) for t in traces]
    scores = [StepIndexDetector().score(t) for t in traces]
    assert np.isnan(leadtime_auroc(scores, onsets, k=5))


def test_injected_onset_is_never_earlier_than_the_injection_step():
    """The labeller must not claim divergence before the model actually drifted."""
    traces = _make_traces(10, drift_start=10, drift_rate=0.4)
    onsets = [find_onset(t.divergence, tau=0.2, persistence=2) for t in traces]
    found = [o for o in onsets if o is not None]
    assert found, "expected drift to be detected in at least one rollout"
    assert all(o >= 10 for o in found)


@pytest.mark.parametrize("tau", [0.1, 0.5, 1.0, 2.0])
def test_pipeline_runs_across_the_tau_sweep(tau):
    """Sensitivity analysis must not crash at any threshold."""
    traces = _make_traces(10, drift_start=10, drift_rate=0.4)
    onsets = [find_onset(t.divergence, tau=tau, persistence=2) for t in traces]
    scores = [StepIndexDetector().score(t) for t in traces]
    result = leadtime_auroc(scores, onsets, k=5)
    assert np.isnan(result) or 0.0 <= result <= 1.0


@pytest.mark.parametrize("k", [1, 5, 10, 25])
def test_pipeline_runs_across_all_reported_lead_times(k):
    traces = _make_traces(10, drift_start=10, drift_rate=0.4)
    onsets = [find_onset(t.divergence, tau=0.2, persistence=2) for t in traces]
    scores = [StepIndexDetector().score(t) for t in traces]
    result = leadtime_auroc(scores, onsets, k=k)
    assert np.isnan(result) or 0.0 <= result <= 1.0


def test_cost_matched_comparison_is_expressible():
    ensemble = CostBudget(name="ensemble5", relative_cost=5.0)
    cheap = CostBudget(name="step_index", relative_cost=0.0001)
    assert matched_sample_count(ensemble, cheap) > 1
