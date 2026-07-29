import numpy as np
import pytest

from wmfd.detectors.precomputed import PrecomputedDetector
from wmfd.protocols import Detector
from wmfd.rollout.paired import paired_rollout
from wmfd.testing.stub import StubEnv, StubWorldModel


def _traces(n=3, horizon=6):
    return [
        paired_rollout(
            StubEnv(dim=3),
            StubWorldModel(dim=3, drift_start=3, drift_rate=0.3),
            horizon=horizon,
            seed=s,
        )
        for s in range(n)
    ]


def test_satisfies_detector_protocol():
    traces = _traces()
    scores = [np.arange(len(t), dtype=float) for t in traces]
    det = PrecomputedDetector("x", 5.0, traces, scores)
    assert isinstance(det, Detector)


def test_returns_the_score_registered_for_each_trace():
    traces = _traces()
    scores = [np.full(len(t), float(i)) for i, t in enumerate(traces)]
    det = PrecomputedDetector("x", 5.0, traces, scores)
    for i, trace in enumerate(traces):
        assert np.allclose(det.score(trace), float(i))


def test_reports_the_declared_cost():
    traces = _traces()
    scores = [np.zeros(len(t)) for t in traces]
    assert PrecomputedDetector("x", 5.0, traces, scores).relative_cost == 5.0


def test_unregistered_trace_raises_rather_than_returning_zeros():
    """Silently scoring an unknown trace would corrupt the sweep invisibly."""
    traces = _traces()
    scores = [np.zeros(len(t)) for t in traces]
    det = PrecomputedDetector("x", 5.0, traces, scores)
    stranger = _traces(n=1, horizon=6)[0]
    with pytest.raises(KeyError, match="not registered"):
        det.score(stranger)


def test_rejects_length_mismatch_between_traces_and_scores():
    traces = _traces()
    with pytest.raises(ValueError, match="length"):
        PrecomputedDetector("x", 1.0, traces, [np.zeros(6)])


def test_rejects_score_array_of_wrong_length():
    traces = _traces(n=1, horizon=6)
    with pytest.raises(ValueError, match="score length"):
        PrecomputedDetector("x", 1.0, traces, [np.zeros(3)])


def test_rejects_non_positive_cost():
    traces = _traces(n=1)
    with pytest.raises(ValueError, match="positive"):
        PrecomputedDetector("x", 0.0, traces, [np.zeros(len(traces[0]))])


def test_holds_trace_references_so_identity_keys_stay_valid():
    """Keying by identity is only safe if the detector keeps the traces alive."""
    traces = _traces()
    scores = [np.zeros(len(t)) for t in traces]
    det = PrecomputedDetector("x", 1.0, traces, scores)
    kept = det.traces
    del traces
    assert len(kept) == 3
    assert np.allclose(det.score(kept[0]), 0.0)


def test_integrates_with_the_sweep_harness():
    from wmfd.eval.harness import evaluate_detectors

    traces = _traces(n=8, horizon=20)
    scores = [np.arange(len(t), dtype=float) for t in traces]
    det = PrecomputedDetector("ensemble", 5.0, traces, scores)
    results = evaluate_detectors(traces, [det], taus=[0.2], lead_times=[5], persistence=2)
    assert len(results) == 1
    assert results[0].detector == "ensemble"
    assert results[0].relative_cost == 5.0
