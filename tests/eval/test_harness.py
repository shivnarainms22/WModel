import numpy as np
import pytest

from wmfd.detectors.trivial import ReconstructionErrorDetector, StepIndexDetector
from wmfd.eval.harness import DetectorResult, evaluate_detectors, format_results
from wmfd.rollout.paired import paired_rollout
from wmfd.testing.stub import StubEnv, StubWorldModel


def _traces(n=10, drift_start=10, drift_rate=0.4, recon_scale=0.05, horizon=20):
    return [
        paired_rollout(
            StubEnv(dim=3),
            StubWorldModel(
                dim=3,
                drift_start=drift_start,
                drift_rate=drift_rate,
                recon_scale=recon_scale,
            ),
            horizon=horizon,
            seed=s,
        )
        for s in range(n)
    ]


DETECTORS = [StepIndexDetector(), ReconstructionErrorDetector()]


def test_returns_one_row_per_detector_tau_and_lead_time():
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.2, 0.5], lead_times=[1, 5], persistence=2
    )
    assert len(results) == 2 * 2 * 2


def test_rows_carry_the_settings_that_produced_them():
    """Every number must name its tau and lead time, or it is unreportable."""
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2
    )
    for row in results:
        assert isinstance(row, DetectorResult)
        assert row.tau == 0.2
        assert row.lead_time == 5
        assert row.detector in {d.name for d in DETECTORS}


def test_relative_cost_is_reported_alongside_accuracy():
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2
    )
    by_name = {r.detector: r for r in results}
    assert by_name["step_index"].relative_cost < by_name["reconstruction_error"].relative_cost


def test_auroc_is_within_range_or_nan():
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.1, 0.5, 2.0], lead_times=[1, 5, 25], persistence=2
    )
    for row in results:
        assert np.isnan(row.auroc) or 0.0 <= row.auroc <= 1.0


def test_reports_nan_when_nothing_diverges_rather_than_omitting_the_row():
    """A NaN is a result. Dropping the row would hide the sweep's coverage."""
    results = evaluate_detectors(
        _traces(drift_start=None, drift_rate=0.0, recon_scale=0.0),
        DETECTORS,
        taus=[0.5],
        lead_times=[5],
        persistence=2,
    )
    assert len(results) == 2
    assert all(np.isnan(r.auroc) for r in results)


def test_counts_positives_and_evaluable_steps():
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2
    )
    for row in results:
        assert row.n_evaluable > 0
        assert 0 <= row.n_positive <= row.n_evaluable


def test_diverged_fraction_is_reported():
    """How many rollouts diverged at this tau is needed to read the AUROC."""
    results = evaluate_detectors(
        _traces(n=10), DETECTORS, taus=[0.2], lead_times=[5], persistence=2
    )
    assert all(0.0 <= r.diverged_fraction <= 1.0 for r in results)


def test_higher_tau_diverges_less_often():
    low = evaluate_detectors(_traces(), DETECTORS, taus=[0.1], lead_times=[5], persistence=2)
    high = evaluate_detectors(_traces(), DETECTORS, taus=[5.0], lead_times=[5], persistence=2)
    assert high[0].diverged_fraction <= low[0].diverged_fraction


def test_results_are_deterministic():
    traces = _traces()
    a = evaluate_detectors(traces, DETECTORS, taus=[0.2], lead_times=[5], persistence=2)
    b = evaluate_detectors(traces, DETECTORS, taus=[0.2], lead_times=[5], persistence=2)
    assert [r.auroc for r in a] == [r.auroc for r in b]


def test_rejects_empty_traces():
    with pytest.raises(ValueError, match="traces"):
        evaluate_detectors([], DETECTORS, taus=[0.2], lead_times=[5], persistence=2)


def test_rejects_empty_detectors():
    with pytest.raises(ValueError, match="detectors"):
        evaluate_detectors(_traces(), [], taus=[0.2], lead_times=[5], persistence=2)


def test_rejects_empty_sweep():
    with pytest.raises(ValueError, match="taus"):
        evaluate_detectors(_traces(), DETECTORS, taus=[], lead_times=[5], persistence=2)


def test_format_results_renders_every_row():
    results = evaluate_detectors(
        _traces(), DETECTORS, taus=[0.2], lead_times=[1, 5], persistence=2
    )
    table = format_results(results)
    assert table.count("\n") >= len(results)
    for row in results:
        assert row.detector in table


def test_format_results_shows_nan_explicitly():
    results = evaluate_detectors(
        _traces(drift_start=None, drift_rate=0.0, recon_scale=0.0),
        DETECTORS,
        taus=[0.5],
        lead_times=[5],
        persistence=2,
    )
    assert "nan" in format_results(results).lower()


def test_format_results_handles_no_rows():
    assert isinstance(format_results([]), str)
