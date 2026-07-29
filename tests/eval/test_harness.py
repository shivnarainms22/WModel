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


def _varied_traces(n=12, horizon=20, drift_starts=(4, 7, 10, 13, None)):
    """Traces whose onsets are staggered across rollouts.

    `StubWorldModel` drift is added on top of the action, so divergence is
    identical for every rollout sharing a `drift_start` -- and identical onsets
    leave every timestep stratum single-class, making the AUROC undefined. Real
    rollouts diverge at different moments; these do too.
    """
    return [
        paired_rollout(
            StubEnv(dim=3),
            StubWorldModel(
                dim=3,
                drift_start=drift_starts[s % len(drift_starts)],
                drift_rate=0.4,
                recon_scale=0.05,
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
    results = evaluate_detectors(_traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2)
    for row in results:
        assert isinstance(row, DetectorResult)
        assert row.tau == 0.2
        assert row.lead_time == 5
        assert row.detector in {d.name for d in DETECTORS}


def test_relative_cost_is_reported_alongside_accuracy():
    results = evaluate_detectors(_traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2)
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
    results = evaluate_detectors(_traces(), DETECTORS, taus=[0.2], lead_times=[5], persistence=2)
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
    results = evaluate_detectors(_traces(), DETECTORS, taus=[0.2], lead_times=[1, 5], persistence=2)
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


def test_reports_the_comparable_pair_count():
    """AUROC without its pair count hides how little some cells rest on."""
    results = evaluate_detectors(
        _varied_traces(), DETECTORS, taus=[0.5], lead_times=[5], persistence=2
    )
    for row in results:
        assert row.n_pairs > 0
        # every comparison is one positive against one negative
        assert row.n_pairs <= row.n_positive * row.n_evaluable


def test_reports_traces_dropped_for_immediate_divergence():
    """A rollout diverging at step 0 has no pre-onset window and is excluded.

    It still counts toward diverged_fraction, so without this field the
    'diverged' column describes a different population than the AUROC beside it.
    """
    immediate = _traces(n=6, drift_start=0, drift_rate=0.4, horizon=20)
    later = _traces(n=6, drift_start=10, drift_rate=0.4, horizon=20)
    results = evaluate_detectors(
        [*immediate, *later], DETECTORS, taus=[0.2], lead_times=[5], persistence=2
    )
    for row in results:
        assert row.n_dropped == 6
        assert row.diverged_fraction == 1.0  # all twelve did diverge


def test_no_traces_dropped_when_every_onset_leaves_a_window():
    results = evaluate_detectors(
        _varied_traces(), DETECTORS, taus=[0.5], lead_times=[5], persistence=2
    )
    assert all(row.n_dropped == 0 for row in results)


def test_confidence_bound_sits_below_the_point_estimate():
    results = evaluate_detectors(
        _varied_traces(), DETECTORS, taus=[0.5], lead_times=[5], persistence=2
    )
    scored = [r for r in results if not np.isnan(r.auroc)]
    assert scored, "fixture must produce at least one defined AUROC"
    for row in scored:
        assert row.auroc_ci_low < row.auroc


def test_confidence_bound_is_nan_when_auroc_is():
    results = evaluate_detectors(
        _traces(drift_start=None, drift_rate=0.0, recon_scale=0.0),
        DETECTORS,
        taus=[0.5],
        lead_times=[5],
        persistence=2,
    )
    assert all(np.isnan(r.auroc_ci_low) for r in results)


def test_clock_only_detector_scores_chance_through_the_sweep():
    """The null, end to end. step_index knows nothing and must measure nothing.

    The integration-level guard for the confound that invalidated the first
    production sweep, where this baseline read 0.3901 on cartpole/swingup.
    """
    results = evaluate_detectors(
        _varied_traces(n=20), DETECTORS, taus=[0.5, 2.0], lead_times=[1, 5], persistence=2
    )
    clock = [r for r in results if r.detector == "step_index" and not np.isnan(r.auroc)]
    assert clock, "fixture must produce at least one defined cell"
    for row in clock:
        assert row.auroc == pytest.approx(0.5)
