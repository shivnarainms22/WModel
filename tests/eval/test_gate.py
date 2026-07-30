import numpy as np
import pytest

from wmfd.eval.gate import evaluate_gate
from wmfd.eval.harness import DetectorResult


def _cell(
    *,
    detector="ensemble_disagreement",
    auroc=0.8,
    ci_low=0.75,
    n_positive=500,
    tau=1.0,
    k=5,
):
    return DetectorResult(
        detector=detector,
        relative_cost=5.0,
        tau=tau,
        lead_time=k,
        auroc=auroc,
        auroc_ci_low=ci_low,
        auprc=0.4,
        auprc_baseline=0.02,
        n_evaluable=20000,
        n_positive=n_positive,
        n_labelled_positive=n_positive,
        n_pairs=n_positive * 1000,
        n_dropped=0,
        diverged_fraction=0.3,
    )


def test_passes_when_the_lower_bound_clears_the_threshold():
    verdict = evaluate_gate(
        [_cell(auroc=0.84, ci_low=0.81)], detector="ensemble_disagreement", threshold=0.65
    )
    assert verdict.passed
    assert verdict.best is not None
    assert verdict.best.auroc == 0.84


def test_a_thin_cell_cannot_pass_on_its_point_estimate():
    """cartpole/balance reported 0.6171 from 75 positives at a 1% divergence rate.

    The point estimate was below the bar anyway, but the same search would have
    handed back a passing number from an equally thin cell. Selection happens on
    the bound, so the width of the interval is what decides.
    """
    thin = _cell(auroc=0.72, ci_low=0.54, n_positive=75)
    verdict = evaluate_gate([thin], detector="ensemble_disagreement", threshold=0.65)
    assert not verdict.passed


def test_cells_too_thin_to_bound_are_reported_but_cannot_decide():
    verdict = evaluate_gate(
        [_cell(auroc=0.99, ci_low=0.97, n_positive=12)],
        detector="ensemble_disagreement",
        threshold=0.65,
    )
    assert not verdict.passed
    assert verdict.best is None
    assert verdict.n_reported == 1
    assert verdict.n_eligible == 0
    assert "scoreable positives" in verdict.describe()


def test_selects_the_best_bound_not_the_best_point_estimate():
    """A flashy thin cell must not outrank a solid one."""
    flashy = _cell(auroc=0.91, ci_low=0.62, n_positive=40, tau=9.0)
    solid = _cell(auroc=0.78, ci_low=0.74, n_positive=900, tau=1.0)
    verdict = evaluate_gate([flashy, solid], detector="ensemble_disagreement", threshold=0.65)
    assert verdict.passed
    assert verdict.best is not None
    assert verdict.best.tau == 1.0


def test_nan_cells_are_ignored():
    verdict = evaluate_gate(
        [_cell(auroc=float("nan"), ci_low=float("nan")), _cell(auroc=0.8, ci_low=0.7)],
        detector="ensemble_disagreement",
        threshold=0.65,
    )
    assert verdict.passed
    assert verdict.n_eligible == 1
    assert verdict.n_reported == 2


def test_only_the_named_detector_decides():
    """The gate is about one detector; a strong baseline must not satisfy it."""
    verdict = evaluate_gate(
        [_cell(detector="reconstruction_error", auroc=0.95, ci_low=0.93)],
        detector="ensemble_disagreement",
        threshold=0.65,
    )
    assert not verdict.passed
    assert verdict.n_reported == 0


def test_exactly_at_the_threshold_does_not_pass():
    verdict = evaluate_gate([_cell(ci_low=0.65)], detector="ensemble_disagreement", threshold=0.65)
    assert not verdict.passed


def test_describe_names_the_deciding_cell():
    verdict = evaluate_gate(
        [_cell(auroc=0.84, ci_low=0.81, tau=1.25, k=10)],
        detector="ensemble_disagreement",
        threshold=0.65,
    )
    text = verdict.describe()
    assert "GATE PASSED" in text
    assert "1.2500" in text and "10" in text


def test_empty_results_fail_rather_than_raise():
    verdict = evaluate_gate([], detector="ensemble_disagreement", threshold=0.65)
    assert not verdict.passed
    assert verdict.best is None


@pytest.mark.parametrize("bound", [0.6499, 0.65, 0.6501])
def test_threshold_is_strict_greater_than(bound):
    verdict = evaluate_gate([_cell(ci_low=bound)], detector="ensemble_disagreement", threshold=0.65)
    assert verdict.passed == (bound > 0.65)


def test_verdict_survives_a_sweep_of_only_nan_cells():
    verdict = evaluate_gate(
        [_cell(auroc=float("nan"), ci_low=float("nan")) for _ in range(5)],
        detector="ensemble_disagreement",
        threshold=0.65,
    )
    assert not verdict.passed
    assert np.isnan(_cell(auroc=float("nan")).auroc)
