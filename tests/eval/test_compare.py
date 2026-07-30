import numpy as np
import pytest

from wmfd.eval.compare import (
    cost_frontier,
    rank_at_cell,
    reference_cell,
    win_counts,
)
from wmfd.eval.harness import DetectorResult

COSTS = {
    "step_index": 0.0001,
    "motion_energy": 0.01,
    "latent_drift": 0.01,
    "reconstruction_error": 1.0,
    "ensemble_disagreement": 5.0,
    "sampled_disagreement": 5.0,
}


def _row(detector, *, tau, k, ci_low, n_pairs=10_000, n_positive=200):
    auroc = ci_low if np.isnan(ci_low) else min(1.0, ci_low + 0.05)
    return DetectorResult(
        detector=detector,
        relative_cost=COSTS[detector],
        tau=tau,
        lead_time=k,
        auroc=auroc,
        auroc_ci_low=ci_low,
        auprc=0.4,
        auprc_baseline=0.02,
        n_evaluable=50_000,
        n_positive=n_positive,
        n_labelled_positive=n_positive,
        n_pairs=n_pairs,
        n_dropped=0,
        diverged_fraction=0.3,
    )


def _sweep(scores_by_cell, pairs_by_cell=None):
    """scores_by_cell: {(tau, k): {detector: ci_low}}."""
    rows = []
    for (tau, k), scores in scores_by_cell.items():
        pairs = (pairs_by_cell or {}).get((tau, k), 10_000)
        rows += [_row(d, tau=tau, k=k, ci_low=v, n_pairs=pairs) for d, v in scores.items()]
    return rows


def test_reference_cell_is_the_densest_at_the_requested_lead_time():
    results = _sweep(
        {
            (1.0, 5): {"latent_drift": 0.6},
            (2.0, 5): {"latent_drift": 0.9},
            (3.0, 5): {"latent_drift": 0.7},
            (2.0, 1): {"latent_drift": 0.95},
        },
        pairs_by_cell={(1.0, 5): 500, (2.0, 5): 9000, (3.0, 5): 120, (2.0, 1): 50_000},
    )
    cell = reference_cell(results, lead_time=5)
    assert (cell.tau, cell.lead_time) == (2.0, 5)


def test_reference_cell_never_looks_at_detector_scores():
    """The rule keys on pair count, which is a function of the labels alone.

    That is what makes it pre-registered: no detector can be favoured by the
    choice of cell, because the choice cannot see any detector's performance.
    """
    layout = {(1.0, 5): {"latent_drift": 0.9}, (2.0, 5): {"latent_drift": 0.5}}
    flipped = {(1.0, 5): {"latent_drift": 0.5}, (2.0, 5): {"latent_drift": 0.9}}
    pairs = {(1.0, 5): 100, (2.0, 5): 8000}

    assert reference_cell(_sweep(layout, pairs), lead_time=5) == reference_cell(
        _sweep(flipped, pairs), lead_time=5
    )


def test_reference_cell_rejects_a_lead_time_not_in_the_sweep():
    results = _sweep({(1.0, 5): {"latent_drift": 0.6}})
    with pytest.raises(ValueError, match="lead time"):
        reference_cell(results, lead_time=99)


def test_rank_at_cell_orders_by_lower_bound_with_nan_last():
    results = _sweep(
        {
            (2.0, 5): {
                "ensemble_disagreement": 0.70,
                "latent_drift": 0.90,
                "step_index": float("nan"),
                "reconstruction_error": 0.80,
            }
        }
    )
    cell = reference_cell(results, lead_time=5)
    ranked = [r.detector for r in rank_at_cell(results, cell)]
    assert ranked == [
        "latent_drift",
        "reconstruction_error",
        "ensemble_disagreement",
        "step_index",
    ]


def test_rank_at_cell_returns_only_that_cell():
    results = _sweep(
        {(1.0, 5): {"latent_drift": 0.9}, (2.0, 5): {"latent_drift": 0.6}},
        pairs_by_cell={(1.0, 5): 10, (2.0, 5): 900},
    )
    ranked = rank_at_cell(results, reference_cell(results, lead_time=5))
    assert len(ranked) == 1
    assert ranked[0].tau == 2.0


def test_win_counts_tally_every_cell_not_just_the_best():
    """Counting wins across the whole sweep is what max-selection cannot fake."""
    results = _sweep(
        {
            (1.0, 5): {"latent_drift": 0.9, "ensemble_disagreement": 0.7},
            (2.0, 5): {"latent_drift": 0.8, "ensemble_disagreement": 0.6},
            (3.0, 5): {"latent_drift": 0.4, "ensemble_disagreement": 0.85},
        }
    )
    assert win_counts(results) == {"latent_drift": 2, "ensemble_disagreement": 1}


def test_win_counts_ignore_cells_where_nothing_is_defined():
    nan = float("nan")
    results = _sweep(
        {
            (1.0, 5): {"latent_drift": nan, "ensemble_disagreement": nan},
            (2.0, 5): {"latent_drift": 0.8, "ensemble_disagreement": 0.6},
        }
    )
    assert win_counts(results) == {"latent_drift": 1}


def test_cost_frontier_reports_the_best_available_at_or_below_each_price():
    ranked = rank_at_cell(
        _sweep(
            {
                (2.0, 5): {
                    "step_index": 0.50,
                    "latent_drift": 0.90,
                    "reconstruction_error": 0.86,
                    "ensemble_disagreement": 0.80,
                }
            }
        ),
        reference_cell(_sweep({(2.0, 5): {"step_index": 0.5}}), lead_time=5),
    )
    frontier = cost_frontier(ranked)
    by_cost = {point.cost: point for point in frontier}

    assert by_cost[0.01].detector == "latent_drift"
    # Paying 100x more buys nothing: the incumbent carries forward unchanged.
    assert by_cost[1.0].detector == "latent_drift"
    assert by_cost[5.0].detector == "latent_drift"
    assert by_cost[0.01].improved is True
    assert by_cost[5.0].improved is False


def test_cost_frontier_marks_a_tier_that_actually_earns_its_price():
    ranked = rank_at_cell(
        _sweep(
            {
                (2.0, 5): {
                    "latent_drift": 0.55,
                    "reconstruction_error": 0.53,
                    "ensemble_disagreement": 0.68,
                }
            }
        ),
        reference_cell(_sweep({(2.0, 5): {"latent_drift": 0.5}}), lead_time=5),
    )
    by_cost = {point.cost: point for point in cost_frontier(ranked)}
    assert by_cost[5.0].detector == "ensemble_disagreement"
    assert by_cost[5.0].improved is True


def test_cost_frontier_is_empty_when_nothing_is_defined():
    nan = float("nan")
    ranked = rank_at_cell(
        _sweep({(2.0, 5): {"latent_drift": nan}}),
        reference_cell(_sweep({(2.0, 5): {"latent_drift": nan}}), lead_time=5),
    )
    assert cost_frontier(ranked) == []
