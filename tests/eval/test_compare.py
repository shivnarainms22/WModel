import dataclasses
import json
import pathlib

import numpy as np
import pytest

from wmfd.eval.compare import (
    aggregate_by_task,
    cost_frontier,
    find_results_file,
    load_run,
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


def _row(detector, *, tau, k, ci_low, n_pairs=10_000, n_positive=200, costs=COSTS):
    # `costs` is a parameter rather than a straight `COSTS` lookup so that a test
    # needing a detector this table does not price can pass its own mapping.
    # Mutating the shared dict instead would couple test modules through import
    # order, and the resulting failure would surface far from its cause.
    auroc = ci_low if np.isnan(ci_low) else min(1.0, ci_low + 0.05)
    return DetectorResult(
        detector=detector,
        relative_cost=costs[detector],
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


def _sweep(scores_by_cell, pairs_by_cell=None, costs=COSTS):
    """scores_by_cell: {(tau, k): {detector: ci_low}}."""
    rows = []
    for (tau, k), scores in scores_by_cell.items():
        pairs = (pairs_by_cell or {}).get((tau, k), 10_000)
        rows += [
            _row(d, tau=tau, k=k, ci_low=v, n_pairs=pairs, costs=costs) for d, v in scores.items()
        ]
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


def _payload(rows, **provenance):
    return {
        "provenance": {"domain": "cartpole", "task": "swingup", **provenance},
        "results": [dataclasses.asdict(r) for r in rows],
    }


def test_load_run_reads_a_current_file(tmp_path):
    rows = _sweep({(2.0, 5): {"latent_drift": 0.9}})
    path = tmp_path / "results.json"
    path.write_text(json.dumps(_payload(rows)), encoding="utf-8")

    run = load_run(path)
    assert run.backfilled == ()
    assert run.results[0].auprc == pytest.approx(0.4)


def test_load_run_tolerates_a_file_written_before_auprc_existed(tmp_path):
    """Adding a required field must not orphan every run already on disk.

    This is exactly how the first AUPRC-aware comparison failed against the
    four runs it was written to analyse.
    """
    payload = _payload(_sweep({(2.0, 5): {"latent_drift": 0.9}}))
    for row in payload["results"]:
        del row["auprc"]
        del row["auprc_baseline"]
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    run = load_run(path)
    assert run.backfilled == ("auprc", "auprc_baseline")
    assert np.isnan(run.results[0].auprc)
    assert run.results[0].auroc_ci_low == pytest.approx(0.9)


def test_load_run_rejects_a_file_missing_something_unfillable(tmp_path):
    payload = _payload(_sweep({(2.0, 5): {"latent_drift": 0.9}}))
    for row in payload["results"]:
        del row["n_pairs"]
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="n_pairs"):
        load_run(path)


def test_load_run_rejects_a_bare_list_from_before_provenance(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(json.dumps([{"detector": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="predates provenance"):
        load_run(path)


def test_find_results_file_prefers_a_rescore_over_the_original(tmp_path):
    """A rescore is by definition at least as current as the run it came from."""
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    (tmp_path / "rescored.json").write_text("{}", encoding="utf-8")
    assert find_results_file(tmp_path).name == "rescored.json"


def test_find_results_file_falls_back_to_the_original(tmp_path):
    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    assert find_results_file(tmp_path).name == "results.json"


def test_find_results_file_ignores_a_directory_without_results(tmp_path):
    assert find_results_file(tmp_path) is None


def test_find_results_file_ignores_a_non_json_file(tmp_path):
    """Globbing a results dir also catches the job logs copied beside it."""
    log = tmp_path / "gate_8824211_0.log"
    log.write_text("not json", encoding="utf-8")
    assert find_results_file(log) is None


def _run(seed, scores_by_cell, pairs_by_cell=None, task="swingup"):
    from wmfd.eval.compare import LoadedRun

    return LoadedRun(
        results=_sweep(scores_by_cell, pairs_by_cell),
        provenance={"domain": "cartpole", "task": task, "seed": seed},
        path=pathlib.Path(f"gate_cartpole_{task}_s{seed}/results.json"),
        backfilled=(),
    )


def test_aggregate_groups_replications_of_the_same_task():
    runs = [
        _run(0, {(2.0, 5): {"reconstruction_error": 0.77, "ensemble_disagreement": 0.52}}),
        _run(1, {(2.0, 5): {"reconstruction_error": 0.78, "ensemble_disagreement": 0.53}}),
    ]
    summary = aggregate_by_task(runs)
    assert list(summary) == ["cartpole/swingup"]
    by_name = {d.detector: d for d in summary["cartpole/swingup"]}
    assert by_name["reconstruction_error"].n_seeds == 2
    assert by_name["reconstruction_error"].mean_ci_low == pytest.approx(0.775)
    assert by_name["reconstruction_error"].min_ci_low == pytest.approx(0.77)
    assert by_name["reconstruction_error"].max_ci_low == pytest.approx(0.78)


def test_aggregate_counts_how_many_seeds_each_detector_wins():
    """The claim is 'the same detector wins every replication', so count it."""
    runs = [
        _run(0, {(2.0, 5): {"reconstruction_error": 0.77, "latent_drift": 0.60}}),
        _run(1, {(2.0, 5): {"reconstruction_error": 0.78, "latent_drift": 0.59}}),
        _run(2, {(2.0, 5): {"reconstruction_error": 0.55, "latent_drift": 0.61}}),
    ]
    by_name = {d.detector: d for d in aggregate_by_task(runs)["cartpole/swingup"]}
    assert by_name["reconstruction_error"].wins == 2
    assert by_name["latent_drift"].wins == 1


def test_aggregate_keeps_tasks_apart():
    runs = [
        _run(0, {(2.0, 5): {"latent_drift": 0.6}}, task="swingup"),
        _run(0, {(2.0, 5): {"latent_drift": 0.9}}, task="balance"),
    ]
    assert set(aggregate_by_task(runs)) == {"cartpole/swingup", "cartpole/balance"}


def test_aggregate_orders_by_mean_so_the_winner_reads_first():
    runs = [
        _run(0, {(2.0, 5): {"ensemble_disagreement": 0.52, "reconstruction_error": 0.77}}),
    ]
    ordered = [d.detector for d in aggregate_by_task(runs)["cartpole/swingup"]]
    assert ordered[0] == "reconstruction_error"


def test_top_cost_tier_verdict_is_reported_per_seed():
    """'Does 5x buy anything' must be answered once per replication, not pooled."""
    cheap_wins = {(2.0, 5): {"latent_drift": 0.90, "ensemble_disagreement": 0.80}}
    dear_wins = {(2.0, 5): {"latent_drift": 0.55, "ensemble_disagreement": 0.68}}
    runs = [_run(0, cheap_wins), _run(1, cheap_wins), _run(2, dear_wins)]
    assert aggregate_by_task(runs)["cartpole/swingup"][0].top_tier_earns_its_cost == 1
