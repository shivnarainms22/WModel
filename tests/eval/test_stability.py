import numpy as np
import pytest

from wmfd.eval.compare import Cell
from wmfd.eval.stability import (
    SeedOrigin,
    assert_grid_is_non_vacuous,
    axis_ranges,
    best_competitor_at_cell,
    derive_seed,
    fitting_range,
    margin_at_cell,
    two_level_budget,
)

from .test_compare import COSTS
from .test_compare import _sweep as _sweep_priced

# `_row` prices every detector from a cost table, and test_compare.py's never
# needed the learned detectors. Pass our own mapping rather than mutating the
# shared one: a module-level `setdefault` on an imported dict couples the two
# test modules through import order, so a later assertion on `COSTS` would fail
# only when both files run together and the cause would be three files away.
# The values are inert here -- `margin_at_cell` never reads `relative_cost`.
_COSTS = {**COSTS, "supervised_lead": 0.01, "learned_ceiling": 0.01}


def _sweep(scores_by_cell, pairs_by_cell=None):
    """`test_compare._sweep`, priced for the learned detectors as well."""
    return _sweep_priced(scores_by_cell, pairs_by_cell, costs=_COSTS)


def test_seed_comes_from_the_dir_name_when_provenance_lacks_it():
    assert derive_seed("gate_cartpole_swingup_s0", {}) == SeedOrigin(0, "dirname")


def test_provenance_is_preferred_as_the_source_when_present_and_agreeing():
    assert derive_seed("gate_walker_walk_s1", {"seed": 1}) == SeedOrigin(1, "provenance")


def test_a_disagreeing_seed_is_an_error_not_a_preference():
    with pytest.raises(ValueError, match="disagree"):
        derive_seed("gate_walker_walk_s1", {"seed": 2})


def test_a_run_dir_without_a_seed_suffix_is_rejected():
    with pytest.raises(ValueError, match="seed suffix"):
        derive_seed("gate_walker_walk", {})


def test_margin_is_measured_against_the_best_non_oracle_competitor():
    rows = _sweep(
        {
            (1.0, 5): {
                "supervised_lead": 0.80,
                "reconstruction_error": 0.70,
                "step_index": 0.50,
                "learned_ceiling": 0.95,
            }
        }
    )
    assert margin_at_cell(rows, Cell(tau=1.0, lead_time=5)) == pytest.approx(0.10)


def test_the_oracle_is_excluded_even_when_it_wins():
    """learned_ceiling is fitted on its own labels; ranking it as a competitor
    would understate the margin against anything deployable."""
    rows = _sweep({(1.0, 5): {"supervised_lead": 0.80, "learned_ceiling": 0.99}})
    with pytest.raises(ValueError, match="no non-oracle competitor"):
        margin_at_cell(rows, Cell(tau=1.0, lead_time=5))


def test_a_negative_margin_is_reported_not_clamped():
    rows = _sweep({(1.0, 5): {"supervised_lead": 0.60, "latent_drift": 0.75}})
    assert margin_at_cell(rows, Cell(tau=1.0, lead_time=5)) == pytest.approx(-0.15)


def test_an_undefined_competitor_cell_is_skipped_not_treated_as_zero():
    rows = _sweep(
        {
            (1.0, 5): {
                "supervised_lead": 0.80,
                "latent_drift": float("nan"),
                "motion_energy": 0.70,
            }
        }
    )
    assert margin_at_cell(rows, Cell(tau=1.0, lead_time=5)) == pytest.approx(0.10)


def test_a_missing_target_is_an_error():
    rows = _sweep({(1.0, 5): {"latent_drift": 0.70}})
    with pytest.raises(KeyError, match="supervised_lead"):
        margin_at_cell(rows, Cell(tau=1.0, lead_time=5))


def test_best_competitor_at_cell_is_the_row_margin_at_cell_subtracts():
    """Fix 1: `margin_at_cell` and `scripts/stability.py`'s `competitor_best`
    share this one helper now. Pin that the row it returns is exactly the row
    whose `auroc_ci_low` produces the margin, so the two can never diverge."""
    rows = _sweep(
        {
            (1.0, 5): {
                "supervised_lead": 0.80,
                "reconstruction_error": 0.70,
                "step_index": 0.50,
                "learned_ceiling": 0.95,
            }
        }
    )
    cell = Cell(tau=1.0, lead_time=5)
    best = best_competitor_at_cell(rows, cell)
    assert best.detector == "reconstruction_error"
    assert best.auroc_ci_low == pytest.approx(0.70)

    by_name = {r.detector: r for r in rows if r.tau == cell.tau and r.lead_time == cell.lead_time}
    expected_margin = by_name["supervised_lead"].auroc_ci_low - best.auroc_ci_low
    assert margin_at_cell(rows, cell) == pytest.approx(expected_margin)


def test_best_competitor_at_cell_excludes_the_oracle_even_when_it_wins():
    rows = _sweep({(1.0, 5): {"supervised_lead": 0.80, "learned_ceiling": 0.99}})
    with pytest.raises(ValueError, match="no non-oracle competitor"):
        best_competitor_at_cell(rows, Cell(tau=1.0, lead_time=5))


def test_identical_replicates_have_exactly_zero_spread():
    assert fitting_range([0.10, 0.10, 0.10]) == 0.0


def test_the_range_spans_min_to_max():
    assert fitting_range([0.10, 0.14, 0.12]) == pytest.approx(0.04)


def test_a_single_replicate_cannot_be_a_range():
    with pytest.raises(ValueError, match="at least two"):
        fitting_range([0.10])


def test_identical_scores_across_the_grid_are_rejected_as_vacuous():
    """The failure this exists to catch: seeds not wired through.

    Every replicate returning the same score makes the range 0.0, which reads as
    "perfectly stable" while actually meaning nothing was varied. No stability
    claim is permitted from a grid that did not move.
    """
    scores = [np.array([1.0, 2.0]), np.array([1.0, 2.0])]
    with pytest.raises(ValueError, match="did not move"):
        assert_grid_is_non_vacuous(scores)


def test_a_grid_that_moved_passes_the_gate():
    scores = [np.array([1.0, 2.0]), np.array([1.0, 2.5])]
    assert_grid_is_non_vacuous(scores)  # does not raise


def test_the_budget_reports_fitting_against_across_seed_spread():
    budget = two_level_budget(
        {
            0: [0.10, 0.11],  # seed -> margins across the fit grid
            1: [0.20, 0.21],
            2: [0.15, 0.16],
        }
    )
    assert budget.fitting_range == pytest.approx(0.01)  # median within-seed
    assert budget.seed_range == pytest.approx(0.10)  # 0.20 - 0.10 at r0
    assert budget.fitting_dominates is False


def test_a_single_seed_task_reports_no_seed_range():
    budget = two_level_budget({0: [0.10, 0.13]})
    assert budget.seed_range is None
    assert budget.fitting_dominates is None
    # Six of ten tasks are n=1, so the single-seed branch is the common path, not
    # an edge case: its fitting range has to be right, not merely present.
    assert budget.fitting_range == pytest.approx(0.03)


def test_a_reference_only_pass_reports_no_fitting_range():
    """One replicate per seed: the fit was never varied.

    Reporting 0.0 would read as "the fit does not move" when nothing about the
    fit was varied at all -- the same conflation the seed_range None guards
    against, one level down. P3 is unanswerable here, so fitting_dominates is
    None even though there are three seeds to compare.
    """
    budget = two_level_budget({0: [0.10], 1: [0.20], 2: [0.15]})
    assert budget.fitting_range is None
    assert budget.seed_range == pytest.approx(0.10)
    assert budget.fitting_dominates is None


def test_a_mixed_pass_uses_only_the_seeds_that_have_a_grid():
    """A resumed sweep can leave some seeds at one replicate and others at more.

    The median must be taken over the seeds that actually carry a grid, not over
    a zero injected for the ones that do not.
    """
    budget = two_level_budget({0: [0.10, 0.14], 1: [0.20], 2: [0.15, 0.17]})
    assert budget.fitting_range == pytest.approx(0.03)
    assert budget.seed_range == pytest.approx(0.10)
    assert budget.fitting_dominates is False


def _rep(fold_seed, tree_seed, margin):
    return {"fold_seed": fold_seed, "tree_seed": tree_seed, "margin": margin}


def test_axis_ranges_measures_each_axis_with_the_other_held_fixed():
    """A 2x2 grid. The tree axis is the spread within a fixed fold_seed."""
    reps = [
        _rep(None, 0, 0.100),
        _rep(None, 1, 0.104),
        _rep(0, 0, 0.130),
        _rep(0, 1, 0.132),
    ]
    ranges = axis_ranges(reps)
    # tree: |0.100-0.104| = 0.004 and |0.130-0.132| = 0.002 -> worst 0.004
    assert ranges.tree == pytest.approx(0.004)
    # fold: |0.100-0.130| = 0.030 and |0.104-0.132| = 0.028 -> worst 0.030
    assert ranges.fold == pytest.approx(0.030)


def test_an_axis_that_was_not_varied_is_none_not_zero():
    """Holding tree_seed fixed leaves nothing to measure on that axis.

    Zero would claim the tree seed does not move the fit, when in fact it was
    never given the chance -- and below ~10k rows per fold it genuinely cannot,
    so the two readings need to stay distinguishable.
    """
    ranges = axis_ranges([_rep(None, 0, 0.10), _rep(0, 0, 0.13)])
    assert ranges.tree is None
    assert ranges.fold == pytest.approx(0.03)


def test_a_single_replicate_varies_neither_axis():
    ranges = axis_ranges([_rep(None, 0, 0.10)])
    assert ranges.tree is None
    assert ranges.fold is None


def test_axis_ranges_takes_the_worst_group_not_the_median():
    """Regression: median-of-two cannot distinguish the axes on a 2x2 grid.

    These are the real margins from `walker_walk_s0`. With a median the two axes
    came out identical (0.008298 each), because |a-b|+|c-d| and |a-c|+|b-d| are
    both b+c-a-d -- an algebraic identity, not a coincidence. That masked a
    0.0165 tree-seed swing behind a comfortable-looking 0.0083 and let a
    registered prediction read HELD when it was violated.
    """
    reps = [
        _rep(None, 0, 0.016076),
        _rep(None, 1, 0.032614),
        _rep(0, 0, 0.028210),
        _rep(0, 1, 0.028152),
    ]
    ranges = axis_ranges(reps)
    assert ranges.tree == pytest.approx(0.016538, abs=1e-6)
    assert ranges.fold == pytest.approx(0.012134, abs=1e-6)
    # The defect being guarded against: these must NOT be equal.
    assert ranges.tree != pytest.approx(ranges.fold, abs=1e-9)
