import pytest

from wmfd.eval.cost import CostBudget, matched_sample_count


def test_budget_records_relative_cost():
    b = CostBudget(name="ensemble5", relative_cost=5.0)
    assert b.relative_cost == 5.0


def test_budget_rejects_non_positive_cost():
    with pytest.raises(ValueError, match="positive"):
        CostBudget(name="bad", relative_cost=0.0)


def test_budget_rejects_negative_cost():
    with pytest.raises(ValueError, match="positive"):
        CostBudget(name="bad", relative_cost=-1.0)


def test_matched_sample_count_scales_cheap_baseline():
    """A 5x-cost detector must be compared against 5 samples of a 1x baseline."""
    expensive = CostBudget(name="ensemble5", relative_cost=5.0)
    cheap = CostBudget(name="step_index", relative_cost=1.0)
    assert matched_sample_count(expensive, cheap) == 5


def test_matched_sample_count_floors_to_at_least_one():
    cheaper = CostBudget(name="a", relative_cost=1.0)
    dearer = CostBudget(name="b", relative_cost=5.0)
    assert matched_sample_count(cheaper, dearer) == 1


def test_matched_sample_count_truncates_fractional():
    a = CostBudget(name="a", relative_cost=7.0)
    b = CostBudget(name="b", relative_cost=2.0)
    assert matched_sample_count(a, b) == 3


def test_matched_sample_count_handles_very_cheap_baseline():
    """A near-free baseline yields a large but finite sample budget."""
    expensive = CostBudget(name="ensemble5", relative_cost=5.0)
    free = CostBudget(name="step_index", relative_cost=0.0001)
    assert matched_sample_count(expensive, free) > 1


def test_budget_is_immutable():
    b = CostBudget(name="a", relative_cost=1.0)
    with pytest.raises(AttributeError):
        b.relative_cost = 2.0  # type: ignore[misc]
