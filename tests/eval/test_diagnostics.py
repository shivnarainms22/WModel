import numpy as np
import pytest

from wmfd.eval.diagnostics import (
    across_rollout_spread,
    rank_correlation,
    spread_ratio,
    step_controlled_spearman,
)


def test_perfect_ordering_within_every_step():
    labels = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    assert step_controlled_spearman(labels.copy(), labels) == pytest.approx(1.0)


def test_perfectly_inverted_ordering():
    labels = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    assert step_controlled_spearman(-labels, labels) == pytest.approx(-1.0)


def test_a_signal_that_is_only_the_step_index_correlates_with_nothing():
    """The null this whole module exists for.

    `step_index` is identical across rollouts, so it cannot order them. Pooled
    across steps it would look strongly predictive, because divergence grows with
    time too. Step-controlled, it must vanish rather than report that confound.
    """
    rng = np.random.default_rng(0)
    clock = np.tile(np.arange(6, dtype=float), (20, 1))
    labels = clock + rng.normal(size=(20, 6))
    assert np.isnan(step_controlled_spearman(clock, labels))


def test_pooled_correlation_would_have_been_confounded():
    """Demonstrates the confound the step-controlled form avoids."""
    rng = np.random.default_rng(1)
    clock = np.tile(np.arange(6, dtype=float), (20, 1))
    labels = clock + rng.normal(size=(20, 6))
    pooled = np.corrcoef(clock.ravel(), labels.ravel())[0, 1]
    assert pooled > 0.7  # strongly "predictive" purely through time
    assert np.isnan(step_controlled_spearman(clock, labels))


def test_uninformative_signal_scores_near_zero():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(300, 8))
    labels = rng.normal(size=(300, 8))
    assert step_controlled_spearman(scores, labels) == pytest.approx(0.0, abs=0.05)


def test_ties_do_not_depend_on_input_order():
    scores = np.array([[1.0], [1.0], [1.0], [2.0]])
    labels = np.array([[5.0], [6.0], [7.0], [8.0]])
    a = step_controlled_spearman(scores, labels)
    order = [2, 0, 3, 1]
    b = step_controlled_spearman(scores[order], labels[order])
    assert a == pytest.approx(b)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        step_controlled_spearman(np.zeros((3, 2)), np.zeros((3, 3)))


def test_rejects_one_dimensional_input():
    with pytest.raises(ValueError, match="n_rollouts"):
        step_controlled_spearman(np.zeros(4), np.zeros(4))


def test_rejects_a_single_rollout():
    with pytest.raises(ValueError, match="at least 2"):
        step_controlled_spearman(np.zeros((1, 4)), np.zeros((1, 4)))


# --- spread_ratio: the pixel arm's primary outcome measure ---------------------


def test_ratio_is_one_when_imagination_matches_reality():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 6, 3))
    assert spread_ratio(x, x) == pytest.approx(1.0)


def test_ratio_exceeds_one_when_imagination_is_over_dispersed():
    rng = np.random.default_rng(0)
    real = rng.normal(scale=0.1, size=(50, 6, 3))
    imagined = rng.normal(scale=1.0, size=(50, 6, 3))
    assert spread_ratio(imagined, real) > 5.0


def test_ratio_below_one_when_imagination_is_under_dispersed():
    rng = np.random.default_rng(0)
    real = rng.normal(scale=1.0, size=(50, 6, 3))
    imagined = rng.normal(scale=0.1, size=(50, 6, 3))
    assert spread_ratio(imagined, real) < 0.5


def test_spread_is_computed_per_step_then_averaged():
    """Pooling across steps lets one late high-variance step dominate, and on a
    diverging model late steps are exactly where the variance lives."""
    real = np.zeros((10, 3, 1))
    real[:, 2, :] = np.arange(10)[:, None] * 100.0  # huge spread, last step only
    per_step = across_rollout_spread(real)
    pooled = float(real.std())
    assert not np.isclose(per_step, pooled)


def test_zero_real_spread_is_reported_not_silently_infinite():
    with pytest.raises(ValueError, match="zero spread"):
        spread_ratio(np.ones((5, 3, 2)), np.zeros((5, 3, 2)))


def test_spread_rejects_a_single_rollout():
    with pytest.raises(ValueError, match="at least 2"):
        across_rollout_spread(np.zeros((1, 3, 2)))


def test_spread_rejects_wrong_rank():
    with pytest.raises(ValueError, match="n_rollouts"):
        across_rollout_spread(np.zeros((3, 2)))


def test_ratio_is_scale_invariant_in_the_units_of_the_state():
    """Doubling both sides changes nothing: the ratio measures relative
    dispersion, so it stays comparable across environments with different units."""
    rng = np.random.default_rng(0)
    real = rng.normal(size=(30, 4, 2))
    imagined = rng.normal(scale=3.0, size=(30, 4, 2))
    assert spread_ratio(imagined, real) == pytest.approx(spread_ratio(2 * imagined, 2 * real))


# --- rank_correlation, shared by the mechanism test and the per-step form -----


def test_rank_correlation_is_one_for_a_monotonic_relationship():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert rank_correlation(x, x**3) == pytest.approx(1.0)


def test_rank_correlation_is_minus_one_when_reversed():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert rank_correlation(x, -x) == pytest.approx(-1.0)


def test_rank_correlation_reproduces_the_dmc_four_point_relationship():
    """The finding this whole arm exists to extend, as a regression guard."""
    ratios = np.array([13.047, 4.521, 1.033, 0.913])
    aurocs = np.array([0.7782, 0.6905, 0.5599, 0.4728])
    assert rank_correlation(ratios, aurocs) == pytest.approx(1.0)


def test_rank_correlation_handles_ties_without_bias():
    a = np.array([1.0, 1.0, 2.0, 3.0])
    b = np.array([5.0, 6.0, 7.0, 8.0])
    order = [3, 1, 0, 2]
    assert rank_correlation(a, b) == pytest.approx(rank_correlation(a[order], b[order]))


def test_rank_correlation_is_nan_for_a_constant_input():
    assert np.isnan(rank_correlation(np.ones(4), np.arange(4.0)))


def test_rank_correlation_rejects_too_few_points():
    with pytest.raises(ValueError, match="at least 2"):
        rank_correlation(np.array([1.0]), np.array([2.0]))
